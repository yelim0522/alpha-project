"""Common admission for destination migration KV, not total physical VRAM.

Reservations INCLUDE materialized KV. Same rule for every job kind: renew
existing owners first, then fitting new owners in (release, user, key) order.
Failed renewal pauses service while retaining the old allocation. No eviction,
overcommit or implicit detour. Completion frees workspace when the runner moves
it into the out-of-scope resident pool at the next control boundary.
"""
from collections import Counter
from dataclasses import dataclass
import math


@dataclass
class Reservation:
    target: int
    reserved: float
    actual: float = 0.0


class MigrationMemory:
    def __init__(self, servers, kv_mb_per_token):
        self.budgets = {sid: s.vram_budget_mb for sid, s in servers.items()}
        if not all(math.isfinite(v) and v >= 0 for v in self.budgets.values()):
            raise ValueError('migration memory budgets must be finite and nonnegative')
        if not math.isfinite(kv_mb_per_token) or kv_mb_per_token < 0:
            raise ValueError('invalid KV size')
        self.c = kv_mb_per_token
        self.entries, self.events, self.stats = {}, [], Counter()

    def total(self, target):
        return sum(r.reserved for r in self.entries.values() if r.target == target)

    def release(self, key, reason='cancel'):
        r = self.entries.pop(key, None)
        if r is not None:
            self.stats['releases'] += 1
            self.events.append(dict(event='release', owner=key, reason=reason,
                                    reserved_mb=r.reserved, actual_mb=r.actual))

    def promote(self, old, new, target, actual):
        """Atomic ownership change, with no second reservation or free interval."""
        if new in self.entries:
            raise ValueError('duplicate promotion owner')
        r = self.entries.get(old)
        if r is None:
            if actual > 1e-7:
                raise AssertionError('unreserved preparation has materialized KV')
            return
        if r.target != target or abs(r.actual-actual) > 1e-6:
            raise AssertionError('promotion target/actual mismatch')
        self.entries[new] = self.entries.pop(old)
        self.stats['promotions'] += 1
        self.events.append(dict(event='promote', old=old, owner=new, actual_mb=actual))
        self.check()

    def admit(self, jobs, t, record_deferral=True):
        ordered = sorted(jobs, key=lambda j: (j.release, j.user_id, j.key))
        # Existing owners keep their place irrespective of policy or job kind.
        ordered = [j for j in ordered if j.key in self.entries] + [
            j for j in ordered if j.key not in self.entries]
        for j in ordered:
            required = j.memory_required_mb
            if not math.isfinite(required) or required < 0:
                raise ValueError('finite nonnegative memory requirement needed')
            if required + 1e-7 < j.minimum_memory(self.c):
                raise AssertionError('reservation omits known remaining KV')
            old = self.entries.get(j.key)
            if old is not None and (old.target != j.target or abs(old.actual-j.resident_mb) > 1e-6):
                raise AssertionError('memory owner mismatch')
            if old is None and j.resident_mb > 1e-7:
                raise AssertionError('materialized KV without reservation')
            size = max(required, old.reserved if old else 0)
            extra = size - (old.reserved if old else 0)
            fits = self.total(j.target) + extra <= self.budgets[j.target] + 1e-8
            j.admitted = fits
            if not fits:
                reason = 'oversize' if size > self.budgets[j.target] else 'capacity'
                if record_deferral:
                    self.stats['defer_attempts'] += 1
                    self.stats[reason+'_attempts'] += 1
                    self.stats['renew_rejected' if old else 'start_rejected'] += 1
                    self.events.append(dict(event='defer', owner=j.key, kind=j.kind,
                                            t=t, reason=reason, requested_mb=size))
                continue
            if old is None:
                self.entries[j.key] = Reservation(j.target, size)
                self.stats['admissions'] += 1
                self.events.append(dict(event='admit', owner=j.key, kind=j.kind, t=t,
                                        requested_t=j.release, reserved_mb=size))
            elif extra > 0:
                old.reserved = size
                self.stats['renewals'] += 1
                self.events.append(dict(event='renew', owner=j.key, kind=j.kind,
                                        t=t, reserved_mb=size))
            self.check()
        self.check()

    def write(self, job, mb):
        r = self.entries.get(job.key)
        if r is None or not job.admitted or mb < -1e-9:
            raise AssertionError('write without admission')
        if r.actual + mb > r.reserved + 1e-7:
            self.stats['violations'] += 1
            raise AssertionError('write exceeds reservation')
        r.actual += mb
        job.resident_mb += mb
        self.check()

    def adjust_actual(self, job, actual):
        """Opt-in staged work: materialization AND release of temporary buffers.

        Capacity/ownership checks remain common. This does not grant a new
        reservation. Used also after discarding backed advisory-cache blocks.
        """
        r = self.entries.get(job.key)
        if r is None or not math.isfinite(actual) or actual < -1e-8:
            raise AssertionError('invalid staged memory owner/actual')
        if actual > r.actual + 1e-8 and not job.admitted:
            raise AssertionError('materialization without admission')
        if actual > r.reserved + 1e-7:
            self.stats['violations'] += 1
            raise AssertionError('staged write exceeds reservation')
        r.actual = job.resident_mb = max(0., actual)
        self.check()

    def shrink(self, job, reserved, actual):
        """Release disposable backed cache; no growth or free memory creation."""
        r = self.entries.get(job.key)
        if r is None or not math.isfinite(reserved) or not 0 <= reserved <= r.reserved+1e-8:
            raise AssertionError('invalid reservation shrink')
        if actual > r.actual+1e-8 or actual > reserved+1e-8:
            raise AssertionError('shrink cannot create or underreserve data')
        self.adjust_actual(job, actual)
        r.reserved = reserved
        self.events.append(dict(event='shrink', owner=job.key,
                                reserved_mb=reserved, actual_mb=actual))
        self.check()

    def check(self):
        self.stats['checks'] += 1
        for r in self.entries.values():
            if not (math.isfinite(r.actual) and 0 <= r.actual <= r.reserved + 1e-7):
                self.stats['violations'] += 1
                raise AssertionError('invalid materialized KV')
        for sid, cap in self.budgets.items():
            used = self.total(sid)
            actual = sum(r.actual for r in self.entries.values() if r.target == sid)
            if used > cap + 1e-7:
                self.stats['violations'] += 1
                raise AssertionError('migration memory capacity exceeded')
            self.stats['peak_reserved_target_mb'] = max(self.stats['peak_reserved_target_mb'], used)
            self.stats['peak_actual_target_mb'] = max(self.stats['peak_actual_target_mb'], actual)
            self.stats['peak_budget_fraction'] = max(self.stats['peak_budget_fraction'], used/cap if cap else 0)

    def finish(self, live_keys):
        if set(self.entries) - set(live_keys):
            raise AssertionError('orphan memory reservation')
        self.check()
        self.stats['end_pending'] = len(self.entries)
        self.stats['end_reserved_mb'] = sum(r.reserved for r in self.entries.values())
        self.stats['end_actual_mb'] = sum(r.actual for r in self.entries.values())
        for key in list(self.entries):
            self.release(key, 'horizon-cleanup')
        self.stats['after_cleanup_reserved_mb'] = sum(r.reserved for r in self.entries.values())

    def summary(self):
        keys = ('admissions releases promotions renewals renew_rejected start_rejected '
                'defer_attempts oversize_attempts capacity_attempts checks violations '
                'peak_reserved_target_mb peak_actual_target_mb peak_budget_fraction '
                'end_pending end_reserved_mb end_actual_mb after_cleanup_reserved_mb')
        return {'memory_'+k: self.stats[k] for k in keys.split()}
