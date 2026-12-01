"""Opt-in ctHO-inspired queue SNAPSHOT probe; not an original ctHO Policy.

Retains joint common-prefix search + full-rate arrival-order transfer, but uses
the existing per-request FCFS GPU, admission and reservations. Inputs contain
ONLY already-arrived recoveries. No calibrated batch-speed assumption, no future
trace. The optimizer searches a declared finite L grid by replay, not Eq.18.

Deliberate limitations: fixed current recovery snapshot; no new future jobs,
proactive/suffix growth, batch formation, mobility/conversation adapter. Thus
snapshot correctness is not an approved main-suite baseline or performance test.
"""
import copy
from dataclasses import dataclass
import math

from unified_resources import Job, ResourceEngine


class SerialTransferEngine(ResourceEngine):
    """Same resource engine, one admitted eligible sender per destination.

    For a single known ctHO batch, Eq.24 deadlines = arrival + common constant,
    so the ordering is arrival order. Across old/new jobs this is an explicitly
    defined FCFS extension, NOT the original paper's global optimizer.
    """
    def _link_rates(self, jobs, server):
        if not jobs: return []
        chosen = min(jobs, key=lambda j: (j.release, j.user_id, j.key))
        return [(chosen, server.backhaul_bw)]


@dataclass(frozen=True)
class ArrivedRequest:
    uid: int
    arrival_s: float
    context_tokens: float
    target: int = 1


def validate_snapshot(engine, requests, now, dt, horizon, activation):
    if not isinstance(engine, SerialTransferEngine) or engine.memory is None:
        raise ValueError('probe requires shared-memory serial-transfer engine')
    if engine.gpu_order != 'fcfs' or engine.recovery_priority:
        raise ValueError('probe uses unchanged common FCFS GPU without recovery priority')
    if (not math.isfinite(now) or now < 0 or not math.isfinite(dt) or dt <= 0 or
        not math.isfinite(horizon) or horizon <= 0 or
        not math.isfinite(activation) or activation < 0):
        raise ValueError('invalid snapshot time/step/horizon/activation')
    if engine.last_end is not None and abs(engine.last_end-now) > 1e-9:
        raise ValueError('snapshot time differs from executed state')
    if not requests or len({r.uid for r in requests}) != len(requests):
        raise ValueError('nonempty unique arrived request set required')
    for j in engine.jobs.values():
        if j.kind != 'recovery' or j.work is not None or j.release > now:
            raise ValueError('frozen ordinary ongoing recoveries only; no future or preparation jobs')
    occupied = {j.user_id for j in engine.jobs.values()}
    for r in requests:
        if (type(r.uid) is not int or r.uid in occupied or r.target not in engine.servers or
            not math.isfinite(r.arrival_s) or not 0 <= r.arrival_s <= now or
            not math.isfinite(r.context_tokens) or r.context_tokens <= 0):
            raise ValueError('current, already-arrived requests only; future inputs forbidden')
    if len({r.target for r in requests}) != 1:
        raise ValueError('one target per common-prefix decision')


def simulate_snapshot(engine, requests, prefix, now, dt=.0625, horizon=180., activation=.075):
    """Non-mutating exact replay under this frozen snapshot, not a future oracle."""
    validate_snapshot(engine, requests, now, dt, horizon, activation)
    if not math.isfinite(prefix) or not 0 <= prefix <= max(r.context_tokens for r in requests):
        raise ValueError('invalid common prefix')
    trial = copy.deepcopy(engine)
    previous_jobs = {j.user_id: j.release for j in trial.jobs.values()}
    start_ledger, start_memory = len(trial.ledger), len(trial.memory.events)
    for r in requests:
        gpu = min(prefix, r.context_tokens)
        j = Job(('ctho-probe', r.uid), r.uid, 0, r.target, 'recovery', now, r.arrival_s,
                gpu, (r.context_tokens-gpu)*trial.memory.c, activation)
        j.memory_required_mb = r.context_tokens*trial.memory.c
        trial.add(j)
    completions, actual = {}, {}
    end = now
    for step in range(math.ceil(horizon/dt)):
        if not trial.jobs: break
        t = now+step*dt
        _, done = trial.advance(t, dt)
        end = t+dt
        for j in done:
            completions[j.user_id] = end  # same next-grid visibility as unified_run
            actual[j.user_id] = j.finished_t
            trial.memory.release(j.key, 'completion')
    ledger = trial.ledger[start_ledger:]
    gpu_error = max((e['gpu_tokens']-e['gpu_capacity'] for e in ledger), default=0.)
    link_error = max((e['sent_mb']-e['link_capacity'] for e in ledger), default=0.)
    if max(gpu_error, link_error) > 1e-6 or trial.memory.stats['violations']:
        raise AssertionError('shared execution invariant violation')
    expected = {r.uid: r.arrival_s for r in requests} | previous_jobs
    waits = {uid: completions[uid]-arrival for uid,arrival in expected.items() if uid in completions}
    cohort = [waits[r.uid] for r in requests if r.uid in waits]
    complete = len(completions) == len(expected)
    return dict(prefix_tokens=prefix, completed=len(completions), expected=len(expected),
        pending=len(trial.jobs), complete=complete, finish_s=completions, service_finish_s=actual,
        wait_s=waits, cohort_worst_s=max(cohort) if len(cohort)==len(requests) else None,
        cohort_mean_s=sum(cohort)/len(cohort) if len(cohort)==len(requests) else None,
        all_worst_s=max(waits.values()) if complete else None,
        all_mean_s=sum(waits.values())/len(waits) if complete else None,
        gpu_excess=max(0.,gpu_error), link_excess=max(0.,link_error),
        memory_violations=trial.memory.stats['violations'],
        memory_peak_reserved_mb=trial.memory.stats['peak_reserved_target_mb'],
        memory_defer_attempts=trial.memory.stats['defer_attempts']-engine.memory.stats['defer_attempts'],
        budget_mb=trial.memory.budgets, end_s=end, ledger=ledger,
        memory_events=trial.memory.events[start_memory:],
        production_ready=False, label='ctHO-inspired joint-recovery snapshot probe')


def optimize_snapshot(engine, requests, candidates, now, dt=.0625, horizon=180., activation=.075):
    candidates = sorted(set(candidates))
    if not candidates: raise ValueError('explicit finite candidate grid required')
    summaries, best = [], None
    for prefix in candidates:
        result = simulate_snapshot(engine, requests, prefix, now, dt, horizon, activation)
        summaries.append({k:result[k] for k in ('prefix_tokens','complete','all_worst_s',
                                                'cohort_worst_s','all_mean_s','pending')})
        # Count old + new affected recoveries, not only the newly optimizing batch.
        if result['complete'] and (best is None or
                (result['all_worst_s'],prefix) < (best['all_worst_s'],best['prefix_tokens'])):
            best = result
    return dict(best=best, candidates=summaries, predicted_complete=best is not None,
                global_optimality_claim=False, original_ctho_reproduction=False,
                objective='minimum maximum wait over current new + prior recoveries, finite L grid')
