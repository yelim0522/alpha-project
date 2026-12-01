"""Persistent migration service, unified-v3 (not a full GPU/decode model).

One ingress link and batched prefill budget per destination. Preparation,
recovery and boundary jobs compete in the SAME event loop. Activation is a
separate parallel fixed-delay stage, not unaccounted prefill work. The replay
adapter exposes completion to conversation clocks at the next control boundary.
"""

from dataclasses import dataclass
import math

from environment import LinkLoad

EPS = 1e-9


@dataclass
class Job:
    key: tuple
    user_id: int
    session: int
    target: int
    kind: str
    release: float
    deadline: float
    gpu_remaining: float
    link_remaining: float
    activation_remaining: float = 0.0
    gpu_done: float = 0.0
    link_done: float = 0.0
    prefix_done_t: object = None
    finished_t: object = None
    memory_required_mb: float = 0.0
    resident_mb: float = 0.0
    admitted: bool = True
    work: object = None     # opt-in staged/layer work; legacy jobs are unchanged
    managed: bool = False   # preparation lifecycle owned by an external policy

    def minimum_memory(self, c):
        return (self.work.memory_floor() if self.work is not None else
                self.resident_mb + self.gpu_remaining*c + self.link_remaining)

    def ready_gpu(self):
        return self.work.ready_gpu() if self.work is not None else self.gpu_remaining

    def ready_link(self):
        return self.work.ready_link() if self.work is not None else self.link_remaining

    @property
    def background(self):
        return self.kind == "prep"


class ResourceEngine:
    def __init__(self, servers, gpu_order="fcfs", recovery_priority=False, memory=None):
        if gpu_order not in ("fcfs", "edf"):
            raise ValueError("GPU order must be fcfs or edf")
        for s in servers.values():
            if not all(math.isfinite(v) and v >= 0 for v in
                       (s.prefill_speed, s.prefill_parallel, s.backhaul_bw)):
                raise ValueError("resource capacities must be finite and nonnegative")
        self.servers, self.gpu_order = servers, gpu_order
        self.recovery_priority = recovery_priority
        self.memory = memory
        self.jobs = {}
        self.ledger = []
        self.last_end = None
        self.cancelled = []

    def add(self, job):
        if job.work is not None:
            job.work.sync(job)
        if job.key in self.jobs:
            raise ValueError("duplicate resource job")
        if job.target not in self.servers or job.kind not in ("prep", "recovery", "boundary", "settle"):
            raise ValueError("invalid job target/kind")
        if not math.isfinite(job.release) or math.isnan(job.deadline):
            raise ValueError("invalid job time")
        if not all(math.isfinite(v) and v >= 0 for v in
                   (job.gpu_remaining, job.link_remaining, job.activation_remaining)):
            raise ValueError("job work must be finite and nonnegative")
        self.jobs[job.key] = job
        if self.memory is not None:
            job.admitted = False

    def cancel(self, key):
        job = self.jobs.pop(key, None)
        if job is not None:
            self.cancelled.append(job)
            if self.memory is not None:
                self.memory.release(key)
        return job

    def _order(self, j):
        priority = int(j.background) if self.recovery_priority else 0
        when = j.deadline if self.gpu_order == "edf" else j.release
        return priority, when, j.release, j.key

    def _link_rates(self, jobs, server):
        """Default shared link; opt-in diagnostic subclasses may change order.

        All allocations still pass through advance's common service/memory
        accounting and capacity assertion. Production policies keep this rule.
        """
        return [(j, server.backhaul_bw/len(jobs)) for j in jobs]

    def _complete(self, now):
        done = []
        for j in list(self.jobs.values()):
            if j.release > now + EPS or not j.admitted:
                continue
            if j.work is not None:
                j.work.settle(now)
                j.work.sync(j)
                if self.memory is not None:
                    self.memory.adjust_actual(j, j.work.actual_mb())
            if j.gpu_remaining <= EPS:
                j.gpu_remaining = 0.0
                if j.prefix_done_t is None:
                    j.prefix_done_t = now
            if j.link_remaining <= EPS:
                j.link_remaining = 0.0
            if (not j.background and j.gpu_remaining == 0 and j.link_remaining == 0
                    and j.activation_remaining <= EPS):
                j.activation_remaining = 0.0
                j.finished_t = now
                done.append(self.jobs.pop(j.key))
        return done

    def advance(self, t, dt):
        if not math.isfinite(t) or not math.isfinite(dt) or dt <= 0:
            raise ValueError("finite positive interval required")
        if self.last_end is not None and abs(t - self.last_end) > EPS:
            raise ValueError("resource intervals must be contiguous (no double service)")
        end, now = t + dt, t
        if self.memory is not None:
            self.memory.admit(list(self.jobs.values()), t)
        loads = {sid: LinkLoad() for sid in self.servers}
        totals = {sid: [0.0, 0.0] for sid in self.servers}
        for j in self.jobs.values():
            if j.release < end:
                loads[j.target].demand_mb += j.link_remaining
        completed = []
        while now < end - EPS:
            completed.extend(self._complete(now))
            active = [j for j in self.jobs.values() if j.release <= now + EPS and j.admitted]
            future = [j.release for j in self.jobs.values() if now + EPS < j.release < end]
            span = min([end - now] + [x - now for x in future])
            gpu_rates, link_rates = {}, {}
            for sid, srv in self.servers.items():
                gpu = sorted((j for j in active if j.target == sid and j.ready_gpu() > EPS),
                             key=self._order)
                link = [j for j in active if j.target == sid and j.ready_link() > EPS]
                loads[sid].prefills = max(loads[sid].prefills, len(gpu))
                loads[sid].streams = max(loads[sid].streams, len(link))
                capacity = srv.prefill_speed * srv.prefill_parallel
                for j in gpu:
                    rate = min(srv.prefill_speed, capacity)
                    gpu_rates[j.key] = rate
                    capacity -= rate
                    if rate > 0:
                        span = min(span, j.ready_gpu() / rate)
                for j, rate in self._link_rates(link, srv):
                    link_rates[j.key] = rate
                    if rate > 0:
                        span = min(span, j.ready_link() / rate)
            activating = [j for j in active if not j.background and
                          j.gpu_remaining <= EPS and j.link_remaining <= EPS]
            for j in activating:
                span = min(span, j.activation_remaining)
            if span <= 0:
                raise AssertionError("resource event loop made no progress")
            for j in active:
                gpu = min(j.ready_gpu(), gpu_rates.get(j.key, 0) * span)
                link = min(j.ready_link(), link_rates.get(j.key, 0) * span)
                if j.work is None:
                    if self.memory is not None:
                        self.memory.write(j, gpu*self.memory.c + link)
                    j.gpu_remaining -= gpu
                    j.link_remaining -= link
                else:
                    j.work.consume(gpu, link, now, now+span)
                    j.work.sync(j)
                    if self.memory is not None:
                        self.memory.adjust_actual(j, j.work.actual_mb())
                j.gpu_done += gpu
                j.link_done += link
                totals[j.target][0] += gpu
                totals[j.target][1] += link
                loads[j.target].sent_mb += link
            for j in activating:
                j.activation_remaining = max(0.0, j.activation_remaining - span)
            now += span
        completed.extend(self._complete(end))
        for sid, srv in self.servers.items():
            gpu, link = totals[sid]
            gc, lc = srv.prefill_speed * srv.prefill_parallel * dt, srv.backhaul_bw * dt
            if gpu > gc + 1e-7 * max(1, gc) or link > lc + 1e-7 * max(1, lc):
                raise AssertionError("shared resource capacity exceeded")
            self.ledger.append(dict(t=t, dt=dt, target=sid, gpu_tokens=gpu,
                                    gpu_capacity=gc, sent_mb=link, link_capacity=lc))
        self.last_end = end
        return loads, completed
