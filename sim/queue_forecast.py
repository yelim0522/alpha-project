"""Current-state queue replay for opt-in coordination.

Uses the SAME FCFS/link/memory service code as execution on private copies.
Exact for fixed known work; future preps use declared constant-rate growth and
point handover predictions, NOT future trace/clock state. Unknown future jobs,
prediction changes and resident decoding interference are not forecast.
"""
import copy
import math
from collections import Counter
from dataclasses import dataclass

from environment import optimal_prefill_length, residual_recovery
from migration_memory import MigrationMemory
from unified_resources import Job, ResourceEngine, EPS


def clone_engine(engine, memory=True, include_recovery=True):
    manager = MigrationMemory(engine.servers, engine.memory.c) if memory and engine.memory is not None else None
    if manager is not None:
        manager.entries = copy.deepcopy(engine.memory.entries)
        manager.events, manager.stats = [], Counter()
    result = ResourceEngine(copy.deepcopy(engine.servers), engine.gpu_order,
                            engine.recovery_priority, manager)
    result.jobs = {k: copy.deepcopy(j) for k, j in engine.jobs.items()
                   if include_recovery or j.background}
    if manager is not None:
        manager.entries = {k: v for k, v in manager.entries.items() if k in result.jobs}
    else:
        for j in result.jobs.values():
            j.admitted = True
    result.last_end = engine.last_end
    return result


def fixed_work_forecast(engine, now, dt, horizon=60.):
    """Known non-preparation work only; returns admission and rounded completion.

Completion frees memory at control boundaries, exactly as unified_run. Does not
mutate the live engine. Used to validate service semantics before policy tests.
"""
    e = clone_engine(engine)
    if any(j.background for j in e.jobs.values()):
        raise ValueError('fixed-work test requires finite recovery jobs')
    e.last_end = now
    done, admitted = {}, {}
    for step in range(math.ceil(horizon/dt)):
        t = now+step*dt
        before = list(e.jobs.values())
        _, completed = e.advance(t, dt)
        for j in before:
            if j.admitted:
                admitted.setdefault(j.key, t)
        for j in completed:
            done[j.key] = dict(resource_finish=j.finished_t, visible_finish=t+dt)
            if e.memory is not None:
                e.memory.release(j.key)
        e.ledger.clear()
        if not e.jobs:
            break
    return dict(done=done, admitted=admitted, pending=list(e.jobs))


@dataclass(frozen=True)
class PreparationPlan:
    uid: int
    session: int
    epoch: int
    target: int
    tokens: float
    start: float
    deadline: float


class QueueForecast:
    def __init__(self, engine, users, now, dt, params, max_context, level='memory'):
        if level not in ('fcfs', 'work', 'memory') or engine.gpu_order != 'fcfs' or engine.recovery_priority:
            raise ValueError('queue forecast requires shared FCFS and known level')
        self.level, self.now, self.dt = level, now, dt
        self.params, self.max_context = copy.copy(params), max_context
        self.engine = clone_engine(engine, memory=level == 'memory', include_recovery=level != 'fcfs')
        self.preps = {}
        for u in users:
            p = u.prep
            if p is None:
                continue
            key = ('prep', u.id, u.session, p.epoch, p.target)
            if key in self.engine.jobs:
                if not p.stream_suffix:
                    raise ValueError('queue planner requires always-stream preparations')
                self.preps[u.id] = (key, PreparationPlan(u.id, u.session, p.epoch, p.target,
                                                       u.tokens, p.trigger_t, p.deadline_t))
        # The live adapter removes promoted/cancelled prep jobs in its next
        # synchronize_preps call, after on_step. Do not forecast these stale
        # shells as a second job beside the newly submitted recovery.
        live_preps = {key for key, _ in self.preps.values()}
        for key,j in list(self.engine.jobs.items()):
            if j.background and key not in live_preps:
                self.engine.cancel(key)

    def run(self, plans, horizon=60.):
        e = clone_engine(self.engine)
        e.last_end = self.now
        c, rd = self.params.kv_mb_per_token, self.params.decode_rate
        infos = dict(self.preps)
        for p in plans:
            if p.uid in infos or any(j.user_id == p.uid for j in e.jobs.values()):
                raise ValueError('duplicate forecast user')
            infos[p.uid] = (('prep', p.uid, p.session, p.epoch, p.target), p)
        finished, prefix, admitted, handled = {}, {}, {}, set()
        for j in e.jobs.values():
            if j.prefix_done_t is not None:
                prefix[j.user_id] = j.prefix_done_t
        count = math.ceil(horizon/self.dt)
        for step in range(count):
            t, end = self.now+step*self.dt, self.now+(step+1)*self.dt
            # Handover precedes new triggers, as in the live runner. Compute one
            # rate snapshot for the whole due cohort, independent of uid order.
            due = [(uid, key, p) for uid, (key, p) in infos.items()
                   if uid not in handled and p.deadline <= t+EPS]
            arrivals = {uid for uid, _, _ in due}
            rates = {}
            for _, _, p in due:
                other = [j for j in e.jobs.values() if j.target == p.target and j.user_id not in arrivals]
                cohort = sum(x.target == p.target for _, _, x in due)
                srv = e.servers[p.target]
                rates[p.target] = (srv.prefill_share(cohort+sum(j.gpu_remaining > EPS for j in other)),
                                   srv.backhaul_bw/max(1, cohort+sum(j.link_remaining > EPS for j in other)))
            for uid, key, p in due:
                old = e.jobs.get(key)
                usable = old is not None and (e.memory is None or key in e.memory.entries)
                v, bw = rates[p.target]
                if usable:
                    _, gpu, xfer = residual_recovery(old.gpu_remaining, old.link_remaining/c,
                                                     c, v, bw, True)
                    already = old.resident_mb
                else:
                    context = min(self.max_context, p.tokens+rd*(t-self.now))
                    gpu = optimal_prefill_length(context, c, v, bw)
                    xfer, already = context-gpu, 0.
                newkey = ('move', uid, p.session, -1)
                if usable and e.memory is not None:
                    e.memory.promote(key, newkey, p.target, already)
                if old is not None:
                    e.cancel(key)
                j = Job(newkey, uid, p.session, p.target, 'recovery', t, t,
                        gpu, xfer*c, self.params.activation_latency,
                        memory_required_mb=already+gpu*c+xfer*c, resident_mb=already)
                e.add(j)
                handled.add(uid)
            for uid, (key, p) in infos.items():
                if uid in handled or key in e.jobs or p.start > t+EPS:
                    continue
                context = min(self.max_context, p.tokens+rd*(t-self.now))
                e.add(Job(key, uid, p.session, p.target, 'prep', t, p.deadline, context, 0))
            for uid, (key, p) in infos.items():
                if key not in e.jobs:
                    continue
                j = e.jobs[key]
                context = min(self.max_context, p.tokens+rd*(t-self.now))
                predicted = max(context, min(self.max_context, context+rd*(max(0,p.deadline-t)+self.dt)))
                j.memory_required_mb = max(predicted*c, j.resident_mb+j.gpu_remaining*c+j.link_remaining)
            before = [(j, j.gpu_done, j.link_done) for j in e.jobs.values()]
            _, completed = e.advance(t, self.dt)
            for j, gd, ld in before:
                if e.memory is None:
                    j.resident_mb += (j.gpu_done-gd)*c+j.link_done-ld
                if j.admitted:
                    admitted.setdefault(j.user_id, t)
                if j.prefix_done_t is not None:
                    prefix.setdefault(j.user_id, j.prefix_done_t)
            # Current-source tokens become transferable at the next boundary.
            for uid, (key, p) in infos.items():
                if key in e.jobs:
                    growth = max(0., min(self.max_context,p.tokens+rd*(end-self.now))-
                                 min(self.max_context,p.tokens+rd*(t-self.now)))
                    e.jobs[key].link_remaining += growth*c
            for j in completed:
                finished[j.user_id] = end
                if e.memory is not None:
                    e.memory.release(j.key)
            e.ledger.clear()
            if e.memory is not None:
                e.memory.events.clear()
            if not e.jobs and len(handled) == len(infos):
                break
        return dict(finished=finished, prefix=prefix, admitted=admitted,
                    pending=[j.user_id for j in e.jobs.values()], end=self.now+horizon)
