"""CPU-only Q-MAC implementation; original RecoveryFull remains the reference.

Only private forecasts are optimized. Actual ResourceEngine/MigrationMemory,
candidate windows, tie breaks, recovery fractions and objectives are unchanged.
"""
import copy
import math
from collections import OrderedDict

from compact_forecast import CompactForecast, CompactEngine
from optimized_coordinated import LeanMemory, ByteLedger
from environment import optimal_prefill_length, residual_recovery
from unified_resources import Job, EPS
from queue_coordinated import QueueCoordinated
from recovery_coordinated import RecoveryFull


class ForecastMemory(LeanMemory):
    """Same safety checks; omit unused private diagnostic statistics.

    Rebuild reserved totals in entry insertion order, starting with integer 0
    exactly as sum(). Never use floating-point incremental subtraction.
    Public/actual memory manager is not changed.
    """
    def audit(self):
        totals = {sid:0 for sid in self.budgets}
        for r in self.entries.values():
            if not (math.isfinite(r.actual) and 0 <= r.actual <= r.reserved+1e-7):
                raise AssertionError('invalid materialized KV')
            if r.target in totals:
                totals[r.target] += r.reserved
        for sid,cap in self.budgets.items():
            if totals[sid] > cap+1e-7:
                raise AssertionError('migration memory capacity exceeded')
        self._totals = totals


def fast_clone(engine):
    if any(j.work is not None for j in engine.jobs.values()):
        raise ValueError('ordinary jobs only')
    memory = ForecastMemory(engine.servers,engine.memory.c) if engine.memory else None
    result = CompactEngine(copy.deepcopy(engine.servers),engine.gpu_order,
                           engine.recovery_priority,memory)
    result.jobs = copy.deepcopy(engine.jobs)
    if memory is not None:
        memory.entries = copy.deepcopy(engine.memory.entries)
        memory.audit()
    result.last_end = engine.last_end
    result.ledger = ByteLedger()
    return result


class FastForecast(CompactForecast):
    """Drop handled plans from scans, not from result/completion accounting."""
    def run(self, plans, horizon=60.):
        e = fast_clone(self.engine)
        e.last_end = self.now
        c = self.params.kv_mb_per_token
        infos = dict(self.preps)
        for p in plans:
            if p.uid in infos or any(j.user_id == p.uid for j in e.jobs.values()):
                raise ValueError('duplicate forecast user')
            infos[p.uid] = (('prep',p.uid,p.session,p.epoch,p.target), p)
        pending_infos = dict(infos)
        finished, prefix, admitted, handled = {}, {}, {}, set()
        for j in e.jobs.values():
            if j.prefix_done_t is not None:
                prefix[j.user_id] = j.prefix_done_t
        for step in range(math.ceil(horizon/self.dt)):
            t, end = self.now+step*self.dt, self.now+(step+1)*self.dt
            due = [(uid,key,p) for uid,(key,p) in pending_infos.items()
                   if p.deadline <= t+EPS]
            arrivals = {uid for uid,_,_ in due}
            rates = {}
            for _,_,p in due:
                if p.target in rates:
                    continue
                other = [j for j in e.jobs.values() if j.target == p.target and j.user_id not in arrivals]
                cohort = sum(x.target == p.target for _,_,x in due)
                srv = e.servers[p.target]
                rates[p.target] = (srv.prefill_share(cohort+sum(j.gpu_remaining > EPS for j in other)),
                    srv.backhaul_bw/max(1,cohort+sum(j.link_remaining > EPS for j in other)))
            for uid,key,p in due:
                old = e.jobs.get(key)
                usable = old is not None and (e.memory is None or key in e.memory.entries)
                v,bw = rates[p.target]
                if usable:
                    _,gpu,xfer = residual_recovery(old.gpu_remaining,old.link_remaining/c,c,v,bw,True)
                    already = old.resident_mb
                else:
                    context = self.cell(p,step)[0]
                    gpu = optimal_prefill_length(context,c,v,bw)
                    xfer,already = context-gpu,0.
                newkey = ('move',uid,p.session,-1)
                if usable and e.memory is not None:
                    e.memory.promote(key,newkey,p.target,already)
                if old is not None:
                    e.cancel(key)
                e.add(Job(newkey,uid,p.session,p.target,'recovery',t,t,gpu,xfer*c,
                    self.params.activation_latency,memory_required_mb=already+gpu*c+xfer*c,
                    resident_mb=already))
                handled.add(uid)
                pending_infos.pop(uid)
            cells = {}
            for uid,(key,p) in pending_infos.items():
                if uid in handled:
                    continue
                if key not in e.jobs and p.start <= t+EPS:
                    cells[uid] = self.cell(p,step)
                    e.add(Job(key,uid,p.session,p.target,'prep',t,p.deadline,cells[uid][0],0))
                if key in e.jobs:
                    if uid not in cells:
                        cells[uid] = self.cell(p,step)
                    j = e.jobs[key]
                    j.memory_required_mb = max(cells[uid][1]*c,j.resident_mb+j.gpu_remaining*c+j.link_remaining)
            before = [(j,j.gpu_done,j.link_done) for j in e.jobs.values()]
            _,completed = e.advance(t,self.dt)
            for j,gd,ld in before:
                if e.memory is None:
                    j.resident_mb += (j.gpu_done-gd)*c+j.link_done-ld
                if j.admitted:
                    admitted.setdefault(j.user_id,t)
                if j.prefix_done_t is not None:
                    prefix.setdefault(j.user_id,j.prefix_done_t)
            for uid,(key,p) in pending_infos.items():
                if key in e.jobs:
                    e.jobs[key].link_remaining += cells[uid][2]*c
            for j in completed:
                finished[j.user_id] = end
                if e.memory is not None:
                    e.memory.release(j.key)
            if not e.jobs and len(handled) == len(infos):
                break
        if e.memory is not None:
            e.memory.audit()
        return dict(finished=finished,prefix=prefix,admitted=admitted,
            pending=[j.user_id for j in e.jobs.values()],end=self.now+horizon,
            forecast_sent_mb=e.ledger.sent_mb)


class PlanningMemo:
    """Bounded exact cache, scoped to ONE target-planning call."""
    def __init__(self, forecast, capacity=128):
        self.forecast = forecast
        self.capacity = capacity
        self.cache = OrderedDict()
        self.hits = self.evaluations = 0

    def run(self, plans, horizon=60.):
        key = (tuple(plans),horizon)
        if key in self.cache:
            self.hits += 1
            self.cache.move_to_end(key)
            return copy.deepcopy(self.cache[key])
        self.evaluations += 1
        result = self.forecast.run(plans,horizon=horizon)
        self.cache[key] = copy.deepcopy(result)
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return result


class FastRecoveryFull(RecoveryFull):
    implementation_variant = 'qmac-fast-private-replay-v1'
    recovery_forecast_type = FastForecast

    def reset(self):
        super().reset()
        self.memo_hits = self.memo_evaluations = 0

    def _plan_target(self, *args, **kwargs):
        # Reuse the pre-on_step private snapshot made by LazyFull; never
        # capture the live engine after user preparation mutations.
        if not isinstance(self.forecast, FastForecast):
            f = FastForecast.__new__(FastForecast)
            f.__dict__.update(self.forecast.__dict__)
            f.share_growth = True
            f.growth_cache = {}
            f.growth_hits = f.growth_misses = 0
            self.forecast = f
        forecast = self.forecast
        memo = PlanningMemo(forecast)
        self.forecast = memo
        try:
            return QueueCoordinated._plan_target(self,*args,**kwargs)
        finally:
            self.memo_hits += memo.hits
            self.memo_evaluations += memo.evaluations
            self.forecast = forecast

