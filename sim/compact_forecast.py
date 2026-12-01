"""Opt-in ordinary-job forecast optimizations; actual executor is unchanged.

Stage A removes unused load statistics and reuses exact FCFS order within a
private replay. Stage B shares only deterministic token-growth calculations
between candidates in ONE snapshot. No cross-time state or future trace reuse.
Reference: optimized_coordinated.LeanForecast / unified_resources.ResourceEngine.
"""
import copy
import math

from environment import optimal_prefill_length, residual_recovery
from optimized_coordinated import LeanMemory, ByteLedger, OptimizedQueueCoordinated
from queue_forecast import QueueForecast
from unified_resources import ResourceEngine, Job, EPS


class CompactEngine(ResourceEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._order_signature = None
        self._ordered_keys = ()

    def ordered_keys(self):
        signature = tuple((j.key, j.release, j.deadline, j.kind)
                          for j in self.jobs.values())
        if signature != self._order_signature:
            self._order_signature = signature
            self._ordered_keys = tuple(j.key for j in sorted(self.jobs.values(), key=self._order))
        return self._ordered_keys

    def advance(self, t, dt):
        if not math.isfinite(t) or not math.isfinite(dt) or dt <= 0:
            raise ValueError('finite positive interval required')
        if self.last_end is not None and abs(t-self.last_end) > EPS:
            raise ValueError('resource intervals must be contiguous')
        if any(j.work is not None for j in self.jobs.values()):
            raise ValueError('compact forecast supports ordinary jobs only')
        end, now = t+dt, t
        if self.memory is not None:
            self.memory.admit(list(self.jobs.values()), t)
        totals = {sid: [0., 0.] for sid in self.servers}
        completed = []
        while now < end-EPS:
            completed.extend(self._complete(now))
            active = [j for j in self.jobs.values() if j.release <= now+EPS and j.admitted]
            future = [j.release for j in self.jobs.values() if now+EPS < j.release < end]
            span = min([end-now]+[x-now for x in future])
            gpu_rates, link_rates = {}, {}
            by_target = {sid: [] for sid in self.servers}
            for j in active:
                by_target[j.target].append(j)
            gpu_by_target = {sid: [] for sid in self.servers}
            active_keys = {j.key for j in active}
            for key in self.ordered_keys():
                j = self.jobs[key]
                if key in active_keys and j.gpu_remaining > EPS:
                    gpu_by_target[j.target].append(j)
            for sid, srv in self.servers.items():
                capacity = srv.prefill_speed*srv.prefill_parallel
                for j in gpu_by_target[sid]:
                    rate = min(srv.prefill_speed, capacity)
                    gpu_rates[j.key] = rate
                    capacity -= rate
                    if rate > 0:
                        span = min(span, j.gpu_remaining/rate)
                link = [j for j in by_target[sid] if j.link_remaining > EPS]
                for j, rate in self._link_rates(link, srv):
                    link_rates[j.key] = rate
                    if rate > 0:
                        span = min(span, j.link_remaining/rate)
            activating = [j for j in active if not j.background and
                          j.gpu_remaining <= EPS and j.link_remaining <= EPS]
            for j in activating:
                span = min(span, j.activation_remaining)
            if span <= 0:
                raise AssertionError('resource event loop made no progress')
            for j in active:
                gpu = min(j.gpu_remaining, gpu_rates.get(j.key, 0)*span)
                link = min(j.link_remaining, link_rates.get(j.key, 0)*span)
                if self.memory is not None:
                    self.memory.write(j, gpu*self.memory.c+link)
                j.gpu_remaining -= gpu
                j.link_remaining -= link
                j.gpu_done += gpu
                j.link_done += link
                totals[j.target][0] += gpu
                totals[j.target][1] += link
            for j in activating:
                j.activation_remaining = max(0., j.activation_remaining-span)
            now += span
        completed.extend(self._complete(end))
        for sid, srv in self.servers.items():
            gpu, link = totals[sid]
            gc, lc = srv.prefill_speed*srv.prefill_parallel*dt, srv.backhaul_bw*dt
            if gpu > gc+1e-7*max(1,gc) or link > lc+1e-7*max(1,lc):
                raise AssertionError('shared resource capacity exceeded')
            # Same accumulation order as ByteLedger; no unused per-step dicts.
            self.ledger.sent_mb += link
        self.last_end = end
        if self.memory is not None:
            self.memory.audit()
        return {}, completed


def clone(engine):
    if any(j.work is not None for j in engine.jobs.values()):
        raise ValueError('ordinary jobs only')
    memory = LeanMemory(engine.servers, engine.memory.c) if engine.memory else None
    e = CompactEngine(copy.deepcopy(engine.servers), engine.gpu_order,
                      engine.recovery_priority, memory)
    e.jobs = copy.deepcopy(engine.jobs)
    if memory is not None:
        memory.entries = copy.deepcopy(engine.memory.entries)
        memory.audit()
    e.last_end = engine.last_end
    e.ledger = ByteLedger()
    return e


class CompactForecast(QueueForecast):
    def __init__(self, *args, share_growth=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.share_growth = share_growth
        self.growth_cache = {}
        self.growth_hits = self.growth_misses = 0

    def cell(self, p, step):
        # All other inputs (snapshot time, dt, model, cap) are immutable here.
        key = (p.tokens, p.deadline, step)
        if self.share_growth and key in self.growth_cache:
            self.growth_hits += 1
            return self.growth_cache[key]
        t, end = self.now+step*self.dt, self.now+(step+1)*self.dt
        rd = self.params.decode_rate
        context = min(self.max_context, p.tokens+rd*(t-self.now))
        predicted = max(context, min(self.max_context, context+rd*(max(0,p.deadline-t)+self.dt)))
        growth = max(0., min(self.max_context,p.tokens+rd*(end-self.now))-
                     min(self.max_context,p.tokens+rd*(t-self.now)))
        value = (context, predicted, growth)
        self.growth_misses += 1
        if self.share_growth:
            # Bound snapshot-local cache even for unusually long horizons.
            if len(self.growth_cache) >= 65536:
                self.growth_cache.clear()
            self.growth_cache[key] = value
        return value

    def run(self, plans, horizon=60.):
        e = clone(self.engine)
        e.last_end = self.now
        c = self.params.kv_mb_per_token
        infos = dict(self.preps)
        for p in plans:
            if p.uid in infos or any(j.user_id == p.uid for j in e.jobs.values()):
                raise ValueError('duplicate forecast user')
            infos[p.uid] = (('prep',p.uid,p.session,p.epoch,p.target), p)
        finished, prefix, admitted, handled = {}, {}, {}, set()
        for j in e.jobs.values():
            if j.prefix_done_t is not None:
                prefix[j.user_id] = j.prefix_done_t
        for step in range(math.ceil(horizon/self.dt)):
            t, end = self.now+step*self.dt, self.now+(step+1)*self.dt
            due = [(uid,key,p) for uid,(key,p) in infos.items()
                   if uid not in handled and p.deadline <= t+EPS]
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
            cells = {}
            for uid,(key,p) in infos.items():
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
            for uid,(key,p) in infos.items():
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


class CompactFull(OptimizedQueueCoordinated):
    share_growth = False

    def _plan_target(self, *args, **kwargs):
        if not isinstance(self.forecast, CompactForecast):
            # LazyFull captured a reference-compatible private snapshot before
            # on_step mutations. Transfer that snapshot, not a new live copy.
            f = CompactForecast.__new__(CompactForecast)
            f.__dict__.update(self.forecast.__dict__)
            f.share_growth = self.share_growth
            f.growth_cache = {}
            f.growth_hits = f.growth_misses = 0
            self.forecast = f
        return super()._plan_target(*args, **kwargs)


class SharedGrowthFull(CompactFull):
    share_growth = True
    implementation_variant = 'compact-ordinary-replay-shared-growth-v1'
