"""Behavior-preserving Full execution optimization (stages 1 and 2).

Reference CPU stage: OptimizedQueueCoordinated. The current main factory uses
compact_forecast.SharedGrowthFull on top of this implementation. The original
QueueCoordinated remains a reference; policy objective/choices are inherited
unchanged. Actual GPU/link/memory service and logs are never optimized here.
Traffic-aware selection is intentionally NOT included in this module.
"""
import copy
import math

from environment import optimal_prefill_length, residual_recovery
from migration_memory import MigrationMemory, Reservation
from queue_coordinated import QueueCoordinated
from queue_forecast import QueueForecast, PreparationPlan
from unified_resources import ResourceEngine, Job, EPS


class ByteLedger:
    """Forecast-only aggregate; no history. clear() retains cumulative bytes."""
    def __init__(self): self.sent_mb = 0.
    def append(self, event): self.sent_mb += event['sent_mb']
    def clear(self): pass


class LeanMemory(MigrationMemory):
    """Ordinary forecast jobs only. Never installed in the actual executor.

Reservation sums use the SAME iteration order as the reference, not floating
point incremental subtraction. Cache is invalidated on all ownership/size
changes. Capacity is checked on admission; every write checks its reservation;
the entire state is audited at each resource-step boundary.
"""
    def __init__(self, servers, c):
        super().__init__(servers,c)
        self._totals = {}

    def total(self,target):
        if target not in self._totals:
            self._totals[target] = super().total(target)
        return self._totals[target]

    def audit(self):
        self._totals.clear()
        MigrationMemory.check(self)

    def check(self):
        # Full checks are explicit at admission/end-of-step; no silently disabled
        # public checker for callers outside this diagnostic implementation.
        self.audit()

    def release(self,key,reason='cancel'):
        r=self.entries.pop(key,None)
        if r is not None:self._totals.pop(r.target,None)

    def promote(self,old,new,target,actual):
        if new in self.entries:raise ValueError('duplicate promotion owner')
        r=self.entries.get(old)
        if r is None:
            if actual>1e-7:raise AssertionError('unreserved preparation')
            return
        if r.target!=target or abs(r.actual-actual)>1e-6:raise AssertionError('promotion mismatch')
        self.entries[new]=self.entries.pop(old)
        self._totals.pop(target,None)  # insertion order can change summation

    def admit(self,jobs,t,record_deferral=True):
        ordered=sorted(jobs,key=lambda j:(j.release,j.user_id,j.key))
        ordered=[j for j in ordered if j.key in self.entries]+[j for j in ordered if j.key not in self.entries]
        for j in ordered:
            required=j.memory_required_mb
            if not math.isfinite(required) or required<0:raise ValueError('invalid reservation')
            if required+1e-7<j.minimum_memory(self.c):raise AssertionError('incomplete reservation')
            old=self.entries.get(j.key)
            if old is not None and (old.target!=j.target or abs(old.actual-j.resident_mb)>1e-6):
                raise AssertionError('memory owner mismatch')
            if old is None and j.resident_mb>1e-7:raise AssertionError('unreserved materialization')
            size=max(required,old.reserved if old else 0)
            extra=size-(old.reserved if old else 0)
            j.admitted=self.total(j.target)+extra<=self.budgets[j.target]+1e-8
            if not j.admitted:continue
            if old is None:
                self.entries[j.key]=Reservation(j.target,size)
                self._totals.pop(j.target,None)
            elif extra>0:
                old.reserved=size
                self._totals.pop(j.target,None)
        self.audit()

    def write(self,job,mb):
        r=self.entries.get(job.key)
        if r is None or not job.admitted or not math.isfinite(mb) or mb < -1e-9:
            raise AssertionError('write without valid admission')
        if r.actual+mb>r.reserved+1e-7:raise AssertionError('write exceeds reservation')
        r.actual+=mb
        job.resident_mb+=mb
        if not 0<=r.actual<=r.reserved+1e-7:raise AssertionError('invalid materialized KV')

    def adjust_actual(self,*args):raise ValueError('staged jobs not supported by lean forecast')
    def shrink(self,*args):raise ValueError('staged jobs not supported by lean forecast')


class LeanEngine(ResourceEngine):
    def advance(self,t,dt):
        result=super().advance(t,dt)
        if self.memory is not None:self.memory.audit()
        return result


def clone(engine):
    if any(j.work is not None for j in engine.jobs.values()):
        raise ValueError('lean forecast supports ordinary jobs only')
    memory=LeanMemory(engine.servers,engine.memory.c) if engine.memory is not None else None
    result=LeanEngine(copy.deepcopy(engine.servers),engine.gpu_order,engine.recovery_priority,memory)
    result.jobs=copy.deepcopy(engine.jobs)
    if memory is not None:
        memory.entries=copy.deepcopy(engine.memory.entries)
        memory.audit()
    result.last_end=engine.last_end
    result.ledger=ByteLedger()
    return result


class LeanForecast(QueueForecast):
    # __init__ intentionally retains the reference pre-step snapshot semantics.
    # The private execution below mirrors QueueForecast.run; differential tests
    # are mandatory when either implementation changes.
    def run(self,plans,horizon=60.):
        e=clone(self.engine)
        e.last_end=self.now
        c,rd=self.params.kv_mb_per_token,self.params.decode_rate
        infos=dict(self.preps)
        for p in plans:
            if p.uid in infos or any(j.user_id==p.uid for j in e.jobs.values()):
                raise ValueError('duplicate forecast user')
            infos[p.uid]=( ('prep',p.uid,p.session,p.epoch,p.target),p )
        finished,prefix,admitted,handled={},{},{},set()
        for j in e.jobs.values():
            if j.prefix_done_t is not None:prefix[j.user_id]=j.prefix_done_t
        for step in range(math.ceil(horizon/self.dt)):
            t,end=self.now+step*self.dt,self.now+(step+1)*self.dt
            due=[(uid,key,p) for uid,(key,p) in infos.items() if uid not in handled and p.deadline<=t+EPS]
            arrivals={uid for uid,_,_ in due};rates={}
            for _,_,p in due:
                other=[j for j in e.jobs.values() if j.target==p.target and j.user_id not in arrivals]
                cohort=sum(x.target==p.target for _,_,x in due);srv=e.servers[p.target]
                rates[p.target]=(srv.prefill_share(cohort+sum(j.gpu_remaining>EPS for j in other)),
                    srv.backhaul_bw/max(1,cohort+sum(j.link_remaining>EPS for j in other)))
            for uid,key,p in due:
                old=e.jobs.get(key)
                usable=old is not None and (e.memory is None or key in e.memory.entries)
                v,bw=rates[p.target]
                if usable:
                    _,gpu,xfer=residual_recovery(old.gpu_remaining,old.link_remaining/c,c,v,bw,True)
                    already=old.resident_mb
                else:
                    context=min(self.max_context,p.tokens+rd*(t-self.now))
                    gpu=optimal_prefill_length(context,c,v,bw);xfer,already=context-gpu,0.
                newkey=('move',uid,p.session,-1)
                if usable and e.memory is not None:e.memory.promote(key,newkey,p.target,already)
                if old is not None:e.cancel(key)
                j=Job(newkey,uid,p.session,p.target,'recovery',t,t,gpu,xfer*c,self.params.activation_latency,
                      memory_required_mb=already+gpu*c+xfer*c,resident_mb=already)
                e.add(j);handled.add(uid)
            for uid,(key,p) in infos.items():
                if uid in handled or key in e.jobs or p.start>t+EPS:continue
                context=min(self.max_context,p.tokens+rd*(t-self.now))
                e.add(Job(key,uid,p.session,p.target,'prep',t,p.deadline,context,0))
            for uid,(key,p) in infos.items():
                if key not in e.jobs:continue
                j=e.jobs[key];context=min(self.max_context,p.tokens+rd*(t-self.now))
                predicted=max(context,min(self.max_context,context+rd*(max(0,p.deadline-t)+self.dt)))
                j.memory_required_mb=max(predicted*c,j.resident_mb+j.gpu_remaining*c+j.link_remaining)
            before=[(j,j.gpu_done,j.link_done) for j in e.jobs.values()]
            _,completed=e.advance(t,self.dt)
            for j,gd,ld in before:
                if e.memory is None:j.resident_mb+=(j.gpu_done-gd)*c+j.link_done-ld
                if j.admitted:admitted.setdefault(j.user_id,t)
                if j.prefix_done_t is not None:prefix.setdefault(j.user_id,j.prefix_done_t)
            for uid,(key,p) in infos.items():
                if key in e.jobs:
                    growth=max(0.,min(self.max_context,p.tokens+rd*(end-self.now))-
                        min(self.max_context,p.tokens+rd*(t-self.now)))
                    e.jobs[key].link_remaining+=growth*c
            for j in completed:
                finished[j.user_id]=end
                if e.memory is not None:e.memory.release(j.key)
            if not e.jobs and len(handled)==len(infos):break
        if e.memory is not None:e.memory.audit()
        return dict(finished=finished,prefix=prefix,admitted=admitted,
            pending=[j.user_id for j in e.jobs.values()],end=self.now+horizon,forecast_sent_mb=e.ledger.sent_mb)


class LeanFull(QueueCoordinated):
    def reset(self):
        super().reset();self.snapshot_count=0;self.traffic_records=[]
    def observe_execution(self,engine,users,t,dt,params,max_context):
        self.forecast=LeanForecast(engine,users,t,dt,params,max_context,self.level)
        self._users_now={u.id:u for u in users};self.snapshot_count+=1


class LazyFull(LeanFull):
    def observe_execution(self,engine,users,t,dt,params,max_context):
        self._current=(engine,users,t,dt,params,max_context)
        self.forecast=None
    def on_step(self,t,dt,users,servers,params,predictions,loads,metrics):
        # Conservative needs-plan test, before the reference on_step mutates
        # users/preps. Filtering by confidence later may make extra work, never
        # suppress required work. No cross-time snapshot reuse.
        needs=False;tol=max(self.grid,dt)
        for u in users:
            if u.prep is not None:continue
            if u.hops>0 and u.history and t-u.history[-1][1]>=self.settle_grace:continue
            pred=predictions.get(u.id)
            if pred is None or pred.target==u.anchor:continue
            pl=self.plans.get(u.id)
            if pl is None or pl['target']!=pred.target or abs(pl['t_ho']-pred.t_ho)>tol:
                needs=True;break
        if needs:LeanFull.observe_execution(self,*self._current)
        return super().on_step(t,dt,users,servers,params,predictions,loads,metrics)



class OptimizedQueueCoordinated(LazyFull):
    """Reference Full: lean private replay + snapshots only for new plans."""
    implementation_variant = "lean-memory-lazy-snapshot-v1"
