"""Opt-in exact memoization within ONE target-planning call, never across time.

Frozen Full/Replan/QueueForecast code stays unchanged. Logical calls and search
budgets are unchanged; only duplicate private replays can be skipped.
"""
from collections import OrderedDict
import copy
import time

from bounded_replan_policy import BoundedReplan, QueueCoordinated

MAX_ENTRIES = 128


class ForecastMemo:
    def __init__(self, forecast, enabled=True, capacity=MAX_ENTRIES):
        if not isinstance(capacity,int) or capacity<1:
            raise ValueError('positive integer capacity required')
        self.forecast,self.enabled,self.capacity=forecast,enabled,capacity
        self.cache=OrderedDict()
        self.requests=self.hits=self.evaluations=self.evictions=self.peak_entries=0

    def __getattr__(self,name):
        return getattr(self.forecast,name)

    def run(self, plans, horizon=60.):
        # Ordered immutable PreparationPlans: include tokens/session/epoch/target,
        # exact floats and horizon. Do not sort, round, or key by user ids only.
        plans=tuple(plans)
        key=(plans,horizon)
        self.requests+=1
        if self.enabled and key in self.cache:
            self.hits+=1
            self.cache.move_to_end(key)
            return copy.deepcopy(self.cache[key])
        self.evaluations+=1
        result=self.forecast.run(plans,horizon=horizon)
        if self.enabled:
            self.cache[key]=copy.deepcopy(result)
            if len(self.cache)>self.capacity:
                self.cache.popitem(last=False)
                self.evictions+=1
            self.peak_entries=max(self.peak_entries,len(self.cache))
        return result


class CacheInstrumentation:
    def __init__(self, cache_enabled=True):
        self.cache_enabled=cache_enabled
        super().__init__()

    def reset(self):
        super().reset()
        self.cache_records=[]
        self.plan_decisions=[]

    def _plan_target(self,srv,cands,active,kept,t,dt,params):
        original=self.forecast
        memo=ForecastMemo(original,self.cache_enabled)
        self.forecast=memo
        started=time.perf_counter()
        try:
            new,triggers=super()._plan_target(srv,cands,active,kept,t,dt,params)
        finally:
            # Discard entries after this call, including on exceptions. Never
            # reuse after observe_execution, another target, or reset/session.
            self.forecast=original
        elapsed=time.perf_counter()-started
        self.cache_records.append(dict(t=t,target=srv.id,requests=memo.requests,
            hits=memo.hits,evaluations=memo.evaluations,evictions=memo.evictions,
            peak_entries=memo.peak_entries,seconds=elapsed))
        self.plan_decisions.append(copy.deepcopy(dict(t=t,target=srv.id,new=new,
            kept=kept,triggers=[(u.id,stream) for u,stream in triggers])))
        return new,triggers


class CachedFull(CacheInstrumentation,QueueCoordinated):
    pass


class CachedReplan(CacheInstrumentation,BoundedReplan):
    pass
