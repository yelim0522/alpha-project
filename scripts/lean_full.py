"""Compatibility exports for the staged pilot; traffic remains opt-in only.

Stages 1/2 now live in sim/optimized_coordinated.py and are used by the main
Full factory. Keep original stage names here for diagnostic callers.
"""
import external_policy_pilot  # establish sim import path for script callers
from optimized_coordinated import (
    ByteLedger, LeanMemory, LeanEngine, clone, LeanForecast, LeanFull, LazyFull,
)
from queue_forecast import PreparationPlan
from coordination_policies import trigger_cycle

def traffic_choice(candidates,reference,dt):
    """Guard frozen before pilot: nobody known finishes later; at most one dt
    increase in original objective (only early holding/externality can trade).
    Never reward unfinished work; require exactly matching completed sets.
    No statistical/real-world safety guarantee follows from this local check.
    """
    base=reference[2]
    if base['pending']:return reference
    valid=[]
    for item in candidates:
        cost,_,r=item
        if r['pending'] or set(r['finished'])!=set(base['finished']):continue
        if cost>reference[0]+dt+1e-12:continue
        if any(r['finished'][uid]>end+1e-9 for uid,end in base['finished'].items()):continue
        if r['forecast_sent_mb']<base['forecast_sent_mb']-1e-7:valid.append(item)
    return min(valid,key=lambda x:(x[2]['forecast_sent_mb'],x[0])) if valid else reference


class TrafficFull(LazyFull):
    def _plan_target(self,srv,cands,active,kept,t,dt,params):
        if self.forecast is None:raise RuntimeError('missing current snapshot')
        def spec(u,start,deadline):
            return PreparationPlan(u.id,u.session,u.epoch+1,srv.id,u.tokens,start,deadline)
        scheduled=[spec(self._users_now[p['uid']],max(t,p['start']),p['t_ho'])
                   for p in kept if p['uid'] in self._users_now]
        new,triggers={},[]
        for u,pred in sorted(cands,key=lambda x:(x[1].t_ho,x[0].id)):
            remaining=pred.t_ho-t
            if remaining<=0:continue
            baseline=self.forecast.run(scheduled);self.forecast_calls+=1
            best,seen,choices=None,set(),[]
            for tw in self._windows(min(self.t_max,remaining)):
                start=trigger_cycle(pred.t_ho-tw,t,dt)
                if start in seen:continue
                seen.add(start);candidate=spec(u,start,pred.t_ho)
                result=self.forecast.run(scheduled+[candidate]);self.forecast_calls+=1
                finish=result['finished'].get(u.id,result['end'])
                sit=max(0,finish-pred.t_ho)
                early=max(0,pred.t_ho-result['prefix'].get(u.id,pred.t_ho))
                externality=sum(max(0,result['finished'].get(uid,result['end'])-old)
                                for uid,old in baseline['finished'].items())
                cost=self.alpha*sit+(1-self.alpha)*early+self.beta*externality
                item=(cost,candidate,result);choices.append(item)
                if best is None or cost<best[0]-1e-12:best=item
            chosen_item=traffic_choice(choices,best,dt)
            _,chosen,result=chosen_item
            self.traffic_records.append(dict(t=t,uid=u.id,changed=chosen_item is not best,
                reference_cost=best[0],chosen_cost=chosen_item[0],
                reference_start=best[1].start,chosen_start=chosen.start,
                reference_mb=best[2]['forecast_sent_mb'],chosen_mb=result['forecast_sent_mb'],
                reference_finished=best[2]['finished'],chosen_finished=result['finished'],
                reference_pending=best[2]['pending'],chosen_pending=result['pending']))
            scheduled.append(chosen)
            duration=max(0,result['prefix'].get(u.id,result['end'])-chosen.start)
            pl=dict(uid=u.id,target=srv.id,t_ho=pred.t_ho,start=chosen.start,
                tw=pred.t_ho-chosen.start,dur=duration,stream=True,
                predicted_finish=result['finished'].get(u.id),
                predicted_admission=result['admitted'].get(u.id),created_t=t)
            new[u.id]=pl;self._chosen[u.id]=dict(pl,session=u.session)
            if chosen.start-t<dt-1e-9:triggers.append((u,True))
        return new,triggers
