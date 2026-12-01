"""Greedy temporal coordination using a private replay of current execution.

Three opt-in levels isolate FCFS forecast, ongoing recovery work, and memory.
Always stream; sticky plans and original objective weights retained. Exact
service rules do not imply an oracle forecast of future mobility or workloads.
"""
from policies import Coordinated
from coordination_policies import trigger_cycle
from queue_forecast import PreparationPlan, QueueForecast


class QueueCoordinated(Coordinated):
    def __init__(self, level='memory'):
        self.level = level
        super().__init__(suffix_mode=False, edf=False, detour=False,
                         label='queue-'+level+'-v1')

    def reset(self):
        super().reset()
        self.forecast = None
        self.forecast_records = []
        self.forecast_calls = 0
        self._chosen = {}

    def observe_execution(self, engine, users, t, dt, params, max_context):
        self.forecast = QueueForecast(engine, users, t, dt, params, max_context, self.level)
        self._users_now = {u.id: u for u in users}

    def _plan_target(self, srv, cands, active, kept, t, dt, params):
        if self.forecast is None:
            raise RuntimeError('queue policy requires unified execution snapshot')
        def spec(u, start, deadline):
            return PreparationPlan(u.id, u.session, u.epoch+1, srv.id, u.tokens, start, deadline)
        scheduled = [spec(self._users_now[p['uid']], max(t,p['start']), p['t_ho'])
                     for p in kept if p['uid'] in self._users_now]
        new, triggers = {}, []
        for u, pred in sorted(cands, key=lambda x:(x[1].t_ho,x[0].id)):
            remaining = pred.t_ho-t
            if remaining <= 0:
                continue
            baseline = self.forecast.run(scheduled)
            self.forecast_calls += 1
            best, seen = None, set()
            for tw in self._windows(min(self.t_max,remaining)):
                start = trigger_cycle(pred.t_ho-tw,t,dt)
                if start in seen:
                    continue
                seen.add(start)
                candidate = spec(u,start,pred.t_ho)
                result = self.forecast.run(scheduled+[candidate])
                self.forecast_calls += 1
                finish = result['finished'].get(u.id,result['end'])
                sit = max(0,finish-pred.t_ho)
                early = max(0,pred.t_ho-result['prefix'].get(u.id,pred.t_ho))
                externality = sum(max(0,result['finished'].get(uid,result['end'])-old)
                                  for uid,old in baseline['finished'].items())
                cost = self.alpha*sit+(1-self.alpha)*early+self.beta*externality
                if best is None or cost < best[0]-1e-12:
                    best = (cost,candidate,result)
            _, chosen, result = best
            scheduled.append(chosen)
            duration = max(0,result['prefix'].get(u.id,result['end'])-chosen.start)
            pl = dict(uid=u.id,target=srv.id,t_ho=pred.t_ho,start=chosen.start,
                      tw=pred.t_ho-chosen.start,dur=duration,stream=True,
                      predicted_finish=result['finished'].get(u.id),
                      predicted_admission=result['admitted'].get(u.id),created_t=t)
            new[u.id] = pl
            self._chosen[u.id] = dict(pl,session=u.session)
            if chosen.start-t < dt-1e-9:
                triggers.append((u,True))
        return new,triggers

    def _trigger(self, user, target, t, deadline, stream_suffix=True, planned=None):
        super()._trigger(user,target,t,deadline,stream_suffix,planned)
        p = self._chosen.get(user.id)
        if p is not None and p['session'] == user.session:
            self.forecast_records.append(dict(p,trigger_t=t))
