"""Step 3: event-driven, bounded replanning on frozen Full (not guard stacking).

Only future, never-triggered retained plans can move. Admission/execution stay
unchanged. Conditional forecasts are not guarantees about unknown future work.
"""
from dataclasses import replace
import math
import time

import burst_experiment  # existing sim import path
from coordination_policies import trigger_cycle
from policies import PallasApprox
from queue_coordinated import QueueCoordinated
from queue_forecast import PreparationPlan

ALLOWANCE = .25
MAX_TRIALS = 32
MAX_MOVES = 1


def assess(before, after, deadlines, groups, spent, min_gain, allowance=ALLOWANCE):
    """Paired known work only; reject missing/nonfinite completion, group harm,
    cumulative positive decision-induced harm, or less than one tick total gain.
    """
    ids = set(deadlines)
    missing = sorted(i for i in ids if any(
        i not in r['finished'] or not math.isfinite(r['finished'][i])
        for r in (before, after)))
    if missing:
        return dict(ok=False, reasons=['unresolved'], missing=missing)
    a = {i:max(0.,before['finished'][i]-deadlines[i]) for i in ids}
    b = {i:max(0.,after['finished'][i]-deadlines[i]) for i in ids}
    harm = {i:max(0.,b[i]-a[i]) for i in ids}
    gain = sum(a.values())-sum(b.values())
    reasons = []
    stats = {}
    for label, members in dict(groups, all=sorted(ids)).items():
        if not members:
            continue
        x,y = [a[i] for i in members], [b[i] for i in members]
        stats[label] = dict(before_mean=sum(x)/len(x), after_mean=sum(y)/len(y),
                            before_max=max(x), after_max=max(y))
        if sum(y)>sum(x)+1e-9 or max(y)>max(x)+1e-9:
            reasons.append(label+'-harm')
    if any(spent.get(i,0.)+harm[i]>allowance+1e-9 for i in ids):
        reasons.append('cumulative-harm')
    if gain < min_gain-1e-9:
        reasons.append('insufficient-gain')
    return dict(ok=not reasons, reasons=reasons, missing=[], gain=gain,
                harm=harm, groups=stats)


class BoundedReplan(QueueCoordinated):
    def __init__(self, enabled=True):
        self.enabled = enabled
        super().__init__('memory')
        if enabled:
            self.name = 'queue-bounded-replan-v1'

    def reset(self):
        super().reset()
        self.replan_records = []
        self.replan_moves = {}
        self.replan_spent = {}
        self.replan_last = {}

    def _plan_target(self, srv, cands, active, kept, t, dt, params):
        new, triggers = super()._plan_target(srv,cands,active,kept,t,dt,params)
        if not self.enabled or not new:
            return new,triggers
        started = time.perf_counter()
        calls = self.forecast_calls
        users = self._users_now
        def key(uid, target=srv.id):
            return (uid,users[uid].session,target)
        plans = [PreparationPlan(p['uid'],users[p['uid']].session,
                    users[p['uid']].epoch+1,srv.id,users[p['uid']].tokens,
                    max(t,p['start']),p['t_ho']) for p in list(kept)+list(new.values())]
        def forecast(ps):
            self.forecast_calls += 1
            return self.forecast.run(ps)
        baseline = forecast(plans)
        deadlines = {p.uid:p.deadline for p in plans}
        targets = {p.uid:p.target for p in plans}
        prep_ids = set(deadlines)
        recovery_ids = set()
        for j in self.forecast.engine.jobs.values():
            targets[j.user_id] = j.target
            if j.background:
                deadlines[j.user_id] = self.forecast.preps[j.user_id][1].deadline
                prep_ids.add(j.user_id)
            else:
                deadlines[j.user_id] = j.release
                recovery_ids.add(j.user_id)
        groups = dict(preparation=sorted(prep_ids), recovery=sorted(recovery_ids))
        spent = {i:self.replan_spent.get(key(i,targets[i]),0.) for i in deadlines}
        selfcheck = assess(baseline,baseline,deadlines,groups,spent,0.)
        old = {p['uid']:p for p in kept}
        previous = {i:self.replan_last.get(key(i)) for i in old}
        degraded = [i for i in old if previous[i] is not None and
                    baseline['finished'].get(i,float('inf'))>previous[i]+dt-1e-9]
        jobs = {j.user_id for j in self.forecast.engine.jobs.values()}
        # Parent collected triggers for due kept plans before this hook. Never
        # modify those; a moved future plan may add ONE new trigger below.
        eligible = [p for p in plans if p.uid in old and p.uid not in jobs and
            users[p.uid].prep is None and p.start >= t+dt-1e-9 and
            p.deadline >= t+2*dt-1e-9 and self.replan_moves.get(key(p.uid),0)<MAX_MOVES]
        eligible.sort(key=lambda p:(-max(0.,baseline['finished'].get(p.uid,t)-p.deadline),p.deadline,p.uid))
        trials, best = [], None
        status = 'no-degradation'
        if not selfcheck['ok']:
            status = 'reference-unresolved'
        elif degraded and not eligible:
            status = 'no-eligible-plan'
        elif degraded:
            status = 'no-acceptable-candidate'
            for p in eligible:
                window = PallasApprox._select_window(self,p.deadline-t,p.tokens,
                            self.obs_rp[srv.id],self.obs_bw[srv.id],params)
                early = p.deadline-min(window+1.,self.t_max,p.deadline-t)
                choices = [t,p.start-.5,p.start+.5,early]
                seen = {p.start}
                for when in choices:
                    start = trigger_cycle(max(t,p.deadline-self.t_max,
                                              min(when,p.deadline-dt)),t,dt)
                    if start in seen:
                        continue
                    seen.add(start)
                    trial = [replace(q,start=start) if q.uid==p.uid else q for q in plans]
                    result = forecast(trial)
                    check = assess(baseline,result,deadlines,groups,spent,dt)
                    trials.append(dict(uid=p.uid,start=start,finish=result['finished'],check=check))
                    if check['ok'] and (best is None or check['gain']>best[0]+1e-9):
                        best = check['gain'],p,start,result,check
                    if len(trials)>=MAX_TRIALS:
                        break
                if len(trials)>=MAX_TRIALS:
                    break
        selected = baseline
        changed = None
        if best is not None:
            _,p,start,selected,check = best
            pl = old[p.uid]
            changed = dict(uid=p.uid,session=p.session,target=p.target,
                before_start=pl['start'],after_start=start,previous_moves=self.replan_moves.get(key(p.uid),0))
            pl.update(start=start,tw=p.deadline-start,
                dur=max(0.,selected['prefix'].get(p.uid,p.deadline)-start),
                predicted_finish=selected['finished'][p.uid],
                predicted_admission=selected['admitted'].get(p.uid))
            self._chosen[p.uid] = dict(pl,session=p.session)
            self.replan_moves[key(p.uid)] = changed['previous_moves']+1
            for i,harm in check['harm'].items():
                self.replan_spent[key(i,targets[i])] = spent[i]+harm
            if start-t < dt-1e-9:
                triggers.append((users[p.uid],True))
            status = 'accepted'
        for i,finish in selected['finished'].items():
            self.replan_last[key(i,targets[i])] = finish
        self.replan_records.append(dict(t=t,dt=dt,target=srv.id,status=status,new_ids=sorted(new),
            retained_ids=sorted(old),eligible_ids=[p.uid for p in eligible],degraded_ids=degraded,
            original_starts={p.uid:p.start for p in plans},
            selected_starts={p.uid:(changed['after_start'] if changed and p.uid==changed['uid'] else p.start) for p in plans},
            jobs=sorted(jobs),previous_finish=previous,deadlines=deadlines,groups=groups,
            baseline_finish=baseline['finished'],selected_finish=selected['finished'],
            spent_before=spent,spent_after={i:self.replan_spent.get(key(i,targets[i]),0.) for i in deadlines},
            trials=trials,changed=changed,extra_forecast_calls=self.forecast_calls-calls,
            seconds=time.perf_counter()-started))
        return new,triggers
