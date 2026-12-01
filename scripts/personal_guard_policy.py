"""Opt-in step-2 candidate: local joint-forecast delay guard for NEW plans only.

The frozen QueueCoordinated and execution/memory kernels remain untouched.
This is not replanning: previously accepted starts and active jobs are fixed.
Bounds are conditional on the current snapshot, not real-world guarantees.
"""
import math
import time

import burst_experiment  # establishes the existing sim import path
from coordination_policies import trigger_cycle
from policies import PallasApprox
from queue_coordinated import QueueCoordinated
from queue_forecast import PreparationPlan


def guard_violation(result, bounds):
    """Missing completion is uncertified, not a successful horizon completion."""
    missing = sorted(uid for uid in bounds if uid not in result['finished'])
    excess = {uid: max(0., result['finished'][uid]-limit)
              for uid, limit in bounds.items() if uid in result['finished']}
    return dict(missing=missing, excess=excess,
                feasible=not missing and all(x <= 1e-9 for x in excess.values()))


class PersonalGuard(QueueCoordinated):
    def __init__(self, allowance=.25, enabled=True):
        if not math.isfinite(allowance) or allowance < 0:
            raise ValueError('allowance must be finite and nonnegative')
        self.allowance, self.enabled = allowance, enabled
        super().__init__('memory')
        if enabled:
            self.name = 'queue-personal-guard-v1'

    def reset(self):
        super().reset()
        self.guard_records = []

    def _plan_target(self, srv, cands, active, kept, t, dt, params):
        started = time.perf_counter()
        new, original_triggers = super()._plan_target(srv, cands, active, kept, t, dt, params)
        original_seconds = time.perf_counter()-started
        if not self.enabled or not new:
            return new, original_triggers
        started = time.perf_counter()
        calls_before = self.forecast_calls
        users = self._users_now

        def spec(pl, start=None):
            u = users[pl['uid']]
            return PreparationPlan(u.id, u.session, u.epoch+1, srv.id, u.tokens,
                max(t, pl['start']) if start is None else start, pl['t_ho'])

        fixed = [spec(p) for p in kept if p['uid'] in users]
        original = [spec(p) for p in new.values()]
        early = []
        for p in original:
            remaining = p.deadline-t
            window = PallasApprox._select_window(self, remaining, p.tokens,
                self.obs_rp[srv.id], self.obs_bw[srv.id], params)
            window = min(window+1., self.t_max, remaining)
            early.append(PreparationPlan(p.uid, p.session, p.epoch, p.target,
                p.tokens, trigger_cycle(p.deadline-window, t, dt), p.deadline))

        def run(plans):
            self.forecast_calls += 1
            return self.forecast.run(fixed+plans)

        full_result, early_result = run(original), run(early)
        current_ids = {p.uid for p in original}
        protected = {p.uid for p in fixed} | {j.user_id for j in self.forecast.engine.jobs.values()}
        known = current_ids | protected
        bounds = {}
        missing_reference = []
        for uid in sorted(known):
            ref = early_result if uid in current_ids else full_result
            if uid not in ref['finished']:
                missing_reference.append(uid)
            else:
                bounds[uid] = ref['finished'][uid]+self.allowance

        original_check = guard_violation(full_result, bounds)
        evaluations = []
        chosen_plans, chosen_result = original, full_result
        status = 'original-safe'
        # Uncertified references abstain. We do not turn a 60s truncation into
        # either an infinite delay or a successful bound.
        if missing_reference:
            status = 'reference-unresolved'
        elif not original_check['feasible']:
            # Bounded initial-plan repair set: all-early plus every single-user
            # window replacement around the Full batch. No retained plan moves,
            # and failure means no feasible option IN THIS SET (not globally).
            candidates = [early]
            for i, p in enumerate(original):
                starts = [trigger_cycle(p.deadline-w, t, dt)
                          for w in self._windows(min(self.t_max, p.deadline-t))]
                starts.append(early[i].start)
                for s in sorted(set(starts)):
                    replacement = PreparationPlan(p.uid, p.session, p.epoch,
                        p.target, p.tokens, s, p.deadline)
                    candidates.append(original[:i]+[replacement]+original[i+1:])
            seen = {tuple(p.start for p in original)}
            best = None
            # Used only to rank feasible repairs. Keep Full's own SIT/early
            # weights; account for positive delay imposed on already-known jobs.
            no_new = self.forecast.run(fixed)
            self.forecast_calls += 1
            for plans in candidates:
                key = tuple(p.start for p in plans)
                if key in seen:
                    continue
                seen.add(key)
                result = early_result if key == tuple(p.start for p in early) else run(plans)
                check = guard_violation(result, bounds)
                own = sum(max(0., result['finished'].get(p.uid, result['end'])-p.deadline)
                          for p in plans)
                ready = sum(max(0., p.deadline-result['prefix'].get(p.uid, p.deadline))
                            for p in plans)
                externality = sum(max(0., result['finished'].get(uid, result['end'])-finish)
                                  for uid, finish in no_new['finished'].items())
                cost = self.alpha*own+(1-self.alpha)*ready+self.beta*externality
                evaluations.append(dict(starts=list(key), cost=cost, **check))
                if check['feasible'] and (best is None or cost < best[0]-1e-12):
                    best = cost, plans, result
            if best is None:
                status = 'no-feasible-candidate'
            else:
                _, chosen_plans, chosen_result = best
                status = 'repaired-new-plans'

        selected_check = guard_violation(chosen_result, bounds)
        self.guard_records.append(dict(t=t, target=srv.id, new_ids=sorted(current_ids),
            protected_ids=sorted(protected), allowance_s=self.allowance,
            original_starts={p.uid:p.start for p in original},
            reference_starts={p.uid:p.start for p in early},
            selected_starts={p.uid:p.start for p in chosen_plans},
            full_finish=full_result['finished'], reference_finish=early_result['finished'],
            selected_finish=chosen_result['finished'], bounds=bounds,
            reference_missing=missing_reference, original_check=original_check,
            selected_check=selected_check, candidates=evaluations, status=status,
            original_plan_seconds=original_seconds, guard_seconds=time.perf_counter()-started,
            extra_forecast_calls=self.forecast_calls-calls_before))
        if status != 'repaired-new-plans':
            return new, original_triggers
        if not selected_check['feasible']:
            raise AssertionError('accepted an uncertified repair')
        for p in chosen_plans:
            pl = new[p.uid]
            pl.update(start=p.start, tw=p.deadline-p.start,
                dur=max(0., chosen_result['prefix'].get(p.uid, chosen_result['end'])-p.start),
                predicted_finish=chosen_result['finished'].get(p.uid),
                predicted_admission=chosen_result['admitted'].get(p.uid))
            self._chosen[p.uid] = dict(pl, session=p.session)
        return new, [(users[p.uid], True) for p in chosen_plans if p.start-t < dt-1e-9]
