"""Recovery-split reference and adopted Full implementation; not ctHO reproduction.

At the resource boundary, before any newly submitted recovery receives service,
try replacing 10/25/50% of its unsent KV with GPU recomputation. Replay the
current jobs AND known unstarted Full plans. No extra memory or free service.
Guard compares every known completion against the unmodified whole-batch
reference; unknown arrivals and prediction changes remain unprotected.
"""
import math

from compact_forecast import CompactForecast, SharedGrowthFull, clone
from queue_forecast import PreparationPlan
from unified_resources import EPS


def replace_transfer(job, fraction, c):
    if (job.work is not None or job.background or job.gpu_done != 0 or job.link_done != 0
            or not 0 < fraction <= 1 or not math.isfinite(c) or c <= 0):
        raise ValueError('replacement requires a fresh ordinary recovery')
    old_floor = job.minimum_memory(c)
    moved = job.link_remaining*fraction
    job.link_remaining -= moved
    job.gpu_remaining += moved/c
    if not math.isclose(old_floor,job.minimum_memory(c),abs_tol=1e-7,rel_tol=1e-12):
        raise AssertionError('split lost or duplicated KV')
    if job.minimum_memory(c) > job.memory_required_mb+1e-7:
        raise AssertionError('split exceeds original reservation')
    return moved


def safe_result(candidate, reference, min_saving_mb=1.):
    return (not reference['pending'] and not candidate['pending']
        and set(reference['finished']) == set(candidate['finished'])
        and all(candidate['finished'][uid] <= end+1e-9
                for uid,end in reference['finished'].items())
        and candidate['forecast_sent_mb'] <= reference['forecast_sent_mb']-min_saving_mb)


class QueueSplitFull(SharedGrowthFull):
    implementation_variant = 'queue-recovery-split-reference-v1'
    fractions = (.1,.25,.5)
    min_saving_mb = 1.

    def reset(self):
        super().reset()
        self.split_records = []
        self.split_forecasts = 0
        self._split_seen = set()

    def bind_execution(self, engine, cfg, params):
        self.live_engine, self.cfg, self.split_params = engine,cfg,params

    def execution_events(self):
        return self.split_records

    def prepare_resources(self, t):
        engine = self.live_engine
        fresh = sorted((j for j in engine.jobs.values() if j.kind == 'recovery'
            and j.work is None and abs(j.release-t) <= EPS and j.key not in self._split_seen
            and j.gpu_done == j.link_done == 0 and j.link_remaining >= self.min_saving_mb),
            key=lambda j:(j.release,j.user_id,j.key))
        if not fresh:
            return
        self._split_seen.update(j.key for j in fresh)
        if not hasattr(self,'_current') or self._current[2] != t:
            raise RuntimeError('current boundary observation required')
        users = self._current[1]
        by_id = {u.id:u for u in users}
        occupied = {j.user_id for j in engine.jobs.values()}
        plans = []
        for uid,pl in self.plans.items():
            u=by_id.get(uid)
            if u is None or uid in occupied or u.prep is not None:
                continue
            if self._chosen.get(uid,{}).get('session') != u.session:
                continue
            plans.append(PreparationPlan(uid,u.session,u.epoch+1,pl['target'],u.tokens,
                max(t,pl['start']),pl['t_ho']))
        def replay(e):
            self.split_forecasts += 1
            return CompactForecast(e,users,t,self.cfg.dt,self.split_params,
                self.cfg.max_context,share_growth=True).run(plans)
        working = clone(engine)
        reference = replay(working)
        if reference['pending']:
            return
        reference_bytes = reference['forecast_sent_mb']
        selected = reference
        for job in fresh:
            best = None
            for fraction in self.fractions:
                trial = clone(working)
                moved = replace_transfer(trial.jobs[job.key],fraction,self.split_params.kv_mb_per_token)
                result = replay(trial)
                if (safe_result(result,reference,self.min_saving_mb)
                        and result['forecast_sent_mb'] < selected['forecast_sent_mb']-1e-7
                        and (best is None or result['forecast_sent_mb'] < best[0]['forecast_sent_mb'])):
                    best = result,trial,fraction,moved
            if best is None:
                continue
            selected,working,fraction,moved = best
            self.split_records.append(dict(event='recovery-split',t=t,uid=job.user_id,
                key=list(job.key),fraction=fraction,replaced_mb=moved,
                before_gpu_tokens=job.gpu_remaining,before_transfer_mb=job.link_remaining,
                after_gpu_tokens=working.jobs[job.key].gpu_remaining,
                after_transfer_mb=working.jobs[job.key].link_remaining,
                reference_mb=reference_bytes,chosen_mb=selected['forecast_sent_mb'],
                reference_finished=reference['finished'],chosen_finished=selected['finished'],
                known_unstarted_plans=len(plans),memory_required_mb=job.memory_required_mb))
        # All service occurs later in the unchanged actual engine. Reservation
        # totals/ownership and already transferred data are not rewritten.
        for job in fresh:
            chosen = working.jobs[job.key]
            job.gpu_remaining,job.link_remaining = chosen.gpu_remaining,chosen.link_remaining


class RecoveryFull(QueueSplitFull):
    """Same choices as QueueSplitFull, with one private snapshot per boundary.

    Candidate work is changed only on that private snapshot. run() clones it
    before service. Reuse deterministic growth cells, never execution results.
    No state is reused across boundaries or real users' prediction updates.
    """
    implementation_variant = 'queue-recovery-split-shared-snapshot-v1'
    formal_name = 'Q-MAC'
    formal_expansion = 'Queue- and Memory-Aware Migration Coordination'
    recovery_forecast_type = CompactForecast

    def prepare_resources(self, t):
        engine = self.live_engine
        fresh = sorted((j for j in engine.jobs.values() if j.kind == 'recovery'
            and j.work is None and abs(j.release-t) <= EPS and j.key not in self._split_seen
            and j.gpu_done == j.link_done == 0 and j.link_remaining >= self.min_saving_mb),
            key=lambda j:(j.release,j.user_id,j.key))
        if not fresh:
            return
        self._split_seen.update(j.key for j in fresh)
        if not hasattr(self,'_current') or self._current[2] != t:
            raise RuntimeError('current boundary observation required')
        users = self._current[1]
        by_id = {u.id:u for u in users}
        occupied = {j.user_id for j in engine.jobs.values()}
        plans = []
        for uid,pl in self.plans.items():
            u = by_id.get(uid)
            if u is None or uid in occupied or u.prep is not None:
                continue
            if self._chosen.get(uid,{}).get('session') != u.session:
                continue
            plans.append(PreparationPlan(uid,u.session,u.epoch+1,pl['target'],u.tokens,
                max(t,pl['start']),pl['t_ho']))
        forecast = self.recovery_forecast_type(engine,users,t,self.cfg.dt,self.split_params,
            self.cfg.max_context,share_growth=True)

        def replay():
            self.split_forecasts += 1
            return forecast.run(plans)

        reference = replay()
        if reference['pending']:
            return
        selected = reference
        for job in fresh:
            private = forecast.engine.jobs[job.key]
            original = private.gpu_remaining, private.link_remaining
            best = None
            for fraction in self.fractions:
                try:
                    moved = replace_transfer(private,fraction,self.split_params.kv_mb_per_token)
                    result = replay()
                    work = private.gpu_remaining, private.link_remaining
                finally:
                    private.gpu_remaining, private.link_remaining = original
                if (safe_result(result,reference,self.min_saving_mb)
                        and result['forecast_sent_mb'] < selected['forecast_sent_mb']-1e-7
                        and (best is None or result['forecast_sent_mb'] < best[0]['forecast_sent_mb'])):
                    best = result,work,fraction,moved
            if best is None:
                continue
            selected,work,fraction,moved = best
            private.gpu_remaining, private.link_remaining = work
            self.split_records.append(dict(event='recovery-split',t=t,uid=job.user_id,
                key=list(job.key),fraction=fraction,replaced_mb=moved,
                before_gpu_tokens=job.gpu_remaining,before_transfer_mb=job.link_remaining,
                after_gpu_tokens=private.gpu_remaining,after_transfer_mb=private.link_remaining,
                reference_mb=reference['forecast_sent_mb'],chosen_mb=selected['forecast_sent_mb'],
                reference_finished=reference['finished'],chosen_finished=selected['finished'],
                known_unstarted_plans=len(plans),memory_required_mb=job.memory_required_mb))
        for job in fresh:
            chosen = forecast.engine.jobs[job.key]
            job.gpu_remaining,job.link_remaining = chosen.gpu_remaining,chosen.link_remaining
