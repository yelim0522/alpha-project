"""Step 1: read-only joint-plan forecasts, with exact behavioral reproduction.

New development seeds 4001..4003, 8/16/36-user bursts, one 60s episode.
Each case runs the frozen Full once and an instrumented Full once. Extra
forecasts never feed back into scheduling. No source or result is overwritten.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import burst_policy_comparison as comparison
from queue_coordinated import QueueCoordinated
from queue_forecast import PreparationPlan

base = comparison.base
ROOT = base.ROOT


class JointPlanAudit(QueueCoordinated):
    """Observe all new plans, including plans that never trigger a preparation."""
    def reset(self):
        super().reset()
        self.initial_plans = []
        self.joint_snapshots = []
        self.planner_timings = []
        self.snapshot_seconds = 0.
        self.snapshot_calls = 0

    def observe_execution(self, *args, **kwargs):
        start = time.perf_counter()
        super().observe_execution(*args, **kwargs)
        self.snapshot_seconds += time.perf_counter()-start
        self.snapshot_calls += 1

    def _plan_target(self, srv, cands, active, kept, t, dt, params):
        start = time.perf_counter()
        calls_before = self.forecast_calls
        new, triggers = super()._plan_target(srv, cands, active, kept, t, dt, params)
        policy_seconds = time.perf_counter()-start
        for pl in new.values():
            self.initial_plans.append(dict(pl, session=self._users_now[pl['uid']].session))

        # Same ordering, starts, current tokens and snapshot as the frozen
        # planner; the only addition is replay AFTER the whole batch is chosen.
        plans = []
        for pl in list(kept)+list(new.values()):
            u = self._users_now.get(pl['uid'])
            if u is not None:
                plans.append(PreparationPlan(u.id, u.session, u.epoch+1, srv.id,
                                             u.tokens, max(t, pl['start']), pl['t_ho']))
        start = time.perf_counter()
        joint = self.forecast.run(plans)
        audit_seconds = time.perf_counter()-start
        known = {p.uid for p in plans} | {j.user_id for j in self.forecast.engine.jobs.values()}
        self.joint_snapshots.append(dict(t=t, target=srv.id, new_users=list(new),
            plans=[asdict(p) for p in plans], horizon_end=joint['end'],
            entries=[dict(uid=uid, session=self._users_now[uid].session,
                finish=joint['finished'].get(uid), admission=joint['admitted'].get(uid),
                pending=uid in joint['pending']) for uid in sorted(known)]))
        self.planner_timings.append(dict(t=t, target=srv.id, new_count=len(new),
            known_count=len(known), policy_seconds=policy_seconds,
            policy_forecast_calls=self.forecast_calls-calls_before,
            audit_seconds=audit_seconds))
        # Do not update plans, _chosen, forecast_calls, trigger order or costs.
        return new, triggers


def tasks():
    return [dict(stage='joint-audit', cohort=n, spread=1., background=2, slots=8,
                 seed=s, policy='queue-memory', dt=.0625, episodes=1, seconds=60)
            for n in (8, 16, 36) for s in (4001, 4002, 4003)]


def assert_reproduction(reference, observed):
    keys = set(reference)-{'elapsed_s'}
    if keys != set(observed)-{'elapsed_s'}:
        raise AssertionError('reference/observed schema differs')
    for key in keys:
        if reference[key] != observed[key]:
            raise AssertionError('instrumentation changed '+key)


def cases_from(row, audit):
    cases = []
    triggered = {(r['uid'], r['session']) for r in row['forecast_records']}
    seen = set()
    for pl in audit['initial_plans']:
        key = pl['uid'], pl['session']
        if key in seen:
            raise AssertionError('multiple initial plans per user/session: audit assumes stable predictions')
        seen.add(key)
        # Synthetic episodes reset every 60s; do not accidentally match a later
        # session's completion when one episode contains a pending/cancelled job.
        lo = int(pl['created_t']//60)*60
        events = [e for e in row['events'] if e['uid'] == pl['uid'] and
                  e['kind'] == 'recovery' and lo <= e['t'] < lo+60]
        submits = [e for e in events if e['event'] == 'submit']
        dones = [e for e in events if e['event'] == 'complete']
        if len(submits) != 1 or len(dones) > 1:
            raise AssertionError('unexpected event identity in synthetic episode')
        arrival = submits[0]['t']
        snapshots = []
        for snapshot in audit['joint_snapshots']:
            if snapshot['target'] != pl['target'] or not pl['created_t'] <= snapshot['t'] < arrival:
                continue  # Compare forecasts made BEFORE the actual handover.
            entry = next((e for e in snapshot['entries'] if (e['uid'], e['session']) == key), None)
            if entry is not None:
                snapshots.append((snapshot, entry))
        same = next(((s, e) for s, e in snapshots if s['t'] == pl['created_t']), None)
        latest = snapshots[-1] if snapshots else None
        actual = dones[0]['t'] if dones else None
        c = dict(uid=pl['uid'], session=pl['session'], created_t=pl['created_t'],
            arrival=arrival, start=pl['start'], triggered=key in triggered,
            actual_finish=actual, actual_wait=dones[0]['wait_s'] if dones else None,
            cancelled=any(e['event'] == 'cancel' for e in events),
            initial_finish=pl['predicted_finish'],
            same_batch_finish=same[1]['finish'] if same else None,
            latest_joint_finish=latest[1]['finish'] if latest else None,
            latest_joint_t=latest[0]['t'] if latest else None,
            joint_updates=len(snapshots))
        for label in ('initial', 'same_batch', 'latest_joint'):
            prediction = c[label+'_finish']
            c[label+'_error_s'] = actual-prediction if actual is not None and prediction is not None else None
        cases.append(c)
    return cases


def summarize(record):
    cases, audit, result = record['cases'], record['audit'], record['observed']
    # Use the SAME completed/predicted cases for the three MAEs. Missing
    # forecasts or actual completions are explicitly counted, never set to 0.
    matched = [c for c in cases if all(c[k+'_error_s'] is not None
                                     for k in ('initial', 'same_batch', 'latest_joint'))]
    out = dict(cohort_users=result['task']['cohort'], seed=result['task']['seed'],
        plans=len(cases), matched=len(matched), excluded=len(cases)-len(matched),
        untriggered=sum(not c['triggered'] for c in cases),
        cohort_mean_s=result['groups']['cohort']['mean_s'],
        cohort_episode_max_mean_s=result['groups']['cohort']['episode_max_mean_s'])
    for label in ('initial', 'same_batch', 'latest_joint'):
        errors = [c[label+'_error_s'] for c in matched]
        out[label+'_mae_s'] = statistics.mean(map(abs, errors)) if errors else None
        out[label+'_signed_error_s'] = statistics.mean(errors) if errors else None
    for label in ('same_batch', 'latest_joint'):
        out[label+'_better_cases'] = sum(abs(c[label+'_error_s']) < abs(c['initial_error_s'])-1e-9 for c in matched)
        out[label+'_worse_cases'] = sum(abs(c[label+'_error_s']) > abs(c['initial_error_s'])+1e-9 for c in matched)
    ts = audit['planner_timings']
    out.update(policy_forecast_calls=result['forecast_calls'],
        policy_plan_seconds=sum(t['policy_seconds'] for t in ts),
        max_policy_batch_seconds=max((t['policy_seconds'] for t in ts), default=0),
        extra_audit_calls=len(ts), extra_audit_seconds=sum(t['audit_seconds'] for t in ts),
        snapshot_calls=audit['snapshot_calls'], snapshot_seconds=audit['snapshot_seconds'])
    return out


def run_task(t):
    reference = comparison.run_task(t)
    policy = JointPlanAudit()
    with patch.object(base, 'make_policy', return_value=policy):
        observed = comparison.run_task(t)
    assert_reproduction(reference, observed)
    audit = {k: getattr(policy, k) for k in ('initial_plans', 'joint_snapshots',
             'planner_timings', 'snapshot_calls', 'snapshot_seconds')}
    record = dict(task=t, reference=reference, observed=observed, audit=audit)
    record['cases'] = cases_from(observed, audit)
    if len(record['cases']) != t['cohort']*t['episodes']:
        raise AssertionError('unrecorded initial plan')
    record['summary'] = summarize(record)
    return record


def manifest(planned):
    m = comparison.make_manifest(planned)
    path = Path(__file__).resolve()
    m['sources'][str(path.relative_to(ROOT))] = base.sha(path)
    m.update(schema='joint-plan-audit-v1',
        protocol='observation only; all planned users, including untriggered; same-batch and latest pre-handover forecasts',
        development_seeds=[4001, 4002, 4003], independent_performance_claim=False,
        scenario='8/16/36 burst +2 prior recoveries, 8192 model MB, one 60s episode, dt .0625',
        execution='two simulations per case: frozen reference and instrumented exact reproduction')
    return m


def validate(record, t, identity):
    if record['task'] != t or record['manifest_sha256'] != identity:
        raise ValueError('diagnostic identity mismatch')
    for label in ('reference', 'observed'):
        comparison.validate([dict(record[label], manifest_sha256=identity)], [t], identity)
    assert_reproduction(record['reference'], record['observed'])
    if record['cases'] != cases_from(record['observed'], record['audit']):
        raise ValueError('case metrics mismatch')
    if record['summary'] != summarize(record):
        raise ValueError('diagnostic summary mismatch')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args(argv)
    planned = tasks()
    m = manifest(planned)
    identity = base.digest(m)
    directory = ROOT/'sim/results/joint_plan_audit_v1'/identity
    print(f'{len(planned)} diagnostic cases = {len(planned)*2} simulations; {directory}', flush=True)
    if not args.execute:
        print('DRY RUN: no trace, simulation, or results created.')
        return
    base.publish_if_identical(directory/'manifest.json', m)
    rows = []
    for i, t in enumerate(planned, 1):
        comparison.source_check(m)
        path = directory/'runs'/(base.name(t)+'.json')
        if path.exists():
            row = json.loads(path.read_text())
            print('reuse '+base.name(t), flush=True)
        else:
            print(f'[{i}/{len(planned)}] reference + audit '+base.name(t), flush=True)
            row = run_task(t)
            row['manifest_sha256'] = identity
            validate(row, t, identity)
            comparison.source_check(m)
            base.publish(path, json.dumps(row, sort_keys=True, allow_nan=False)+'\n')
        validate(row, t, identity)
        rows.append(row)
        s = row['summary']
        print(f"  unchanged; MAE initial={s['initial_mae_s']:.4f}, same-batch={s['same_batch_mae_s']:.4f}, "
              f"latest={s['latest_joint_mae_s']:.4f}; matched={s['matched']}/{s['plans']}", flush=True)
    comparison.source_check(m)
    # Re-derive insertion order: JSON records use sorted keys, whereas the CSV
    # schema must be identical on first execution and on a resumed execution.
    report = dict(complete=True, cases=len(rows), simulations=2*len(rows), rows=[summarize(r) for r in rows])
    base.publish_if_identical(directory/'report.json', report)
    path = directory/'summary.csv'
    content = comparison.csv_text(report['rows'])
    if path.exists():
        if path.read_text() != content:
            raise ValueError('existing CSV differs')
    else:
        base.publish(path, content)
    print('Complete; all frozen behaviors reproduced. Report: '+str(path), flush=True)


if __name__ == '__main__':
    main()
