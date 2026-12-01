"""Held-out four-policy evaluation. Dry run by default; immutable auto-resume.

No policy changes: Pallas-aligned / +1s early / queue-memory / bounded replan.
Keep the development pilots and old load sweeps separate from this evaluation.
"""
import argparse
import json
from pathlib import Path

import bounded_replan_pilot as pilot

base, sweep, ROOT = pilot.base, pilot.sweep, pilot.ROOT
COHORTS = (4, 8, 12, 16, 24, 36)
POLICIES = ('p1', 'early', 'queue-memory', 'replan')
LABELS = {'p1': 'Pallas-aligned approximation', 'early': 'Pallas + 1s early',
          'queue-memory': 'Full: queue-memory-v1', 'replan': 'Full + bounded replan'}
DEFAULT_SEEDS = 30
DEFAULT_BASE_SEED = 5001
config = sweep.config
run_task = pilot.run_task
source_check = sweep.source_check


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--users', choices=tuple(map(str, COHORTS))+('all',), default='all',
                   help='burst cohort only; 2 prior-recovery users are additional')
    p.add_argument('--seeds', type=int, default=DEFAULT_SEEDS)
    p.add_argument('--base-seed', type=int, default=DEFAULT_BASE_SEED)
    p.add_argument('--episodes', type=int, default=3)
    p.add_argument('--dt', type=float, choices=(.125, .0625, .03125), default=.0625)
    p.add_argument('--execute', action='store_true', help='run simulations; otherwise only print setup')
    return p


def tasks(episodes=3, seeds=DEFAULT_SEEDS, base_seed=DEFAULT_BASE_SEED, dt=.0625):
    template = sweep.comparison.tasks(episodes, seeds, base_seed, dt)
    return [dict(t, stage='policy-validation', cohort=n, policy=policy)
            for n in COHORTS for t in template if t['cohort'] == 8 and t['policy'] == 'p1'
            for policy in POLICIES]


def make_manifest(planned):
    m = sweep.make_manifest(planned)
    # These are the transitive script dependencies of run_task and validation.
    for name in ('burst_policy_validation.py', 'bounded_replan_pilot.py',
                 'bounded_replan_policy.py', 'personal_guard_pilot.py', 'personal_guard_policy.py'):
        path = ROOT/'scripts'/name
        m['sources'][str(path.relative_to(ROOT))] = base.sha(path)
    m.update(schema='burst-policy-validation-v1', cohort_counts=list(COHORTS), labels=LABELS,
        scenario='same target within 1s; 4/8/12/16/24/36 cohort + 2 prior recoveries; 60s reset episodes',
        seed_protocol='default 5001..5030 held out from 2001..2003, 3001..3020 and 4001..4003; '
                      'episodes aggregate within seed, not independent replicates; freeze all policies before evaluation',
        replan=dict(allowance_s=pilot.ALLOWANCE, max_moves=pilot.MAX_MOVES, max_trials=pilot.MAX_TRIALS,
                    implementation='unchanged bounded_replan_policy.BoundedReplan; no personal-guard stacking'),
        cache='disabled for both Full and replan; no wrapper or policy change',
        comparison='paired within cohort/seed; evaluate means AND episode maxima and background harm; '
                   'seed-level CSV supports paired confidence intervals; no automatic superiority decision',
        limitations='perfect constant-velocity prediction; continuous generation; no resident decode GPU contention; '
                    'dt convergence not established; planner computation excluded from simulated wait; '
                    'replanning bounds known work locally, not unknown future arrivals')
    return m


def validate(rows, planned, identity):
    if any(r['task']['policy'] not in POLICIES for r in rows):
        raise ValueError('unexpected policy')
    # Name does not encode episodes/seconds: explicitly require exact task equality.
    expected = {base.name(t): t for t in planned}
    for r in rows:
        if expected.get(base.name(r['task'])) != r['task']:
            raise ValueError('task mismatch')
    pilot.validate(rows, planned, identity)


def summary_table(rows):
    table = sweep.summary_table(rows)
    for out in table:
        rs = [r for r in rows if (r['task']['cohort'], r['task']['policy']) ==
              (out['cohort_users'], out['policy'])]
        records = [d for r in rs for d in r['replan_records']]
        out.update(replan_batches_total=len(records),
            replan_accepted_total=sum(d['status'] == 'accepted' for d in records),
            replan_failed_total=sum(d['status'] == 'no-acceptable-candidate' for d in records),
            replan_extra_forecast_calls_total=sum(d['extra_forecast_calls'] for d in records),
            replan_seconds_seed_mean=sum(d['seconds'] for d in records)/len(rs),
            forecast_calls_seed_mean=sum(r.get('forecast_calls', 0) for r in rs)/len(rs),
            elapsed_s_seed_mean=sum(r.get('elapsed_s', 0) for r in rs)/len(rs))
    return table


def publish_report(directory, label, cohorts, runs, table, seed_rows):
    report = dict(complete=True, runs=runs, cohort_counts=list(cohorts), rows=table,
        caution='p99 omitted; inspect completed/cancelled/pending and censored waits with latency; '
                'episode maxima are not worst-case guarantees; seeds, not episodes, are replicate units')
    base.publish_if_identical(directory/'reports'/(label+'.json'), report)
    for suffix, data in (('', table), ('_seeds', seed_rows)):
        path = directory/'reports'/(label+suffix+'.csv')
        content = sweep.comparison.csv_text(data)
        if path.exists():
            if path.read_text() != content:
                raise ValueError('existing CSV differs: '+str(path))
        else:
            base.publish(path, content)
        print('Report: '+str(path), flush=True)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        all_tasks = tasks(args.episodes, args.seeds, args.base_seed, args.dt)
    except ValueError as error:
        p.error(str(error))
    planned = [t for t in all_tasks if args.users == 'all' or t['cohort'] == int(args.users)]
    for t in all_tasks:
        config(t)
    manifest = make_manifest(all_tasks)
    identity = base.digest(manifest)
    directory = ROOT/'sim/results/burst_policy_validation_v1'/identity
    print(f'{len(planned)} selected runs; {len(all_tasks)} total; memory=8192 model MB; '
          f'cohort={args.users}; prior recoveries=2; seeds={args.seeds} '
          f'({args.base_seed}..{args.base_seed+args.seeds-1}); episodes={args.episodes}; dt={args.dt}', flush=True)
    for key, label in LABELS.items():
        print(f'  {key}: {label}')
    print('Results: '+str(directory), flush=True)
    if not args.execute:
        print('DRY RUN: no trace, simulation, or result files created. Add --execute to run.')
        return
    source_check(manifest)
    base.publish_if_identical(directory/'manifest.json', manifest)
    for name in manifest['sources']:
        path = directory/'source_snapshots'/name
        content = (ROOT/name).read_text()
        if path.exists():
            if path.read_text() != content:
                raise ValueError('source snapshot differs: '+name)
        else:
            base.publish(path, content)
    source_check(manifest)
    completed, table_all, seeds_all = [], [], []
    selected_done = 0
    # At most one cohort's diagnostic records are kept in memory.
    for n in COHORTS:
        group = [t for t in all_tasks if t['cohort'] == n]
        selected = args.users == 'all' or n == int(args.users)
        rows = []
        for t in group:
            path = directory/'runs'/(base.name(t)+'.json')
            if not path.exists() and not selected:
                continue
            source_check(manifest)
            if path.exists():
                row = json.loads(path.read_text())
                validate([row], [t], identity)
                if selected:
                    print('reuse '+base.name(t), flush=True)
            else:
                print(f'[{selected_done+1}/{len(planned)}] start '+base.name(t), flush=True)
                row = run_task(t)
                row['manifest_sha256'] = identity
                validate([row], [t], identity)
                source_check(manifest)
                base.publish(path, json.dumps(row, sort_keys=True, allow_nan=False)+'\n')
                g = row['groups']['cohort']
                print(f"saved mean={g['mean_s']}; episode_max={g['episode_max_mean_s']}; "
                      f"completed={g['completed']}/{g['arrivals']}", flush=True)
            rows.append(row)
            if selected:
                selected_done += 1
        if len(rows) != len(group):
            continue
        validate(rows, group, identity)  # includes shared trace checks across policies
        table = summary_table(rows)
        seed_rows = [dict(seed=r['task']['seed'], **summary_table([r])[0]) for r in rows]
        publish_report(directory, f'users_{n}', (n,), len(rows), table, seed_rows)
        completed.append(n)
        table_all.extend(table)
        seeds_all.extend(seed_rows)
    source_check(manifest)
    if tuple(completed) == COHORTS:
        publish_report(directory, 'users_all', COHORTS, len(all_tasks), table_all, seeds_all)
    print(f'Complete: {selected_done} selected runs validated. Existing results preserved.', flush=True)


if __name__ == '__main__':
    main()
