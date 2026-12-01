"""Nine-cohort 8192-MB sweep, default 20 new seeds; dry-run unless --execute.

The v1 driver and its results remain unchanged. Policies and metrics are reused;
only cohort coverage and default seeds change. Summary tables omit p99.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import burst_load_sweep as previous

base = previous.base
ROOT = previous.ROOT
COHORTS = tuple(range(4, 37, 4))
DEFAULT_SEEDS = 20
DEFAULT_BASE_SEED = 3001
config = previous.config
validate = previous.validate
summary_table = previous.summary_table
worker = previous.worker


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--users', choices=tuple(map(str, COHORTS))+('all',), default='all',
                   help='burst cohort only; two prior-recovery users are additional')
    p.add_argument('--execute', action='store_true', help='actually run simulations')
    p.add_argument('--workers', type=int, choices=(1, 2), default=1)
    p.add_argument('--episodes', type=int, default=3)
    p.add_argument('--seeds', type=int, default=DEFAULT_SEEDS)
    p.add_argument('--base-seed', type=int, default=DEFAULT_BASE_SEED)
    p.add_argument('--dt', type=float, choices=(.125, .0625, .03125), default=.0625)
    return p


def tasks(episodes=3, seeds=DEFAULT_SEEDS, base_seed=DEFAULT_BASE_SEED, dt=.0625):
    template = previous.comparison.tasks(episodes, seeds, base_seed, dt)
    return [dict(t, stage='load-sweep-v2', cohort=n) for n in COHORTS
            for t in template if t['cohort'] == 8]


def make_manifest(all_tasks):
    m = previous.make_manifest(all_tasks)
    m.update(schema='burst-load-sweep-v2', cohort_counts=list(COHORTS),
        scenario='same target within 1s; 4/8/12/16/20/24/28/32/36 cohort + 2 prior recoveries; 60s reset episodes',
        seed_protocol='default 3001..3020, separate from pilot 2001..2003; freeze policies during evaluation; '
                      'three episodes are aggregated within each seed, not independent seed replicates')
    path = Path(__file__).resolve()
    m['sources'][str(path.relative_to(ROOT))] = base.sha(path)
    return m


def source_check(manifest):
    for name, expected in manifest['sources'].items():
        if base.sha(ROOT/name) != expected:
            raise ValueError('source changed during experiment: '+name)


def publish_reports(directory, rows, all_tasks, identity):
    for selected in [(n,) for n in COHORTS] + [COHORTS]:
        planned = [t for t in all_tasks if t['cohort'] in selected]
        subset = [r for r in rows if r['task']['cohort'] in selected]
        if len(subset) != len(planned):
            continue
        validate(subset, planned, identity)
        label = 'users_all' if selected == COHORTS else f'users_{selected[0]}'
        report = dict(complete=True, runs=len(subset), cohort_counts=list(selected),
            rows=summary_table(subset),
            caution='p99 omitted; completed-event means require completion/cancellation/censoring checks; '
                    'episode maxima are not worst-case guarantees; dt convergence remains unverified')
        base.publish_if_identical(directory/'reports'/(label+'.json'), report)
        # Seed-level data support later paired uncertainty estimates, without
        # pretending that episodes or users are independent seed replicates.
        seed_rows = []
        for r in sorted(subset, key=lambda r: (r['task']['cohort'], r['task']['seed'], r['task']['policy'])):
            seed_rows.append(dict(seed=r['task']['seed'], **summary_table([r])[0]))
        for suffix, table in (('', report['rows']), ('_seeds', seed_rows)):
            path = directory/'reports'/(label+suffix+'.csv')
            content = previous.comparison.csv_text(table)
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
    for t in planned:
        config(t)
    manifest = make_manifest(all_tasks)
    identity = base.digest(manifest)
    directory = ROOT/'sim/results/burst_load_sweep_v2'/identity
    print(f'{len(planned)} selected runs; memory=8192 model MB; cohort={args.users}; '
          f'prior recoveries=2; dt={args.dt}; seeds={args.seeds} '
          f'({args.base_seed}..{args.base_seed+args.seeds-1}); episodes={args.episodes}; summary excludes p99')
    for n in COHORTS:
        count = sum(t['cohort'] == n for t in planned)
        if count:
            print(f'  cohort={n}, total users={n+2}: {count} runs; p1 / early / queue-memory')
    print('Results: '+str(directory), flush=True)
    if not args.execute:
        print('DRY RUN: no trace, simulation, or result files created. Add --execute to run.')
        return
    base.publish_if_identical(directory/'manifest.json', manifest)
    rows, pending = [], []
    for t in all_tasks:
        path = directory/'runs'/(base.name(t)+'.json')
        if path.exists():
            row = json.loads(path.read_text())
            validate([row], [t], identity)
            rows.append(row)
            if t in planned:
                print('reuse '+base.name(t), flush=True)
        elif t in planned:
            pending.append(t)
    source_check(manifest)
    if args.workers == 1:
        for i, t in enumerate(pending, 1):
            print(f'New run {i}/{len(pending)}', flush=True)
            rows.append(json.loads(worker(t, directory, identity).read_text()))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(worker, t, directory, identity) for t in pending]
            for future in as_completed(futures):
                rows.append(json.loads(future.result().read_text()))
    source_check(manifest)
    validate([r for r in rows if r['task'] in planned], planned, identity)
    publish_reports(directory, rows, all_tasks, identity)
    print(f'Complete: {len(planned)} selected runs validated. Existing results preserved.', flush=True)


if __name__ == '__main__':
    main()
