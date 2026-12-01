"""Fixed-8192-MB burst load sweep. Preparation only unless --execute is given.

Compare unchanged Pallas-aligned, early and queue-memory policies. Published
summaries omit p99; unmodified per-run engine records retain it for provenance.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import burst_policy_comparison as comparison

base = comparison.base
ROOT = comparison.ROOT
COHORTS = (4, 8, 12, 16, 20, 24)
POLICIES = comparison.POLICIES
MEMORY_MB = comparison.MEMORY_MB
config = comparison.config
validate = comparison.validate
run_task = comparison.run_task


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--users', choices=tuple(map(str, COHORTS))+('all',), default='all',
                   help='burst users only; two prior recoveries are additional')
    p.add_argument('--execute', action='store_true')
    p.add_argument('--workers', type=int, choices=(1, 2), default=1)
    p.add_argument('--episodes', type=int, default=3)
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--base-seed', type=int, default=2001)
    p.add_argument('--dt', type=float, choices=(.125, .0625, .03125), default=.0625)
    return p


def tasks(episodes=3, seeds=3, base_seed=2001, dt=.0625):
    # Reuse validation and the exact previous scenario parameters.
    template = comparison.tasks(episodes, seeds, base_seed, dt)
    return [dict(t, stage='load-sweep', cohort=n) for n in COHORTS
            for t in template if t['cohort'] == 8]


def make_manifest(all_tasks):
    manifest = comparison.make_manifest(all_tasks)
    manifest.update(schema='burst-load-sweep-v1', cohort_counts=list(COHORTS),
        scenario='same target within 1s; 4/8/12/16/20/24 cohort + 2 prior recoveries; 60s reset episodes',
        pairing='identical trace across policies within cohort/seed; different cohort sizes are not nested samples',
        p99='excluded from published summaries; retained only in unmodified raw engine records',
        interpretation='nominal 4K KV capacity is eight; actual pressure also depends on KV growth and prior recoveries')
    path = Path(__file__).resolve()
    manifest['sources'][str(path.relative_to(ROOT))] = base.sha(path)
    return manifest


def source_check(manifest):
    for name, expected in manifest['sources'].items():
        if base.sha(ROOT/name) != expected:
            raise ValueError('source changed during experiment: '+name)


def summary_table(rows):
    return [{k: v for k, v in row.items() if 'p99' not in k}
            for row in comparison.summary_table(rows)]


def publish_reports(directory, rows, all_tasks, identity):
    for selected in [(n,) for n in COHORTS] + [COHORTS]:
        planned = [t for t in all_tasks if t['cohort'] in selected]
        subset = [r for r in rows if r['task']['cohort'] in selected]
        if len(subset) != len(planned):
            continue
        validate(subset, planned, identity)
        label = 'users_all' if selected == COHORTS else f'users_{selected[0]}'
        table = summary_table(subset)
        report = dict(complete=True, runs=len(subset), cohort_counts=list(selected), rows=table,
            caution='p99 omitted; means use completed events, so also inspect cancellations, pending and censored waits; '
                    'episode maximum means are not worst-case guarantees; dt convergence remains unverified')
        base.publish_if_identical(directory/'reports'/(label+'.json'), report)
        path = directory/'reports'/(label+'.csv')
        content = comparison.csv_text(table)
        if path.exists():
            if path.read_text() != content:
                raise ValueError('existing CSV differs: '+str(path))
        else:
            base.publish(path, content)
        print('Report: '+str(path), flush=True)


def worker(t, directory, identity):
    print('start '+base.name(t), flush=True)
    row = run_task(t)
    row['manifest_sha256'] = identity
    validate([row], [t], identity)
    path = directory/'runs'/(base.name(t)+'.json')
    base.publish(path, json.dumps(row, sort_keys=True, allow_nan=False)+'\n')
    c, a = row['groups']['cohort'], row['groups']['all']
    print(f"saved {base.name(t)} cohort_mean={c['mean_s']} all_mean={a['mean_s']} "
          f"completed={c['completed']}/{c['arrivals']}", flush=True)
    return path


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
    directory = ROOT/'sim/results/burst_load_sweep_v1'/identity
    print(f'{len(planned)} selected runs; memory={MEMORY_MB:g} model MB; cohort={args.users}; '
          f'prior recoveries=2; dt={args.dt}; seeds={args.seeds}; episodes={args.episodes}; summary excludes p99')
    for t in planned:
        print('  '+base.name(t)+' -> '+comparison.LABELS[t['policy']])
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
