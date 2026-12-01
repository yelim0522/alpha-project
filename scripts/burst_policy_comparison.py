"""Prepare/run Pallas-aligned vs early vs current full, 8/16-user bursts.

8192 model MB is fixed independently of cohort size. Two prior recoveries are
additional users. Dry-run default; completed identical runs resume automatically.
Legacy burst drivers, policies and results are unchanged.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import io
import json
from pathlib import Path
import statistics
import sys

import burst_experiment as base
from metrics import percentile

ROOT = base.ROOT
MEMORY_MB = 8192.0
POLICIES = ('p1', 'early', 'queue-memory')
LABELS = {'p1': 'Pallas-aligned approximation', 'early': 'Pallas + 1s early start',
          'queue-memory': 'Full: queue-memory-v1 (current improved candidate)'}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--users', choices=('8', '16', 'all'), default='all',
                   help='burst cohort only; 2 prior-recovery users are additional')
    p.add_argument('--execute', action='store_true', help='actually run simulations')
    p.add_argument('--workers', type=int, choices=(1, 2), default=1)
    p.add_argument('--episodes', type=int, default=3, help='60-second sessions per seed')
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--base-seed', type=int, default=2001)
    p.add_argument('--dt', type=float, choices=(.125, .0625, .03125), default=.0625)
    return p


def tasks(episodes=3, seeds=3, base_seed=2001, dt=.0625):
    if episodes < 1 or seeds < 1 or base_seed < 0 or dt not in (.125, .0625, .03125):
        raise ValueError('positive episodes/seeds, nonnegative base-seed and supported dt required')
    return [dict(stage='comparison', cohort=n, spread=1., background=2, slots=8,
                 seed=s, policy=p, dt=dt, episodes=episodes, seconds=60*episodes)
            for n in (8, 16) for s in range(base_seed, base_seed+seeds) for p in POLICIES]


def config(t):
    c = base.config(t)
    if c.vram_mb != MEMORY_MB or c.users != t['cohort']+2:
        raise ValueError('comparison requires fixed 8192 model MB and 2 prior recoveries')
    return c


def group_metrics(events, cohort, episodes):
    out = {}
    for label, selected in (('cohort', lambda uid: uid < cohort),
                            ('background', lambda uid: uid >= cohort),
                            ('all', lambda uid: True)):
        es = [e for e in events if selected(e['uid']) and e['kind'] == 'recovery']
        done = [e for e in es if e['event'] == 'complete']
        values = [e['wait_s'] for e in done]
        arrivals = sum(e['event'] == 'submit' for e in es)
        cancelled = sum(e['event'] == 'cancel' for e in es)
        pending = arrivals-len(done)-cancelled
        if pending < 0:
            raise ValueError('invalid event accounting')
        maxima = [max((e['wait_s'] for e in done if i*60 <= e['t'] < (i+1)*60), default=None)
                  for i in range(episodes)]
        observed_maxima = [x for x in maxima if x is not None]
        out[label] = dict(arrivals=arrivals, completed=len(done), cancelled=cancelled, pending=pending,
            completion_fraction=len(done)/arrivals if arrivals else None,
            mean_s=statistics.mean(values) if values else None,
            p99_s=percentile(values, 99) if values else None,
            max_s=max(values, default=None),
            episode_max_mean_s=statistics.mean(observed_maxima) if observed_maxima else None,
            episodes_with_completion=len(observed_maxima))
    return out


def run_task(t):
    config(t)  # Check fixed budget before any trace or simulation is built.
    row = base.run_task(t)
    row['groups'] = group_metrics(row['events'], t['cohort'], t['episodes'])
    return row


def validate(rows, planned, identity):
    base.validate(rows, planned, identity)
    for r in rows:
        t = r['task']
        if r['config'] != vars(config(t)):
            raise ValueError('configuration mismatch')
        expected = group_metrics(r['events'], t['cohort'], t['episodes'])
        if r['groups'] != expected:
            raise ValueError('stored group metrics differ from events')
        if expected['cohort']['arrivals'] != t['cohort']*t['episodes'] or expected['background']['arrivals'] != 2*t['episodes']:
            raise ValueError('unexpected cohort/background arrivals')


def make_manifest(all_tasks):
    paths = sorted((ROOT/'sim').glob('*.py')) + [Path(__file__).resolve(),
        ROOT/'scripts/burst_experiment.py', ROOT/'scripts/unified_experiment.py',
        ROOT/'scripts/resume_coordination_diagnosis.py', ROOT/'scripts/coordination_diagnosis.py']
    return dict(schema='burst-policy-comparison-v1', tasks=all_tasks, python=sys.version,
        sources={str(p.relative_to(ROOT)):base.sha(p) for p in paths}, labels=LABELS,
        memory_mb=MEMORY_MB, memory_scope='destination migration workspace, not total physical VRAM',
        scenario='same target within 1s; 8/16 cohort + fixed 2 prior recoveries; 60s reset episodes',
        pairing='same trace across policies within cohort/seed; 8/16 not nested identical user samples',
        primary='cohort mean and episode-maximum mean; also background/all means, completion and waits',
        p99='exploratory with few events; rounded order-statistic from metrics.percentile; report mean of seed p99s separately',
        limitations='perfect constant-velocity prediction; continuous generation; no resident decode GPU contention; '
                    'default dt=.0625 is NOT verified converged; fixed weights, no personal-delay guard',
        resume='selection/workers excluded from identity; immutable completed records reused automatically')


def source_check(manifest):
    for name, expected in manifest['sources'].items():
        if base.sha(ROOT/name) != expected:
            raise ValueError('source changed during experiment: '+name)


def summary_table(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r['task']['cohort'], r['task']['policy']), []).append(r)
    output = []
    for (n, policy), rs in sorted(groups.items()):
        row = dict(cohort_users=n, background_users=2, total_users=n+2,
                   memory_mb=MEMORY_MB, policy=policy, seeds=len(rs))
        for label in ('cohort', 'background', 'all'):
            for k in ('mean_s', 'p99_s', 'episode_max_mean_s'):
                xs = [r['groups'][label][k] for r in rs]
                row[label+'_'+k.replace('_s', '_seed_mean_s')] = statistics.mean(xs) if all(x is not None for x in xs) else None
            for k in ('arrivals', 'completed', 'cancelled', 'pending'):
                row[label+'_'+k+'_total'] = sum(r['groups'][label][k] for r in rs)
        for k in ('observed_wait_s', 'censored_wait_s', 'transfer_mb', 'memory_defer_attempts',
                  'memory_peak_reserved_target_mb', 'memory_peak_actual_target_mb', 'memory_violations'):
            row[k+'_seed_mean'] = statistics.mean(r['summary'][k] for r in rs)
        output.append(row)
    return output


def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def publish_reports(directory, rows, all_tasks, identity):
    # Coverage-specific immutable reports prevent a partial report from being
    # mistaken for a completed comparison, or being overwritten on resume.
    for selected in ((8,), (16,), (8,16)):
        planned = [t for t in all_tasks if t['cohort'] in selected]
        subset = [r for r in rows if r['task']['cohort'] in selected]
        if len(subset) != len(planned):
            continue
        validate(subset, planned, identity)
        label = 'users_'+'_'.join(map(str,selected))
        table = summary_table(subset)
        report = dict(complete=True, runs=len(subset), cohort_counts=list(selected), rows=table,
                      caution='p99 = mean of per-seed completed-event p99; exploratory, not pooled p99 or convergence claim')
        base.publish_if_identical(directory/'reports'/(label+'.json'), report)
        path = directory/'reports'/(label+'.csv')
        content = csv_text(table)
        if path.exists():
            if path.read_text()!=content:
                raise ValueError('existing CSV differs')
        else:
            base.publish(path, content)
        print('Report: '+str(path), flush=True)


def worker(t, directory, identity):
    print('start '+base.name(t), flush=True)
    r = run_task(t)
    r['manifest_sha256'] = identity
    validate([r], [t], identity)
    path = directory/'runs'/(base.name(t)+'.json')
    base.publish(path, json.dumps(r,sort_keys=True,allow_nan=False)+'\n')
    c,a = r['groups']['cohort'],r['groups']['all']
    print(f"saved {base.name(t)} cohort_mean={c['mean_s']} all_mean={a['mean_s']} "
          f"completed={c['completed']}/{c['arrivals']}", flush=True)
    return path


def main(argv=None):
    p = parser();args = p.parse_args(argv)
    try:
        all_tasks = tasks(args.episodes,args.seeds,args.base_seed,args.dt)
    except ValueError as error:
        p.error(str(error))
    planned = [t for t in all_tasks if args.users=='all' or t['cohort']==int(args.users)]
    for t in planned: config(t)
    manifest = make_manifest(all_tasks);identity = base.digest(manifest)
    directory = ROOT/'sim/results/burst_policy_comparison_v1'/identity
    print(f"{len(planned)} selected runs; memory={MEMORY_MB:g} model MB; "
          f"cohort={args.users}; prior recoveries=2; dt={args.dt}; seeds={args.seeds}; episodes={args.episodes}")
    for t in planned: print('  '+base.name(t)+' -> '+LABELS[t['policy']])
    print('Results: '+str(directory), flush=True)
    if not args.execute:
        print('DRY RUN: no trace, simulation, or result files created. Add --execute to run.')
        return
    base.publish_if_identical(directory/'manifest.json', manifest)
    rows, pending = [], []
    for t in all_tasks:
        path = directory/'runs'/(base.name(t)+'.json')
        if path.exists():
            r = json.loads(path.read_text());validate([r],[t],identity);rows.append(r)
            if t in planned: print('reuse '+base.name(t), flush=True)
        elif t in planned:
            pending.append(t)
    source_check(manifest)
    if args.workers == 1:
        for i,t in enumerate(pending,1):
            print(f'New run {i}/{len(pending)}', flush=True)
            rows.append(json.loads(worker(t,directory,identity).read_text()))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            fs=[pool.submit(worker,t,directory,identity) for t in pending]
            for f in as_completed(fs): rows.append(json.loads(f.result().read_text()))
    source_check(manifest)
    validate([r for r in rows if r['task'] in planned],planned,identity)
    publish_reports(directory,rows,all_tasks,identity)
    print(f'Complete: {len(planned)} selected runs validated. Existing results preserved.',flush=True)


if __name__=='__main__':main()
