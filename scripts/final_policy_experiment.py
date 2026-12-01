"""Frozen 900-run protocol; dry-run default, automatic whole-run resume.

Reuse the audited one-burst pilot adapter without changing policies or historical
drivers. Full now includes the adopted recovery split and CPU optimizations; source hashes
isolate new executions from all historical records. Only compact per-seed summaries stay in RAM; full audit records remain
on disk. A completed execution is not automatically a validated performance claim.
"""
import argparse
from contextlib import contextmanager
import fcntl
import math
from pathlib import Path
import statistics
import json
import time
from unittest.mock import patch

import external_policy_pilot as pilot

ROOT = pilot.ROOT
COHORTS = (4, 8, 12, 16, 24, 36)
SEEDS = tuple(range(10001, 10051))
POLICIES = ('reactive', 'pallas', 'full')
LABELS = {'reactive': 'Reactive-hybrid (per-user split; NOT joint ctHO)',
          'pallas': 'Pallas-approx (aligned independent preparation)',
          'full': 'Q-MAC (Queue- and Memory-Aware Migration Coordination)'}
IMPLEMENTATIONS = {'reactive':'ReactiveHybrid', 'pallas':'PallasAligned', 'full':'FastRecoveryFull'}
RESULT_ROOT = 'sim/results/final_policy_evaluation_v2'
T95_DF49 = 2.0095752371292397
EVALUATION_HOLD = False  # Reactive baseline selected; original/inspired ctHO excluded


def tasks():
    return [dict(stage='paper-final-qmac', cohort=n, spread=1., background=2,
                 slots=8, seed=s, policy=p, dt=.0625, episodes=1, seconds=900)
            for n in COHORTS for i,s in enumerate(SEEDS)
            for p in POLICIES[i%3:]+POLICIES[:i%3]]


def make_manifest(planned):
    manifest = pilot.make_manifest(planned)
    source = Path(__file__).resolve()
    manifest['sources'][str(source.relative_to(ROOT))] = pilot.base.sha(source)
    manifest.update(schema='final-policy-evaluation-v2', labels=LABELS,
        implementations=IMPLEMENTATIONS,
        algorithm_name='Q-MAC: Queue- and Memory-Aware Migration Coordination',
        recovery_rule=dict(fractions=[.1,.25,.5],min_saving_model_mb=1.,
            guard='all known completions no later; no pending; unknown future NOT protected'),
        full_implementation='fast_qmac.FastRecoveryFull: '
                            'same adopted recovery split + faster private replay/memo CPU implementation; '
                            'NO traffic start-time selection or replan',
        baseline_contract='reactive = existing per-user ReactiveHybrid, NOT original ctHO or '
                          'ctHO-inspired joint optimization. Historical internal policy_name '
                          'ctho-approx is retained for provenance only; use labels for reporting.',
        pairing='same cohort/seed input across three policies; cohorts are not nested samples',
        scope='final paper evaluation protocol; simulator approximations, not original systems',
        seed_protocol='10001..10050, 50 new evaluation seeds; freeze before execution',
        timing='serial simulator process CPU/wall; order rotated by seed (17/17/16 first positions); '
               'not deployment delay, energy or monetary cost',
        contribution_scope='whole-policy comparison; Q-MAC alone has the adopted recovery split. '
            'Pure timing-coordination attribution requires the same recovery rule on Pallas.',
        statistics='seed is replicate; 95% t intervals df=49; Full-minus-baseline paired '
                   'differences; pointwise intervals, no multiplicity correction; no p99 claim',
        historical_comparison='one burst with 900s drain, unlike old three 60s-reset episodes; '
                              'do not merge with historical 30-seed records')
    return manifest


def run_task(task):
    """Measure only simulator service/control; input construction is excluded."""
    original_factory, original_run = pilot.make_policy, pilot.run_unified_policy
    instances, timing = [], {}
    def factory(key, cfg):
        policy = original_factory(key,cfg)
        if type(policy).__name__ != IMPLEMENTATIONS[key]:
            raise ValueError('frozen policy implementation changed')
        instances.append(policy)
        return policy
    def run(*args, **kwargs):
        cpu,wall = time.process_time(),time.perf_counter()
        try:return original_run(*args, **kwargs)
        finally:timing.update(cpu_s=time.process_time()-cpu,wall_s=time.perf_counter()-wall)
    with patch.object(pilot,'make_policy',factory), patch.object(pilot,'run_unified_policy',run):
        raw = pilot.run_task(task)
    policy = instances[0]
    raw.update(implementation=type(policy).__name__,policy_label=LABELS[task['policy']],timing=timing,
        split_forecasts=getattr(policy,'split_forecasts',0),
        split_choices=len(getattr(policy,'split_records',[])))
    # JSON round-trip normalizes integer map keys before checksumming.
    return json.loads(json.dumps(raw))


def validate_extra(row, implementations=None, labels=None):
    # Archived runs carry their frozen mapping in their manifest. Callers
    # auditing old records may pass it; current executions use current mapping.
    implementations = IMPLEMENTATIONS if implementations is None else implementations
    labels = LABELS if labels is None else labels
    key = row['task']['policy']
    if row['implementation'] != implementations[key] or row['policy_label'] != labels[key]:
        raise ValueError('frozen policy label/type mismatch')
    if any(not math.isfinite(row['timing'][k]) or row['timing'][k]<0 for k in ('cpu_s','wall_s')):
        raise ValueError('invalid simulator timing')
    for k in ('split_forecasts','split_choices'):
        if type(row[k]) is not int or row[k]<0:raise ValueError('invalid split counter')
    events = row['external_events']
    if key != 'full' and (events or row['split_forecasts'] or row['split_choices']):
        raise ValueError('recovery split leaked into baseline')
    if len(events) != row['split_choices']:raise ValueError('split events mismatch')
    from run import make_params
    from types import SimpleNamespace
    c = make_params(SimpleNamespace(**row['config'])).kv_mb_per_token
    seen=set()
    for e in events:
        event_key=tuple(e['key'])
        if event_key in seen or e['event']!='recovery-split' or e['fraction'] not in (.1,.25,.5):
            raise ValueError('invalid/duplicate recovery selection')
        seen.add(event_key)
        if not all(math.isfinite(e[k]) and e[k]>=0 for k in ('before_gpu_tokens','after_gpu_tokens',
                'before_transfer_mb','after_transfer_mb','replaced_mb','reference_mb','chosen_mb')):
            raise ValueError('invalid recovery work')
        if (abs(e['before_gpu_tokens']*c+e['before_transfer_mb']-
                e['after_gpu_tokens']*c-e['after_transfer_mb'])>1e-6
            or abs(e['before_transfer_mb']-e['after_transfer_mb']-e['replaced_mb'])>1e-6
            or e['chosen_mb']>e['reference_mb']-1.+1e-7
            or set(e['reference_finished'])!=set(e['chosen_finished'])
            or any(e['chosen_finished'][u]>v+1e-9 for u,v in e['reference_finished'].items())):
            raise ValueError('recovery conservation/known-completion guard failed')


def compact(row):
    out = {k: row[k] for k in ('task', 'summary', 'groups', 'trace_sha256', 'elapsed_s',
                              'timing','split_forecasts','split_choices')}
    out['waits'] = {e['uid']:e['wait_s'] for e in row['events']
                    if e['event']=='complete' and e['kind']=='recovery'}
    return out


def accept_pair(row, paired):
    key = row['task']['cohort'], row['task']['seed']
    if paired.setdefault(key, row['trace_sha256']) != row['trace_sha256']:
        raise ValueError('unpaired inputs across policies: '+str(key))


def interval(xs, valid=True):
    # Never treat incomplete or absent observations as zero waits.
    if not valid or len(xs) != 50 or any(x is None or not math.isfinite(x) for x in xs):
        return None, None
    half = T95_DF49 * statistics.stdev(xs) / math.sqrt(len(xs))
    mean = statistics.mean(xs)
    return mean-half, mean+half


def report_tables(rows):
    table = pilot.summary_table(rows)
    for out in table:
        out['label'] = LABELS[out['policy']]
        rs = [r for r in rows if (r['task']['cohort'], r['task']['policy']) ==
              (out['cohort_users'], out['policy'])]
        out['elapsed_s_seed_mean'] = statistics.mean(r['elapsed_s'] for r in rs)
        for k in ('cpu_s','wall_s'):
            out['simulator_'+k+'_seed_mean'] = statistics.mean(r['timing'][k] for r in rs)
        out['gpu_tokens_seed_mean'] = statistics.mean(r['summary']['unified_gpu_tokens'] for r in rs)
        for k in ('split_forecasts','split_choices'):
            out[k+'_seed_mean'] = statistics.mean(r[k] for r in rs)
        for group in ('cohort', 'background', 'all'):
            for metric in ('mean_s', 'max_s'):
                low, high = interval([r['groups'][group][metric] for r in rs],
                                     all(pilot.gate(r) for r in rs))
                prefix = group+'_'+metric[:-2]
                out[prefix+'_ci95_low_s'] = low
                out[prefix+'_ci95_high_s'] = high
    seeds = []
    for r in rows:
        out = dict(cohort_users=r['task']['cohort'], seed=r['task']['seed'],
                   policy=r['task']['policy'], label=LABELS[r['task']['policy']],
                   all_moves_completed=pilot.gate(r), elapsed_s=r['elapsed_s'])
        out.update(simulator_cpu_s=r['timing']['cpu_s'],simulator_wall_s=r['timing']['wall_s'],
            transfer_mb=r['summary']['transfer_mb'],gpu_tokens=r['summary']['unified_gpu_tokens'],
            memory_defer_attempts=r['summary']['memory_defer_attempts'],
            split_forecasts=r['split_forecasts'],split_choices=r['split_choices'])
        for group in ('cohort', 'background', 'all'):
            values = r['groups'][group]
            out.update({group+'_'+k: values[k] for k in sorted(values)})
        seeds.append(out)
    paired = []
    indexed = {(r['task']['cohort'], r['task']['seed'], r['task']['policy']): r for r in rows}
    for n in sorted({r['task']['cohort'] for r in rows}):
        for control in ('reactive', 'pallas'):
            pairs = [(indexed[n,s,'full'], indexed[n,s,control]) for s in SEEDS]
            valid = all(pilot.gate(a) and pilot.gate(b) for a,b in pairs)
            for group in ('cohort', 'background', 'all'):
                for metric in ('mean_s', 'max_s'):
                    xs = [a['groups'][group][metric]-b['groups'][group][metric]
                          if a['groups'][group][metric] is not None and
                             b['groups'][group][metric] is not None else None for a,b in pairs]
                    low, high = interval(xs, valid)
                    paired.append(dict(cohort_users=n, comparison='full-minus-'+control,
                        group=group, metric=metric, seeds=len(pairs), completion_gate_passed=valid,
                        mean_difference_s=statistics.mean(xs) if valid else None,
                        ci95_low_s=low, ci95_high_s=high,
                        full_lower_seeds=sum(x < 0 for x in xs) if valid else None,
                        note='negative favors Q-MAC; pointwise 95% t CI; no multiple-comparison correction'))
    return table, seeds, paired


def individual_pairs(rows):
    indexed = {(r['task']['cohort'],r['task']['seed'],r['task']['policy']):r for r in rows}
    result=[]
    for n in sorted({r['task']['cohort'] for r in rows}):
        for s in SEEDS:
            a=indexed[n,s,'full']
            for control in ('reactive','pallas'):
                b=indexed[n,s,control]
                if not (pilot.gate(a) and pilot.gate(b) and set(a['waits'])==set(b['waits'])):continue
                for uid in sorted(a['waits']):
                    result.append(dict(cohort_users=n,seed=s,comparison='full-minus-'+control,
                        uid=uid,group='cohort' if uid<n else 'background',
                        qmac_wait_s=a['waits'][uid],baseline_wait_s=b['waits'][uid],
                        difference_s=a['waits'][uid]-b['waits'][uid]))
    return result


def publish_csv(path, rows):
    content = pilot.csv_text(rows)
    if path.exists():
        if path.read_text() != content:
            raise ValueError('existing report differs: '+str(path))
    else:
        pilot.base.publish(path, content)


def publish_reports(directory, rows, planned, identity):
    scopes = [(n,) for n in COHORTS] + [COHORTS]
    for cohorts in scopes:
        subset = [r for r in rows if r['task']['cohort'] in cohorts]
        expected = [t for t in planned if t['cohort'] in cohorts]
        if {pilot.base.name(r['task']) for r in subset} != {pilot.base.name(t) for t in expected}:
            continue
        subset.sort(key=lambda r: (r['task']['cohort'], r['task']['seed'], r['task']['policy']))
        table, seeds, paired = report_tables(subset)
        stem = 'users_all' if cohorts == COHORTS else 'users_'+str(cohorts[0])
        report = dict(manifest_sha256=identity, execution_complete=True, runs=len(subset),
            completion_gate_passed=all(map(pilot.gate, subset)), performance_claim_validated=False,
            rows=table, statistics='50 seed replicates; pointwise 95% t CIs, no multiplicity correction',
            caution='inspect paired differences, all groups and completion gates; '
                    'max_observed is not a worst-case guarantee; no p99 claim')
        pilot.base.publish_if_identical(directory/'reports'/(stem+'.json'), report)
        for suffix, data in (('', table), ('_seeds', seeds), ('_paired', paired)):
            publish_csv(directory/'reports'/(stem+suffix+'.csv'), data)
        publish_csv(directory/'reports'/(stem+'_individual_paired.csv'),individual_pairs(subset))
        print('Report: '+str(directory/'reports'/(stem+'.csv')), flush=True)


@contextmanager
def experiment_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'execution.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('this experiment is already running; do not launch a second copy') from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def execute(directory, planned, selected, manifest, identity):
    pilot.source_check(manifest)
    pilot.base.publish_if_identical(directory/'manifest.json', manifest)
    for name, expected in manifest['sources'].items():
        target = directory/'source_snapshots'/name
        if target.exists():
            if pilot.base.sha(target) != expected:
                raise ValueError('source snapshot mismatch: '+name)
        else:
            pilot.base.publish(target, (ROOT/name).read_text())
    rows, paired = {}, {}
    with pilot.heartbeat('validating saved runs'):
        for t in planned:
            name = pilot.base.name(t)
            path = directory/'runs'/(name+'.json')
            if path.exists():
                record = pilot.load_record(path, t, identity)
                validate_extra(record)
                accept_pair(record, paired)
                rows[name] = compact(record)
                del record
                if len(rows) % 25 == 0:
                    print(f'  validated {len(rows)} saved runs', flush=True)
    print(f'Resume scan complete: {len(rows)} saved runs validated.', flush=True)
    for index, t in enumerate(selected, 1):
        name = pilot.base.name(t)
        if name in rows:
            print(f'[{index}/{len(selected)}] reuse '+name, flush=True)
            continue
        pilot.source_check(manifest)
        print(f'[{index}/{len(selected)}] start '+name, flush=True)
        with pilot.heartbeat(name):
            record = pilot.seal(run_task(t), identity)
        pilot.validate([record], [t], identity)
        validate_extra(record)
        accept_pair(record, paired)
        pilot.source_check(manifest)
        pilot.base.publish_if_identical(directory/'runs'/(name+'.json'), record)
        rows[name] = compact(record)
        g = record['groups']['cohort']
        print(f"  saved cohort={g['completed']}/{g['arrivals']} mean={g['mean_s']} "
              f"completion_gate={'PASS' if pilot.gate(record) else 'REVIEW'}", flush=True)
        del record
        # Publish once a cohort finishes, not repeatedly after every later run.
        count = sum(r['task']['cohort'] == t['cohort'] for r in rows.values())
        if count == len(SEEDS)*len(POLICIES):
            publish_reports(directory, list(rows.values()), planned, identity)
    pilot.source_check(manifest)
    publish_reports(directory, list(rows.values()), planned, identity)
    subset = [rows[pilot.base.name(t)] for t in selected]
    status = 'PASS' if all(map(pilot.gate, subset)) else 'REVIEW: incomplete/cancelled moves'
    print(f'Complete: {len(subset)} selected runs validated; completion gate {status}.', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--users', choices=tuple(map(str, COHORTS))+('all',), default='all')
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--resume', action='store_true', help='optional; completed runs always resume')
    args = ap.parse_args(argv)
    if EVALUATION_HOLD and args.execute:
        ap.error('900-run evaluation is ON HOLD. No simulation or result files created.')
    planned = tasks()
    selected = [t for t in planned if args.users == 'all' or t['cohort'] == int(args.users)]
    manifest = make_manifest(planned)
    identity = pilot.base.digest(manifest)
    directory = ROOT/RESULT_ROOT/identity
    print(f'{len(selected)}/{len(planned)} runs; {len(SEEDS)} paired seeds {SEEDS[0]}..{SEEDS[-1]}; '
          f'cohort={args.users} + 2 prior recoveries; memory=8192 model MB; dt=.0625', flush=True)
    print('One burst per seed; common 900s simulated horizon; no resets; policies frozen.', flush=True)
    for key, label in LABELS.items():
        print('  '+key+' -> '+label)
    print('Results: '+str(directory), flush=True)
    if EVALUATION_HOLD:
        print('ON HOLD: matrix is historical preparation, not an approved final baseline set.')
    if not args.execute:
        print('DRY RUN: no trace, simulation or result files created. Add --execute to run.')
        return
    with experiment_lock(directory):
        execute(directory, planned, selected, manifest, identity)


if __name__ == '__main__':
    main()
