"""Prepare 75 paired Q-MAC ablation runs; dry-run default, automatic resume.

Only planning memory visibility and the additional recovery split are ablated.
All five policies execute under the same live resource and memory constraints.
Three seeds are a preflight, not a final significance or p99 experiment.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import final_policy_experiment as final

pilot = final.pilot
ROOT = pilot.ROOT
COHORTS = (4, 8, 12, 16, 24)
SEEDS = (10001, 10002, 10003)
POLICIES = ('pallas', 'early', 'queue-work', 'queue-memory', 'full')
RESULT_ROOT = 'sim/results/qmac_ablation_pilot_v1'
LABELS = {
    'pallas': 'Pallas-approx',
    'early': 'Pallas-approx + 1s early start',
    'queue-work': 'Queue-aware timing (no planning memory, no recovery adjustment)',
    'queue-memory': 'Queue/memory-aware timing (no recovery adjustment)',
    'full': 'Q-MAC (queue/memory-aware timing + recovery adjustment)',
}
IMPLEMENTATIONS = dict(pallas='PallasAligned', early='EarlyStart',
                      full='FastRecoveryFull',
                      **{'queue-work': 'TimingAblation', 'queue-memory': 'TimingAblation'})
FEATURES = {
    'pallas': dict(start='independent', forecast=None, recovery_adjustment=False),
    'early': dict(start='independent_plus_1s', forecast=None, recovery_adjustment=False),
    'queue-work': dict(start='joint_queue', forecast='work', recovery_adjustment=False),
    'queue-memory': dict(start='joint_queue', forecast='memory', recovery_adjustment=False),
    'full': dict(start='joint_queue', forecast='memory', recovery_adjustment=True),
}
COMPARISONS = tuple(zip(POLICIES[1:], POLICIES[:-1])) + (
    ('full', 'pallas'), ('full', 'early'))
COUNTERS = ('forecast_calls', 'memo_hits', 'memo_evaluations', 'snapshot_count')

from coordination_policies import EarlyStart
from external_model_profiles import validate_main_config
from fast_qmac import FastRecoveryFull

# Keep the original factory before run_task temporarily routes the pilot adapter.
_main_factory = pilot.make_policy


class TimingAblation(FastRecoveryFull):
    """Current optimized Q-MAC planner with ONLY recovery adjustment disabled.

level='work' additionally hides memory from private planning replay. The live
executor, reservations, admission order and ordinary hybrid fallback stay intact.
"""
    implementation_variant = 'qmac-timing-ablation-fast-v1'

    def prepare_resources(self, t):
        pass


def make_policy(key, cfg):
    validate_main_config(cfg)
    if key in ('pallas', 'full'):
        return _main_factory(key, cfg)
    if key == 'early':
        return EarlyStart(early_seconds=1.)
    if key in ('queue-work', 'queue-memory'):
        return TimingAblation(level=FEATURES[key]['forecast'])
    raise ValueError('unknown ablation policy: '+key)


def tasks():
    rows = []
    for ni, n in enumerate(COHORTS):
        for si, seed in enumerate(SEEDS):
            offset = (ni*len(SEEDS)+si) % len(POLICIES)
            for policy in POLICIES[offset:]+POLICIES[:offset]:
                rows.append(dict(stage='qmac-ablation-pilot', cohort=n, spread=1.,
                    background=2, slots=8, seed=seed, policy=policy,
                    dt=.0625, episodes=1, seconds=900))
    return rows


def make_manifest(planned):
    manifest = pilot.make_manifest(planned)
    for path in (Path(__file__).resolve(), Path(final.__file__).resolve()):
        manifest['sources'][str(path.relative_to(ROOT))] = pilot.base.sha(path)
    manifest.update(schema='qmac-ablation-pilot-v1', labels=LABELS,
        implementations=IMPLEMENTATIONS, ablation_features=FEATURES,
        seed_protocol='10001..10003: paired subset of prior final evaluation; 3-seed preflight only',
        pairing='same input per cohort/seed across all five policies; cohorts are not nested samples',
        scope='incremental ablation preflight, not a tuned/new algorithm or final superiority claim',
        common_execution='8192 model MB; shared FCFS GPU/link, no recovery priority; '
            'same live memory admission/reservation, activation and ordinary hybrid fallback',
        ablation_contract='work vs memory changes private planning only; '
            'queue-memory vs full changes only extra recovery adjustment; '
            'early vs queue-work is the joint timing planner package, not a single-rule toggle',
        recovery_rule=dict(fractions=[.1,.25,.5], min_saving_model_mb=1.,
            guard='all known completions no later, no pending; unknown future not protected'),
        timing='serial simulator process CPU/wall; 5-way order rotated across cohort/seed pairs; '
            'each policy occupies each position 3 times over 75 runs; not controller latency',
        statistics='3 paired seed replicates; means/sample SD/min/max and paired differences; '
            'no significance decision, confidence interval or p99 claim',
        historical_comparison='fresh separate records; same one-burst/900s protocol as final evaluation')
    return manifest


def run_task(task):
    original_run = pilot.run_unified_policy
    instances, timing = [], {}

    def factory(key, cfg):
        policy = make_policy(key, cfg)
        if type(policy).__name__ != IMPLEMENTATIONS[key]:
            raise ValueError('frozen ablation implementation changed')
        instances.append(policy)
        return policy

    def timed_run(*args, **kwargs):
        cpu, wall = time.process_time(), time.perf_counter()
        try:
            return original_run(*args, **kwargs)
        finally:
            timing.update(cpu_s=time.process_time()-cpu, wall_s=time.perf_counter()-wall)

    with patch.object(pilot, 'make_policy', factory), \
            patch.object(pilot, 'run_unified_policy', timed_run):
        raw = pilot.run_task(task)
    policy = instances[0]
    raw.update(implementation=type(policy).__name__, policy_label=LABELS[task['policy']],
        timing=timing, ablation_features=FEATURES[task['policy']],
        split_forecasts=getattr(policy, 'split_forecasts', 0),
        split_choices=len(getattr(policy, 'split_records', [])),
        planner_counters={key: getattr(policy, key, 0) for key in COUNTERS})
    return json.loads(json.dumps(raw))


def validate_extra(row):
    final.validate_extra(row, implementations=IMPLEMENTATIONS, labels=LABELS)
    if row['ablation_features'] != FEATURES[row['task']['policy']]:
        raise ValueError('ablation feature mismatch')
    if set(row['planner_counters']) != set(COUNTERS) or any(
            type(v) is not int or v < 0 for v in row['planner_counters'].values()):
        raise ValueError('invalid planner counter')


def compact(row):
    return dict(final.compact(row), planner_counters=row['planner_counters'])


def metrics(row):
    out = {group+'_'+key: row['groups'][group][key]
           for group in ('cohort', 'background', 'all') for key in ('mean_s', 'max_s')}
    out.update({key: row['summary'][key] for key in (
        'transfer_mb', 'unified_gpu_tokens', 'memory_defer_attempts',
        'memory_peak_reserved_target_mb', 'memory_peak_actual_target_mb')})
    out.update(simulator_cpu_s=row['timing']['cpu_s'], simulator_wall_s=row['timing']['wall_s'],
               split_forecasts=row['split_forecasts'], split_choices=row['split_choices'])
    # JSON snapshots sort keys; keep CSV columns identical before/after resume.
    out.update({key: row['planner_counters'][key] for key in COUNTERS})
    return out


def describe(values):
    if not values or any(x is None or not math.isfinite(x) for x in values):
        return dict(mean=None, sample_sd=None, minimum=None, maximum=None)
    return dict(mean=statistics.mean(values),
        sample_sd=statistics.stdev(values) if len(values)>1 else None,
        minimum=min(values), maximum=max(values))


def report_tables(rows):
    with patch.object(pilot, 'LABELS', LABELS):
        summary = pilot.summary_table(rows)
    for item in summary:
        rs = [r for r in rows if (r['task']['cohort'], r['task']['policy']) ==
              (item['cohort_users'], item['policy'])]
        for metric in metrics(rs[0]):
            for stat, value in describe([metrics(r)[metric] for r in rs]).items():
                item[metric+'_seed_'+stat] = value
    seeds = [dict(cohort_users=r['task']['cohort'], seed=r['task']['seed'],
                  policy=r['task']['policy'], label=LABELS[r['task']['policy']],
                  completion_gate_passed=pilot.gate(r), **metrics(r)) for r in rows]
    index = {(r['task']['cohort'], r['task']['seed'], r['task']['policy']): r for r in rows}
    paired = []
    for n in sorted({r['task']['cohort'] for r in rows}):
        for candidate, control in COMPARISONS:
            pairs = [(index[n,s,candidate], index[n,s,control]) for s in SEEDS]
            valid = all(pilot.gate(a) and pilot.gate(b) for a,b in pairs)
            for metric in metrics(pairs[0][0]):
                xs = [metrics(a)[metric]-metrics(b)[metric] for a,b in pairs] if valid else []
                paired.append(dict(cohort_users=n, comparison=candidate+'-minus-'+control,
                    metric=metric, seeds=len(pairs), completion_gate_passed=valid,
                    **describe(xs), candidate_lower_seeds=sum(x<0 for x in xs) if valid else None,
                    note='paired seed differences; preflight descriptive only; GPU work need not decrease'))
    return summary, seeds, paired


def publish_reports(directory, rows, planned, identity):
    for cohorts in [(n,) for n in COHORTS]+[COHORTS]:
        subset = sorted((r for r in rows if r['task']['cohort'] in cohorts),
                        key=lambda r:(r['task']['cohort'],r['task']['seed'],r['task']['policy']))
        expected = [t for t in planned if t['cohort'] in cohorts]
        if {pilot.base.name(r['task']) for r in subset} != {pilot.base.name(t) for t in expected}:
            continue
        table, seeds, paired = report_tables(subset)
        stem = 'users_all' if cohorts==COHORTS else 'users_'+str(cohorts[0])
        report = dict(manifest_sha256=identity, execution_complete=True, runs=len(subset),
            completion_gate_passed=all(map(pilot.gate,subset)), performance_claim_validated=False,
            rows=table, statistics='3 seed replicates; descriptive paired comparisons only')
        pilot.base.publish_if_identical(directory/'reports'/(stem+'.json'), report)
        for suffix, data in (('',table), ('_seeds',seeds), ('_paired',paired)):
            final.publish_csv(directory/'reports'/(stem+suffix+'.csv'),data)
        print('Report: '+str(directory/'reports'/(stem+'.csv')),flush=True)


def execute(directory, planned, selected, manifest, identity):
    pilot.source_check(manifest)
    pilot.base.publish_if_identical(directory/'manifest.json', manifest)
    for name, expected in manifest['sources'].items():
        target = directory/'source_snapshots'/name
        if target.exists():
            if pilot.base.sha(target)!=expected:
                raise ValueError('source snapshot mismatch: '+name)
        else:
            pilot.base.publish(target,(ROOT/name).read_text())
    rows, paired = {}, {}
    with pilot.heartbeat('validating saved ablation runs'):
        for task in planned:
            name = pilot.base.name(task)
            path = directory/'runs'/(name+'.json')
            if path.exists():
                record = pilot.load_record(path,task,identity)
                validate_extra(record)
                final.accept_pair(record,paired)
                rows[name] = compact(record)
    print(f'Resume scan complete: {len(rows)} saved runs validated.',flush=True)
    for i, task in enumerate(selected,1):
        name = pilot.base.name(task)
        if name in rows:
            print(f'[{i}/{len(selected)}] reuse '+name,flush=True)
            continue
        pilot.source_check(manifest)
        print(f'[{i}/{len(selected)}] start '+name,flush=True)
        with pilot.heartbeat(name):
            record = pilot.seal(run_task(task),identity)
        pilot.validate([record],[task],identity)
        validate_extra(record)
        final.accept_pair(record,paired)
        pilot.source_check(manifest)
        pilot.base.publish_if_identical(directory/'runs'/(name+'.json'),record)
        rows[name] = compact(record)
        c, b = record['groups']['cohort'], record['groups']['background']
        print(f"  saved cohort={c['completed']}/{c['arrivals']} mean={c['mean_s']}; "
              f"prior={b['completed']}/{b['arrivals']} mean={b['mean_s']}; "
              f"gate={'PASS' if pilot.gate(record) else 'REVIEW'}",flush=True)
        del record
        if sum(r['task']['cohort']==task['cohort'] for r in rows.values()) == len(SEEDS)*len(POLICIES):
            publish_reports(directory,list(rows.values()),planned,identity)
    pilot.source_check(manifest)
    publish_reports(directory,list(rows.values()),planned,identity)
    valid = all(pilot.gate(rows[pilot.base.name(t)]) for t in selected)
    print(f'Complete: {len(selected)} selected runs validated; completion gate '
          f'{"PASS" if valid else "REVIEW"}. Three-seed preflight only.',flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--users',choices=tuple(map(str,COHORTS))+('all',),default='all')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--resume',action='store_true',help='optional: completed identical runs always resume')
    args = parser.parse_args(argv)
    planned = tasks()
    selected = [t for t in planned if args.users=='all' or t['cohort']==int(args.users)]
    manifest = make_manifest(planned)
    identity = pilot.base.digest(manifest)
    directory = ROOT/RESULT_ROOT/identity
    print(f'{len(selected)}/{len(planned)} runs; users={args.users} + 2 prior recoveries; '
          f'memory=8192 model MB; seeds={SEEDS}; dt=.0625; one burst, 900s horizon',flush=True)
    for key in POLICIES:
        print('  '+key+' -> '+LABELS[key])
    print('Results: '+str(directory),flush=True)
    print('Combined CSV: '+str(directory/'reports/users_all.csv'),flush=True)
    if not args.execute:
        print('DRY RUN: no trace, simulation or result files created. Add --execute to run.')
        return
    with final.experiment_lock(directory):
        execute(directory,planned,selected,manifest,identity)


if __name__=='__main__':
    main()
