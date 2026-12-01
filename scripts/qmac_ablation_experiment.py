"""Frozen 1,250-run, 50-seed Q-MAC ablation evaluation. Dry-run by default.

Reuses the pilot's exact five policies, scenario adapter and validation.
Runs are newly measured in a separate source-addressed directory. Completed
identical evaluation runs resume; pilot CPU measurements are not imported.
"""
import argparse
from pathlib import Path
from unittest.mock import patch

import qmac_ablation_pilot as ablation

pilot, final = ablation.pilot, ablation.final
ROOT = ablation.ROOT
COHORTS = ablation.COHORTS
POLICIES = ablation.POLICIES
LABELS = ablation.LABELS
SEEDS = tuple(range(10001, 10051))
RESULT_ROOT = 'sim/results/qmac_ablation_evaluation_v1'
STATISTICS = ('50 seed replicates; pointwise 95% t intervals (df=49); '
              'paired candidate-minus-control; no multiplicity correction or p99 claim')
run_task = ablation.run_task


def tasks():
    rows = []
    for n in COHORTS:
        for i, seed in enumerate(SEEDS):
            offset = i % len(POLICIES)
            for policy in POLICIES[offset:]+POLICIES[:offset]:
                rows.append(dict(stage='qmac-ablation-evaluation', cohort=n, spread=1.,
                    background=2, slots=8, seed=seed, policy=policy,
                    dt=.0625, episodes=1, seconds=900))
    return rows


def make_manifest(planned):
    manifest = ablation.make_manifest(planned)
    source = Path(__file__).resolve()
    manifest['sources'][str(source.relative_to(ROOT))] = pilot.base.sha(source)
    manifest.update(schema='qmac-ablation-evaluation-v1',
        seed_protocol='10001..10050; same seeds as whole-policy final evaluation, '
            'including three pilot seeds; no parameter tuning after pilot; '
            'not a new independent replication of those shared inputs',
        scope='frozen incremental ablation evaluation; identical adopted policies and coefficients',
        timing='serial simulator CPU/wall; each policy occupies each order position '
            '10 times per cohort; newly measured 1250 runs, not mixed with pilot CPU timings',
        statistics=STATISTICS,
        historical_comparison='pilot and whole-policy records preserved; only matching runs '
            'within this evaluation identity resume automatically',
        report_contract='summary, 1250 seed rows, six paired comparisons per cohort, '
            'individual paired waits; incomplete pairs suppress estimates/intervals')
    return manifest


def validate_report_rows(rows):
    cohorts = {r['task']['cohort'] for r in rows}
    if not cohorts or not cohorts <= set(COHORTS):
        raise ValueError('unexpected report cohort')
    keys = [(r['task']['cohort'],r['task']['seed'],r['task']['policy']) for r in rows]
    expected = {(n,s,p) for n in cohorts for s in SEEDS for p in POLICIES}
    if len(keys)!=len(set(keys)) or set(keys)!=expected:
        raise ValueError('reports require all paired seeds/policies without duplicates')
    paired = {}
    for row in rows:
        final.accept_pair(row,paired)


def report_tables(rows):
    validate_report_rows(rows)
    # Reuse the unchanged descriptive report writer on this frozen seed set.
    # This scope affects reporting only, restores the pilot globals, and never
    # changes policy factories or execution. The driver is deliberately serial.
    with patch.object(ablation, 'SEEDS', SEEDS):
        summary, seeds, paired = ablation.report_tables(rows)
    index = {(r['task']['cohort'],r['task']['seed'],r['task']['policy']):r for r in rows}
    for item in summary:
        rs = [index[item['cohort_users'],s,item['policy']] for s in SEEDS]
        valid = all(map(pilot.gate,rs))
        for key in ablation.metrics(rs[0]):
            low, high = final.interval([ablation.metrics(r)[key] for r in rs],valid)
            item[key+'_ci95_low'], item[key+'_ci95_high'] = low, high
    comparisons = {a+'-minus-'+b:(a,b) for a,b in ablation.COMPARISONS}
    for item in paired:
        a, b = comparisons[item['comparison']]
        n, key = item['cohort_users'], item['metric']
        valid = item['completion_gate_passed']
        xs = [ablation.metrics(index[n,s,a])[key]-ablation.metrics(index[n,s,b])[key]
              for s in SEEDS] if valid else []
        item['ci95_low'], item['ci95_high'] = final.interval(xs,valid)
        item['note'] = STATISTICS+'; GPU work need not decrease'
    return summary, seeds, paired


def individual_pairs(rows):
    validate_report_rows(rows)
    index = {(r['task']['cohort'],r['task']['seed'],r['task']['policy']):r for r in rows}
    result = []
    for n in sorted({r['task']['cohort'] for r in rows}):
        for seed in SEEDS:
            for candidate, control in ablation.COMPARISONS:
                a,b = index[n,seed,candidate],index[n,seed,control]
                if not (pilot.gate(a) and pilot.gate(b)):
                    continue
                if set(a['waits'])!=set(b['waits']):
                    raise ValueError('completed runs contain different user sets')
                for uid in sorted(a['waits']):
                    result.append(dict(cohort_users=n,seed=seed,
                        comparison=candidate+'-minus-'+control,
                        uid=uid,group='cohort' if uid<n else 'background',
                        candidate_wait_s=a['waits'][uid],control_wait_s=b['waits'][uid],
                        difference_s=a['waits'][uid]-b['waits'][uid]))
    return result


def publish_reports(directory, rows, planned, identity):
    for cohorts in [(n,) for n in COHORTS]+[COHORTS]:
        subset = sorted((r for r in rows if r['task']['cohort'] in cohorts),
                        key=lambda r:(r['task']['cohort'],r['task']['seed'],r['task']['policy']))
        expected = [t for t in planned if t['cohort'] in cohorts]
        if {pilot.base.name(r['task']) for r in subset} != {pilot.base.name(t) for t in expected}:
            continue
        summary, seeds, paired = report_tables(subset)
        stem = 'users_all' if cohorts==COHORTS else 'users_'+str(cohorts[0])
        report = dict(manifest_sha256=identity, execution_complete=True, runs=len(subset),
            completion_gate_passed=all(map(pilot.gate,subset)), performance_claim_validated=False,
            rows=summary, statistics=STATISTICS,
            caution='inspect all groups, paired intervals and individual waits; '
                'observed maximum is not a worst-case guarantee; CPU is simulator process time')
        pilot.base.publish_if_identical(directory/'reports'/(stem+'.json'),report)
        for suffix, data in (('',summary),('_seeds',seeds),('_paired',paired),
                             ('_individual_paired',individual_pairs(subset))):
            final.publish_csv(directory/'reports'/(stem+suffix+'.csv'),data)
        print('Report: '+str(directory/'reports'/(stem+'.csv')),flush=True)


def execute(directory, planned, selected, manifest, identity):
    pilot.source_check(manifest)
    pilot.base.publish_if_identical(directory/'manifest.json',manifest)
    for name, expected in manifest['sources'].items():
        target = directory/'source_snapshots'/name
        if target.exists():
            if pilot.base.sha(target)!=expected:
                raise ValueError('source snapshot mismatch: '+name)
        else:
            pilot.base.publish(target,(ROOT/name).read_text())
    rows, paired = {}, {}
    with pilot.heartbeat('validating saved 50-seed ablation runs'):
        for task in planned:
            name = pilot.base.name(task)
            path = directory/'runs'/(name+'.json')
            if path.exists():
                record = pilot.load_record(path,task,identity)
                ablation.validate_extra(record)
                final.accept_pair(record,paired)
                rows[name] = ablation.compact(record)
                del record
                if len(rows)%50==0:
                    print(f'  validated {len(rows)} saved runs',flush=True)
    print(f'Resume scan complete: {len(rows)} saved runs validated.',flush=True)
    for i,task in enumerate(selected,1):
        name = pilot.base.name(task)
        if name in rows:
            print(f'[{i}/{len(selected)}] reuse '+name,flush=True)
            continue
        pilot.source_check(manifest)
        print(f'[{i}/{len(selected)}] start '+name,flush=True)
        with pilot.heartbeat(name):
            record = pilot.seal(run_task(task),identity)
        pilot.validate([record],[task],identity)
        ablation.validate_extra(record)
        final.accept_pair(record,paired)
        pilot.source_check(manifest)
        pilot.base.publish_if_identical(directory/'runs'/(name+'.json'),record)
        rows[name] = ablation.compact(record)
        c,b = record['groups']['cohort'],record['groups']['background']
        print(f"  saved cohort={c['completed']}/{c['arrivals']} mean={c['mean_s']}; "
              f"prior={b['completed']}/{b['arrivals']} mean={b['mean_s']}; "
              f"gate={'PASS' if pilot.gate(record) else 'REVIEW'}",flush=True)
        del record
        if sum(r['task']['cohort']==task['cohort'] for r in rows.values())==len(SEEDS)*len(POLICIES):
            publish_reports(directory,list(rows.values()),planned,identity)
    pilot.source_check(manifest)
    publish_reports(directory,list(rows.values()),planned,identity)
    valid = all(pilot.gate(rows[pilot.base.name(t)]) for t in selected)
    print(f'Complete: {len(selected)} selected runs validated; completion gate '
          f'{"PASS" if valid else "REVIEW"}. Inspect paired reports before drawing conclusions.',flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--users',choices=tuple(map(str,COHORTS))+('all',),default='all')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--resume',action='store_true',help='optional: matching completed runs always resume')
    args = parser.parse_args(argv)
    planned = tasks()
    selected = [t for t in planned if args.users=='all' or t['cohort']==int(args.users)]
    manifest = make_manifest(planned)
    identity = pilot.base.digest(manifest)
    directory = ROOT/RESULT_ROOT/identity
    print(f'{len(selected)}/{len(planned)} runs; 50 paired seeds 10001..10050; '
          f'users={args.users} + 2 prior recoveries; memory=8192 model MB; dt=.0625',flush=True)
    print('Same frozen five policies; one burst per seed, 900s simulated horizon.',flush=True)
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
