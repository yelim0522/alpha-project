"""Step-2 pilot: early vs frozen Full vs opt-in personal guard, development only.

8/16/36 bursts, 8192 model MB, two prior recoveries, seeds 4001..4003,
one 60s episode, dt .0625. Default dry-run. No legacy files are overwritten.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import burst_load_sweep as sweep
from personal_guard_policy import PersonalGuard, guard_violation

base = sweep.base
ROOT = sweep.ROOT
ALLOWANCE = .25


def tasks():
    return [dict(stage='personal-guard', cohort=n, spread=1., background=2, slots=8,
        seed=s, policy=p, dt=.0625, episodes=1, seconds=60)
        for n in (8, 16, 36) for s in (4001, 4002, 4003)
        for p in ('early', 'queue-memory', 'guard')]


def run_task(t):
    if t['policy'] == 'guard':
        p = PersonalGuard(ALLOWANCE)
        with patch.object(base, 'make_policy', return_value=p):
            r = sweep.run_task(t)
        r['guard_records'] = p.guard_records
    else:
        r = sweep.run_task(t)
        r['guard_records'] = []
    return r


def validate(rows, planned, identity):
    sweep.validate(rows, planned, identity)
    for r in rows:
        if r['task']['policy'] != 'guard' and r['guard_records']:
            raise ValueError('guard data on frozen control')
        for d in r['guard_records']:
            if d['allowance_s'] != ALLOWANCE:
                raise ValueError('guard allowance changed')
            # JSON stores integer dictionary keys as strings. Normalize solely
            # for recomputation, not when publishing original records.
            bounds = {int(k):v for k,v in d['bounds'].items()}
            check = guard_violation({'finished':{int(k):v for k,v in d['selected_finish'].items()}}, bounds)
            stored = d['selected_check']
            assert check['feasible'] == stored['feasible'] and check['missing'] == stored['missing']
            assert check['excess'] == {int(k):v for k,v in stored['excess'].items()}
            if d['status'] == 'repaired-new-plans':
                if not check['feasible'] or d['reference_missing']:
                    raise ValueError('uncertified repair accepted')
                changed = {int(k) for k,v in d['selected_starts'].items()
                           if v != d['original_starts'][k]}
                if not changed <= set(d['new_ids']):
                    raise ValueError('retained plan moved during step 2')
            elif d['selected_starts'] != d['original_starts']:
                raise ValueError('fallback did not preserve Full')


def summary_table(rows):
    table = sweep.summary_table(rows)
    for out in table:
        rs = [r for r in rows if r['task']['cohort'] == out['cohort_users'] and r['task']['policy'] == out['policy']]
        records = [d for r in rs for d in r['guard_records']]
        out.update(guard_batches=len(records),
            guard_repaired_batches=sum(d['status']=='repaired-new-plans' for d in records),
            guard_infeasible_batches=sum(d['status']=='no-feasible-candidate' for d in records),
            guard_unresolved_batches=sum(d['status']=='reference-unresolved' for d in records),
            guard_changed_new_plans=sum(sum(v != d['original_starts'][k]
                for k,v in d['selected_starts'].items()) for d in records),
            guard_extra_forecast_calls=sum(d['extra_forecast_calls'] for d in records),
            guard_seconds_seed_mean=sum(d['guard_seconds'] for d in records)/len(rs))
    return table


def make_manifest(planned):
    m = sweep.make_manifest(planned)
    for path in (Path(__file__).resolve(), ROOT/'scripts/personal_guard_policy.py'):
        m['sources'][str(path.relative_to(ROOT))] = base.sha(path)
    m.update(schema='personal-guard-pilot-v1', cohort_counts=[8,16,36],
        allowance_s=ALLOWANCE, development_seeds=[4001,4002,4003],
        scenario='same-target 1s burst, two prior recoveries, one 60s episode, fixed 8192 model MB',
        labels={'early':'Pallas-aligned +1s early', 'queue-memory':'frozen Full', 'guard':'Full + local personal guard'},
        guard='new users bounded by same-state early reference +.25s; existing jobs/plans by current Full +.25s',
        search='keep feasible Full; else all-early batch and single-new-user grid substitutions; no retained plan changes',
        fallback='preserve Full and log unresolved reference or no feasible candidate; no safety/optimality guarantee',
        limits='per-decision conditional bounds, not cumulative guarantees; unknown future users and later decisions can invalidate them; '
               'time-grid convergence unverified; no replan, compression, EDF or compute-time accounting added')
    return m


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    planned = tasks()
    m = make_manifest(planned)
    identity = base.digest(m)
    directory = ROOT/'sim/results/personal_guard_pilot_v1'/identity
    print(f'{len(planned)} development runs; allowance={ALLOWANCE}s; {directory}', flush=True)
    if not args.execute:
        print('DRY RUN: no trace, simulation, or results created.')
        return
    base.publish_if_identical(directory/'manifest.json', m)
    rows = []
    for i, t in enumerate(planned, 1):
        sweep.source_check(m)
        path = directory/'runs'/(base.name(t)+'.json')
        if path.exists():
            r = json.loads(path.read_text())
            print('reuse '+base.name(t), flush=True)
        else:
            print(f'[{i}/{len(planned)}] start '+base.name(t), flush=True)
            r = run_task(t)
            r['manifest_sha256'] = identity
            validate([r], [t], identity)
            sweep.source_check(m)
            base.publish(path, json.dumps(r, sort_keys=True, allow_nan=False)+'\n')
        validate([r], [t], identity)
        rows.append(r)
        g=r['groups']['cohort']
        print(f"  mean={g['mean_s']:.4f}, episode max={g['episode_max_mean_s']:.4f}; "
              f"completed={g['completed']}/{g['arrivals']}", flush=True)
    validate(rows, planned, identity)
    sweep.source_check(m)
    report = dict(complete=True, runs=len(rows), rows=summary_table(rows))
    base.publish_if_identical(directory/'report.json', report)
    path = directory/'summary.csv'
    content = sweep.comparison.csv_text(report['rows'])
    if path.exists():
        if path.read_text() != content:
            raise ValueError('existing CSV differs')
    else:
        base.publish(path, content)
    print('Complete; Report: '+str(path), flush=True)


if __name__ == '__main__':
    main()
