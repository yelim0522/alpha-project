"""Predeclared planner probes: 18 new runs + 18 frozen matched references.

Six policies x two conditions x seeds 0,1,2. No parameter search. Dry by default.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
from unittest.mock import patch

import coordination_diagnosis as exp
from resume_coordination_diagnosis import publish_if_identical, report, sha
from fresh_planner import FreshPlanner

REFERENCE = exp.ROOT/'sim/results/suffix_guard_pilot_v1/4b9eb52189c469847c4c7b63c0e59ae41a45c2b39459f93f468959013ddb7424'
BASE_FACTORY = exp.make_policy
VARIANTS = {'fresh': (True, False), 'floor': (False, True), 'fresh-floor': (True, True)}
POLICIES = ('early', 'full', 'no-suffix', *VARIANTS)


def make_policy(key):
    return FreshPlanner(*VARIANTS[key]) if key in VARIANTS else BASE_FACTORY(key)


def tasks():
    return [dict(stage='fresh-planner', users=u, memory_mb=m, seconds=600,
                 seed=s, dt=.25, activation='common', policy=p)
            for u, m in ((192, 6000), (128, 12000))
            for s in range(3) for p in POLICIES]


def references(planned):
    manifest = json.loads((REFERENCE/'manifest.json').read_text())
    if exp.digest(manifest) != REFERENCE.name or manifest['python'] != sys.version:
        raise ValueError('reference identity mismatch')
    for name, expected in manifest['source_sha256'].items():
        if sha(exp.ROOT/name) != expected:
            raise ValueError('reference source changed: '+name)
    records, origins = {}, {}
    for task in planned:
        if task['policy'] in VARIANTS:
            continue
        path = REFERENCE/'runs'/(exp.name(task)+'.json')
        row = json.loads(path.read_text())
        if row['task'] != dict(task, stage='suffix-pilot') or row['config'] != vars(exp.config(task)) or row['manifest_sha256'] != REFERENCE.name:
            raise ValueError('reference config mismatch')
        records[exp.name(task)] = row
        origins[exp.name(task)] = dict(path=str(path.relative_to(exp.ROOT)), sha256=sha(path),
                                      manifest_sha256=REFERENCE.name)
    return records, origins


def validate_row(row, task, identity):
    if row['task'] != task or row['config'] != vars(exp.config(task)) or row['manifest_sha256'] != identity:
        raise ValueError('run identity mismatch')
    s, d = row['summary'], row['diagnostics']
    if s['memory_violations'] or s['memory_after_cleanup_reserved_mb'] or max(
            d[k] for k in ('max_gpu_excess', 'max_link_excess', 'wait_error', 'traffic_error')) > 1e-6:
        raise ValueError('resource invariants failed')


def run_batch(batch, directory, identity):
    paths = []
    for task in batch:
        print('start '+exp.name(task)+' (first policy includes shared trace generation)', flush=True)
        with patch.object(exp, 'make_policy', make_policy):
            row = exp.run_task(task)
        row.update(manifest_sha256=identity, origin=dict(kind='executed'))
        path = directory/'runs'/(exp.name(task)+'.json')
        exp.publish(path, json.dumps(row, sort_keys=True, allow_nan=False)+'\n')
        paths.append(str(path))
        s = row['summary']
        print(f"saved {exp.name(task)} SIT={s['sit_mean_s']:.4f} p99={s['sit_p99_s']:.4f} responses={s['responses_completed']}", flush=True)
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--workers', type=int, choices=(1, 2), default=2)
    args = ap.parse_args()
    planned = tasks()
    old, origins = references(planned)
    source = exp.base.sources()
    for name in ('scripts/coordination_diagnosis.py', 'scripts/resume_coordination_diagnosis.py',
                 'scripts/fresh_planner_experiment.py'):
        source[name] = sha(exp.ROOT/name)
    manifest = dict(schema='fresh-planner-v1', tasks=planned, python=sys.version,
                    source_sha256=source, references=origins, variants=VARIANTS,
                    config=vars(exp.config(planned[0])), trace_dt=exp.base.FINE_DT,
                    rules='fresh: plan only in existing max window + executable cycle; '
                          'floor: max(planned prefix duration, prefix tokens / observed EWMA rate)',
                    limits='always stream; original externality/EDF planner retained; actual FCFS/shared; '
                           'not exact queue/admission forecast; dt not converged; exploratory seeds reused')
    identity = exp.digest(manifest)
    directory = exp.ROOT/'sim/results/fresh_planner_v1'/identity
    print('36 records (18 new + 18 references): '+str(directory), flush=True)
    if not args.execute:
        print('DRY RUN: no files or simulations')
        return
    publish_if_identical(directory/'manifest.json', manifest)
    rows, pending = [], []
    for task in planned:
        name = exp.name(task)
        path = directory/'runs'/(name+'.json')
        if path.exists():
            row = json.loads(path.read_text())
            validate_row(row, task, identity)
            rows.append(row)
            print('reuse '+name, flush=True)
        elif name in old:
            row = dict(old[name], task=task, manifest_sha256=identity, original_task=old[name]['task'],
                       origin=dict(kind='reference', **origins[name]))
            validate_row(row, task, identity)
            exp.publish(path, json.dumps(row, sort_keys=True, allow_nan=False)+'\n')
            rows.append(row)
        else:
            pending.append(task)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for users in (192, 128):
            batches = {}
            for task in pending:
                if task['users'] == users:
                    batches.setdefault(task['seed'], []).append(task)
            for f in as_completed([pool.submit(run_batch, b, directory, identity) for b in batches.values()]):
                rows.extend(json.loads(Path(p).read_text()) for p in f.result())
                print(f'Collected {len(rows)}/36', flush=True)
    exp.validate(rows, planned)
    for row in rows:
        validate_row(row, row['task'], identity)
    for origin in origins.values():
        if sha(exp.ROOT/origin['path']) != origin['sha256']:
            raise ValueError('reference modified')
    for name, expected in source.items():
        if sha(exp.ROOT/name) != expected:
            raise ValueError('source changed during execution: '+name)
    publish_if_identical(directory/'report.json', report(rows, identity))
    print('Complete: 36 matched records; shared inputs/resources/source checked; references preserved', flush=True)


if __name__ == '__main__':
    main()
