"""Pilot: change only Full's suffix-defer criterion, plus always-stream control.

128 users / 12000 MB and 192 users / 6000 MB, six policies, three seeds.
Reuse twelve frozen baseline records only after source/config/input checks.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import coordination_diagnosis as exp
from resume_coordination_diagnosis import publish_if_identical, report, sha
from suffix_guard import CostGuardedCoordinated

REFERENCE = exp.ROOT/'sim/results/coordination_diagnosis_v1/2bf1d6d3ce8e3986c03d16a8aa4dd54a7f136a9dada88b44116ec2ff29e22734'
BASE_FACTORY = exp.make_policy
POLICIES = ('p1', 'early', 'timing', 'full', 'guarded', 'no-suffix')


def make_policy(key):
    return CostGuardedCoordinated() if key == 'guarded' else BASE_FACTORY(key)


def tasks():
    return [dict(stage='suffix-pilot', users=u, memory_mb=m, seconds=600,
                 seed=s, dt=.25, activation='common', policy=p)
            for u, m in ((128, 12000), (192, 6000))
            for s in range(3) for p in POLICIES]


def reference_records(planned):
    manifest = json.loads((REFERENCE/'manifest.json').read_text())
    if exp.digest(manifest) != REFERENCE.name or manifest['python'] != sys.version:
        raise ValueError('reference manifest/Python mismatch')
    for name, expected in manifest['source_sha256'].items():
        if sha(exp.ROOT/name) != expected:
            raise ValueError('reference source changed: '+name)
    records, provenance = {}, {}
    for t in planned:
        if t['users'] != 192 or t['memory_mb'] != 6000 or t['policy'] not in exp.base.POLICIES:
            continue
        path = REFERENCE/'runs'/(exp.name(t)+'.json')
        row = json.loads(path.read_text())
        expected = dict(t, stage='audit')
        if row['task'] != expected or row['config'] != vars(exp.config(t)) or row['manifest_sha256'] != REFERENCE.name:
            raise ValueError('reference run mismatch')
        records[exp.name(t)] = row
        provenance[exp.name(t)] = dict(path=str(path.relative_to(exp.ROOT)), sha256=sha(path),
                                       manifest_sha256=REFERENCE.name)
    return records, provenance


def run_batch(batch, directory, identity):
    paths = []
    for task in batch:
        print('start '+exp.name(task), flush=True)
        # Factory substitution is process-local; simulation/observer are unchanged.
        with patch.object(exp, 'make_policy', make_policy):
            row = exp.run_task(task)
        row.update(manifest_sha256=identity, origin=dict(kind='executed'))
        path = directory/'runs'/(exp.name(task)+'.json')
        exp.publish(path, json.dumps(row, sort_keys=True, allow_nan=False)+'\n')
        paths.append(str(path))
        s = row['summary']
        preps = [j for j in row['job_records'] if j['kind'] == 'prep']
        defer = 100*sum(not j['stream_suffix'] for j in preps)/len(preps) if preps else 0
        print(f"saved {exp.name(task)} SIT={s['sit_mean_s']:.3f} p99={s['sit_p99_s']:.3f} "
              f"responses={s['responses_completed']} defer={defer:.1f}%", flush=True)
    return paths


def validate_row(row, task, identity):
    if row['task'] != task or row['manifest_sha256'] != identity or row['config'] != vars(exp.config(task)):
        raise ValueError('resume run identity/config mismatch')
    s, d = row['summary'], row['diagnostics']
    if s['memory_violations'] or s['memory_after_cleanup_reserved_mb'] or max(d[k] for k in
            ('max_gpu_excess', 'max_link_excess', 'wait_error', 'traffic_error')) > 1e-6:
        raise ValueError('resource invariant failed')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--workers', type=int, choices=(1, 2), default=2)
    args = ap.parse_args()
    planned = tasks()
    old, provenance = reference_records(planned)
    source = exp.base.sources()
    for name in ('scripts/coordination_diagnosis.py', 'scripts/resume_coordination_diagnosis.py',
                 'scripts/suffix_guard_experiment.py'):
        source[name] = sha(exp.ROOT/name)
    manifest = dict(schema='suffix-guard-pilot-v1', tasks=planned, python=sys.version,
                    source_sha256=source, references=provenance,
                    config=vars(exp.config(planned[0])), trace_dt=exp.base.FINE_DT,
                    criterion='defer iff max(prefix overrun, deferred residual)+1e-9 < '
                              'max(prefix overrun, streamed residual); ties stream',
                    controls='original Full; Full with suffix_mode=False; p1/early/timing',
                    limits='EDF-aware planner/FCFS execution retained; no persistent-queue forecast; '
                           '0.25s control grid not converged; exploratory post-diagnosis pilot')
    identity = exp.digest(manifest)
    directory = exp.ROOT/'sim/results/suffix_guard_pilot_v1'/identity
    print(f'36 matched runs: 12 frozen references + 24 new. Output: {directory}', flush=True)
    if not args.execute:
        print('DRY RUN: no simulations or files created')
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
            row = dict(old[name])
            row.update(task=task, manifest_sha256=identity, original_task=old[name]['task'],
                       origin=dict(kind='reference', **provenance[name]))
            validate_row(row, task, identity)
            exp.publish(path, json.dumps(row, sort_keys=True, allow_nan=False)+'\n')
            rows.append(row)
            print('reference '+name, flush=True)
        else:
            pending.append(task)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        # Finish the newly requested 128/12GB condition before the high-contention check.
        for users in (128, 192):
            batches = {}
            for task in pending:
                if task['users'] == users:
                    batches.setdefault(task['seed'], []).append(task)
            futures = [pool.submit(run_batch, b, directory, identity) for b in batches.values()]
            for f in as_completed(futures):
                rows.extend(json.loads(Path(path).read_text()) for path in f.result())
                print(f'Collected {len(rows)}/36 runs', flush=True)
    exp.validate(rows, planned)
    for row in rows:
        validate_row(row, row['task'], identity)
        # Previously collected 128/6GB shares exogenous mobility with 128/12GB.
        if row['task']['users'] == 128:
            prior = REFERENCE/'runs'/f"u128_m6000_s{row['task']['seed']}_p1.json"
            if row['trace_sha256'] != json.loads(prior.read_text())['trace_sha256']:
                raise ValueError('128-user input differs from prior density study')
    for item in provenance.values():
        if sha(exp.ROOT/item['path']) != item['sha256']:
            raise ValueError('reference file changed')
    for name, expected in source.items():
        if sha(exp.ROOT/name) != expected:
            raise ValueError('source changed during execution: '+name)
    publish_if_identical(directory/'report.json', report(rows, identity))
    print('Complete: 36 matched runs, shared inputs/invariants checked; original references preserved', flush=True)


if __name__ == '__main__':
    main()
