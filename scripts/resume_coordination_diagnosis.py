"""Resume a frozen diagnosis manifest without rewriting any saved artifact.

The original driver's exclusive manifest publish prevents direct --resume.
Keep that source frozen: validate it and call its unchanged run_task instead.
Batch identical user/seed inputs to reuse the original in-process trace cache.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import statistics
import sys
import uuid

import coordination_diagnosis as exp


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(directory):
    manifest = json.loads((directory/'manifest.json').read_text())
    identity = exp.digest(manifest)
    if directory.name != identity or manifest['tasks'] != exp.tasks():
        raise ValueError('manifest identity/task list mismatch')
    if manifest['python'] != sys.version:
        raise ValueError('Python version changed')
    for name, expected in manifest['source_sha256'].items():
        if sha(exp.ROOT/name) != expected:
            raise ValueError('frozen source changed: '+name)
    planned = {exp.name(t): t for t in manifest['tasks']}
    rows, hashes = [], {'manifest.json': sha(directory/'manifest.json')}
    for path in sorted((directory/'runs').glob('*.json')):
        row = json.loads(path.read_text())
        task = planned.get(path.stem)
        if task is None or row['task'] != task or row['manifest_sha256'] != identity:
            raise ValueError('saved task identity mismatch: '+path.name)
        if row['config'] != vars(exp.config(task)):
            raise ValueError('saved configuration changed: '+path.name)
        s, d = row['summary'], row['diagnostics']
        if s['memory_violations'] or s['memory_after_cleanup_reserved_mb'] or max(
                d[k] for k in ('max_gpu_excess', 'max_link_excess', 'wait_error', 'traffic_error')) > 1e-6:
            raise ValueError('saved invariants failed: '+path.name)
        rows.append(row)
        hashes[str(path.relative_to(directory))] = sha(path)
    exp.validate(rows, [r['task'] for r in rows])
    return manifest, rows, hashes


def run_batch(tasks, directory, identity):
    paths = []
    for task in tasks:
        print('start '+exp.name(task)+' (shared input generation may take several minutes)', flush=True)
        row = exp.run_task(task)
        row['manifest_sha256'] = identity
        path = directory/'runs'/(exp.name(task)+'.json')
        exp.publish(path, json.dumps(row, sort_keys=True)+'\n')
        paths.append(str(path))
        s = row['summary']
        print(f"saved {exp.name(task)} SIT={s['sit_mean_s']:.3f} p99={s['sit_p99_s']:.3f} "
              f"responses={s['responses_completed']}; run={row['elapsed_s']:.1f}s", flush=True)
    return paths


def report(rows, identity):
    groups = {}
    for r in rows:
        t = r['task']
        groups.setdefault((t['users'], t['memory_mb'], t['policy']), []).append(r)
    means = []
    for (u, m, p), group in sorted(groups.items()):
        means.append(dict(users=u, memory_mb=m, policy=p, seeds=len(group),
                          summary={k: statistics.mean(r['summary'][k] for r in group)
                                   for k in group[0]['summary']},
                          diagnostics={k: statistics.mean(r['diagnostics'][k] for r in group)
                                       for k in group[0]['diagnostics']}))
    return dict(manifest_sha256=identity, runs=len(rows), seed_means=means,
                caution='p99 is mean of per-seed percentiles; completed-event SIT conditional')


def publish_if_identical(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError('existing artifact differs: '+str(path))
    else:
        exp.publish(path, json.dumps(value, indent=2, sort_keys=True)+'\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory', type=Path)
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--workers', type=int, choices=(1, 2), default=2)
    args = ap.parse_args()
    directory = args.directory.resolve()
    manifest, rows, original = inspect(directory)
    identity = exp.digest(manifest)
    saved = {exp.name(r['task']) for r in rows}
    pending = [t for t in manifest['tasks'] if exp.name(t) not in saved]
    print(f'Validated {len(saved)}/72 saved runs; {len(pending)} pending; original files preserved', flush=True)
    if not args.execute:
        print('DRY RUN: validated only, no writes/simulations')
        return
    receipt = dict(manifest_sha256=identity, original_sha256=original,
                   resume_driver_sha256=sha(Path(__file__)), pending=pending,
                   batching='unchanged run_task; same user/seed within stage reuses original cache')
    exp.publish(directory/'resumes'/(uuid.uuid4().hex+'.json'), json.dumps(receipt, indent=2, sort_keys=True)+'\n')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for stage in ('audit', 'memory', 'users'):
            batches = {}
            for task in pending:
                if task['stage'] == stage:
                    batches.setdefault((task['users'], task['seed']), []).append(task)
            print(f'Stage {stage}: {sum(map(len, batches.values()))} pending runs', flush=True)
            futures = [pool.submit(run_batch, batch, directory, identity) for batch in batches.values()]
            for f in as_completed(futures):
                for path in f.result():
                    rows.append(json.loads(Path(path).read_text()))
                print(f'Validated batch finished; collected {len(rows)}/72 runs', flush=True)
            expected = [t for t in manifest['tasks'] if t['stage'] in
                        ('audit', 'memory', 'users')[:('audit', 'memory', 'users').index(stage)+1]]
            relevant = [r for r in rows if r['task'] in expected]
            exp.validate(relevant, expected)
            print(f'Stage {stage} complete: paired inputs and budgets checked', flush=True)
    manifest_after, rows_after, _ = inspect(directory)
    exp.validate(rows_after, manifest_after['tasks'])
    for name, expected in original.items():
        if sha(directory/name) != expected:
            raise AssertionError('original artifact changed: '+name)
    publish_if_identical(directory/'report.json', report(rows_after, identity))
    print('Complete: 72/72; all original artifacts byte-identical; '+str(directory/'report.json'), flush=True)


if __name__ == '__main__':
    main()
