"""Read-only planner instrumentation, then paired memory / population sweeps.

No policy or execution-rule changes. Dry-run by default. Results are diagnostic:
the inherited 0.25 s control grid has not passed a convergence study.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import hashlib
import json
from pathlib import Path
import pickle
import random
import statistics
import sys
import time
from unittest.mock import patch

import unified_experiment as base
from coordination_experiment import digest, publish
from coordination_policies import make_policy
from environment import nearest_server_at
from unified_resources import ResourceEngine, EPS
import unified_run

ROOT = base.ROOT
TRACE_CACHE = {}


def tasks():
    # Fix population sweep memory BEFORE observing memory-sweep results.
    conditions = [('audit', 192, 6000)]
    conditions += [('memory', 192, m) for m in (12000, 24000)]
    conditions += [('users', u, 6000) for u in (64, 128, 256)]
    return [dict(stage=stage, users=u, memory_mb=m, seconds=600, seed=s,
                 dt=.25, activation='common', policy=p)
            for stage, u, m in conditions for s in range(3) for p in base.POLICIES]


def config(task):
    cfg = base.config(task)
    cfg.vram_mb = task['memory_mb']
    return cfg


def stats(values):
    return dict(n=len(values), mean=statistics.mean(values) if values else None,
                p99=base.percentile(values, 99) if values else None,
                max=max(values) if values else None)


class Observer:
    """Wrap original methods without changing their arguments or return values."""
    def __init__(self, policy):
        self.policy = policy
        self.engine = None
        self.latest = {}
        self.triggers = {}
        self.records = {}
        self.planning = Counter()

    def install(self):
        policy = self.policy
        if hasattr(policy, '_plan_target'):
            original_plan = policy._plan_target

            def plan(srv, cands, active, kept, t, dt, params):
                jobs = list(self.engine.jobs.values())
                here = [j for j in jobs if j.target == srv.id]
                recovery = [j for j in here if not j.background and
                            (j.gpu_remaining > EPS or j.link_remaining > EPS)]
                pending = [j for j in here if j.background and not j.admitted]
                self.planning['calls'] += 1
                self.planning['calls_with_recovery_work'] += bool(recovery)
                # Admission flags describe preceding service, not future admission.
                self.planning['calls_with_previously_unadmitted_prep'] += bool(pending)
                new, fired = original_plan(srv, cands, active, kept, t, dt, params)
                for u, _ in cands:
                    if u.id in new:
                        self.latest[(u.id, u.session)] = dict(new[u.id], created_t=t)
                return new, fired

            policy._plan_target = plan
        original_trigger = policy._trigger

        def trigger(user, target, t, deadline, stream_suffix=True, planned=None):
            pl = self.latest.get((user.id, user.session))
            original_trigger(user, target, t, deadline, stream_suffix, planned)
            p = user.prep
            if p is not None:
                key = ('prep', user.id, user.session, p.epoch, p.target)
                matching = pl and pl['target'] == target and planned is not None and abs(pl['start']-planned) < 1e-7
                self.triggers[key] = dict(trigger_t=t, planned_start=planned,
                                          trigger_deadline=deadline, stream_suffix=stream_suffix,
                                          plan=dict(pl) if matching else None)

        policy._trigger = trigger

    def engine_class(self):
        observer = self

        class ObservedEngine(ResourceEngine):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                observer.engine = self

            def add(self, job):
                super().add(job)
                observer.records[job.key] = dict(
                    key=list(job.key), kind=job.kind, target=job.target, release=job.release,
                    first_service_interval=None, memory_block_s=0., gpu_stall_s=0.,
                    gpu_capacity_deficit_tokens=0., link_capacity_deficit_mb=0.,
                    prefix_done_t=None, outcome='pending', **observer.triggers.get(job.key, {}))

            def cancel(self, key):
                j = super().cancel(key)
                if j is not None:
                    observer.records[key]['outcome'] = 'removed-or-promoted'
                return j

            def advance(self, t, dt):
                before = [(j, j.gpu_remaining, j.link_remaining, j.gpu_done, j.link_done)
                          for j in self.jobs.values()]
                result = super().advance(t, dt)
                for j, gpu, link, gd, ld in before:
                    r = observer.records[j.key]
                    if not j.admitted:
                        r['memory_block_s'] += dt
                    else:
                        dg, dl = j.gpu_done-gd, j.link_done-ld
                        if dg+dl > EPS and r['first_service_interval'] is None:
                            r['first_service_interval'] = t
                        if gpu > EPS and dg <= EPS:
                            r['gpu_stall_s'] += dt
                        srv = self.servers[j.target]
                        r['gpu_capacity_deficit_tokens'] += max(0., min(gpu, srv.prefill_speed*dt)-dg)
                        r['link_capacity_deficit_mb'] += max(0., min(link, srv.backhaul_bw*dt)-dl)
                    r['prefix_done_t'] = j.prefix_done_t
                    if j.finished_t is not None:
                        r['outcome'] = 'completed'
                return result

        return ObservedEngine

    def summary(self, audit):
        records = list(self.records.values())
        errors, offsets = [], []
        for r in records:
            pl = r.get('plan')
            if pl and r['prefix_done_t'] is not None:
                errors.append(r['prefix_done_t']-(pl['start']+pl['dur']))
            if r.get('planned_start') is not None:
                offsets.append(r['trigger_t']-r['planned_start'])
        by_kind = {}
        for kind in ('prep', 'recovery', 'boundary', 'settle'):
            rows = [r for r in records if r['kind'] == kind]
            by_kind[kind] = dict(jobs=len(rows), **{
                key: sum(r[key] for r in rows) for key in
                ('memory_block_s', 'gpu_stall_s', 'gpu_capacity_deficit_tokens', 'link_capacity_deficit_mb')})
        ledger = audit['ledger']
        return dict(planning=dict(self.planning), job_totals=by_kind,
                    completed_prefix_prediction_error_s=stats(errors),
                    trigger_minus_planned_start_s=stats(offsets),
                    prep_jobs=sum(r['kind'] == 'prep' for r in records),
                    prep_jobs_with_plan=sum(bool(r.get('plan')) for r in records),
                    gpu_utilization=sum(r['gpu_tokens'] for r in ledger)/sum(r['gpu_capacity'] for r in ledger),
                    link_utilization=sum(r['sent_mb'] for r in ledger)/sum(r['link_capacity'] for r in ledger))


def trace_bursts(trace, servers):
    """Exogenous target-crossing counts, excluding respawns; fixed 0.25s bins."""
    previous, counts = {}, []
    for rows, _ in trace:
        batch = Counter()
        for uid, row in enumerate(rows):
            dst = nearest_server_at(row[0], row[1], servers).id
            if uid in previous and not row[5] and previous[uid] != dst:
                batch[dst] += 1
            previous[uid] = dst
        counts.extend(batch.values())
    return dict(nonempty_target_bins=len(counts), handovers=sum(counts),
                max_same_target_crossings=max(counts, default=0),
                bins_above_four=sum(n > 4 for n in counts), nonempty_bin_counts=stats(counts))


def run_task(task):
    cfg = config(task)
    key = (cfg.users, cfg.seed, task['seconds'])
    servers = base.build_servers(cfg, random.Random(cfg.seed+999))
    if key not in TRACE_CACHE:
        TRACE_CACHE.clear()
        ref = copy.copy(cfg)
        ref.dt = ref.pred_step = base.FINE_DT
        ref.steps = round(task['seconds']/base.FINE_DT)
        fine = base.precompute_trace(ref, servers)
        TRACE_CACHE[key] = base.sample_trace(fine, cfg.dt)
    trace = TRACE_CACHE[key]
    trace_hash = hashlib.sha256(pickle.dumps(trace, protocol=4)).hexdigest()
    p = make_policy(task['policy'])
    observer = Observer(p)
    observer.install()
    audit = {}
    started = time.monotonic()
    with patch.object(unified_run, 'ResourceEngine', observer.engine_class()):
        result = unified_run.run_unified_policy(p, cfg, servers, trace, audit)
    return dict(task=task, config=vars(cfg), trace_sha256=trace_hash, summary=result,
                diagnostics=base.diagnostics(audit, result, task),
                observer=observer.summary(audit), trace_bursts=trace_bursts(trace, servers),
                job_records=list(observer.records.values()), elapsed_s=time.monotonic()-started)


def name(task):
    return f"u{task['users']}_m{task['memory_mb']}_s{task['seed']}_{task['policy']}"


def validate(rows, planned):
    if len(rows) != len(planned) or {name(r['task']) for r in rows} != {name(t) for t in planned}:
        raise AssertionError('missing / duplicate tasks')
    shared = {}
    for row in rows:
        t = row['task']
        key = (t['users'], t['seed'])
        h = row['trace_sha256']
        if shared.setdefault(key, h) != h:
            raise AssertionError('policies/memory levels did not share inputs')
        cfg = row['config']
        if cfg['vram_mb'] != t['memory_mb'] or cfg['unified_gpu_order'] != 'fcfs':
            raise AssertionError('configuration mismatch')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--workers', type=int, choices=(1, 2), default=2)
    args = ap.parse_args()
    planned = tasks()
    sources = base.sources()
    sources[str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest = dict(schema='coordination-diagnosis-v1', tasks=planned, source_sha256=sources,
                    python=sys.version, config=vars(config(planned[0])), trace_dt=base.FINE_DT,
                    order=['audit', 'memory', 'users'], users_sweep_memory_mb=6000,
                    rules='unchanged policies; all actual FCFS/shared; full planner EDF-aware',
                    scope='destination migration workspace only, decimal MB; exploratory, not converged',
                    observer='prefix errors completed-only; stalls job-seconds, not SIT decomposition; '
                             'deficits relative to isolated interval capacity; service start grid-bounded')
    identity = digest(manifest)
    directory = ROOT/'sim/results/coordination_diagnosis_v1'/identity
    print(f'72 unique runs; audit 12 -> memory 24 -> users 36; output={directory}', flush=True)
    if not args.execute:
        print('DRY RUN: no simulations or files created')
        return
    publish(directory/'manifest.json', json.dumps(manifest, indent=2, sort_keys=True)+'\n')
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for stage in ('audit', 'memory', 'users'):
            stage_tasks = [t for t in planned if t['stage'] == stage]
            futures = {}
            print(f'Stage {stage}: {len(stage_tasks)} runs', flush=True)
            for task in stage_tasks:
                path = directory/'runs'/(name(task)+'.json')
                if args.resume and path.exists():
                    row = json.loads(path.read_text())
                    if row['manifest_sha256'] != identity or row['task'] != task:
                        raise ValueError('resume mismatch')
                    rows.append(row)
                    print('reuse '+name(task), flush=True)
                else:
                    futures[pool.submit(run_task, task)] = task
            for future in as_completed(futures):
                row = future.result()
                row['manifest_sha256'] = identity
                task = row['task']
                publish(directory/'runs'/(name(task)+'.json'), json.dumps(row, sort_keys=True)+'\n')
                rows.append(row)
                s = row['summary']
                print(f"[{len(rows)}/72] {name(task)} SIT={s['sit_mean_s']:.3f} "
                      f"p99={s['sit_p99_s']:.3f} responses={s['responses_completed']} "
                      f"elapsed={row['elapsed_s']:.1f}s", flush=True)
            validate(rows, [t for t in planned if t['stage'] in ('audit', 'memory', 'users')[:('audit', 'memory', 'users').index(stage)+1]])
            print(f'Stage {stage} complete, shared inputs / capacity checks passed', flush=True)
    validate(rows, planned)
    groups = {}
    for r in rows:
        t = r['task']
        groups.setdefault((t['users'], t['memory_mb'], t['policy']), []).append(r)
    report = []
    for (u, m, p), group in sorted(groups.items()):
        report.append(dict(users=u, memory_mb=m, policy=p, seeds=len(group),
                           summary={k: statistics.mean(r['summary'][k] for r in group) for k in group[0]['summary']},
                           diagnostics={k: statistics.mean(r['diagnostics'][k] for r in group) for k in group[0]['diagnostics']}))
    publish(directory/'report.json', json.dumps(dict(manifest_sha256=identity, runs=len(rows),
            seed_means=report, caution='p99 is mean of per-seed percentiles; completed-event SIT conditional'),
            indent=2, sort_keys=True)+'\n')
    print(f'Complete: {directory}/report.json', flush=True)


if __name__ == '__main__':
    main()
