"""Paired configuration checks / representative runs for unified-v3.

Dry run by default. Immutable source/config addressed results; no legacy resume.
Fine mobility/prediction trace sampled by all control grids, with reset flags
carried over skipped samples. This tests control-grid sensitivity, not just the
resource integrator. Scheduling is FCFS/shared for ALL four policy planners.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import pickle
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'sim'))
from coordination_experiment import digest, publish
from coordination_policies import make_policy
from metrics import percentile
from run import build_parser, finalize_cfg, build_servers, precompute_trace
from unified_run import run_unified_policy

POLICIES = ('p1', 'early', 'timing', 'full')
FINE_DT = .125


def tasks(stage):
    users, seconds = (32, 120) if stage == 'settings' else (192, 600)
    grids = (.5, .25, .125) if stage == 'settings' else (.25,)
    activations = ('common', 'policy') if stage == 'settings' else ('common',)
    return [dict(stage=stage, users=users, seconds=seconds, seed=seed, dt=dt,
                 activation=activation, policy=p)
            for seed in range(3) for dt in grids for activation in activations for p in POLICIES]


def config(task):
    cfg = finalize_cfg(build_parser().parse_args([
        '--resource-engine', 'unified-v3', '--conversation-clock', 'closed-loop',
        '--memory-mode', 'migration-reserved', '--users', str(task['users']),
        '--dt', str(task['dt']), '--steps', str(round(task['seconds']/task['dt'])),
        '--unified-activation', task['activation'], '--unified-gpu-order', 'fcfs']))
    cfg.seed = task['seed']
    cfg.min_context, cfg.max_context = 2000., 8000.
    return cfg


def sample_trace(fine, dt):
    stride = round(dt/FINE_DT)
    if stride < 1 or abs(stride*FINE_DT-dt) > 1e-9:
        raise ValueError('control dt must be an integer multiple of fine trace dt')
    out = []
    for i in range(0, len(fine), stride):
        snap, preds = fine[i]
        rows = []
        for uid, original in enumerate(snap):
            row = list(original)
            row[5] = any(fine[j][0][uid][5] for j in range(max(0, i-stride+1), i+1))
            rows.append(tuple(row))
        out.append((rows, preds))
    return out


def diagnostics(audit, summary, task):
    dt, end = task['dt'], task['seconds']
    ledger = audit['ledger']
    gpu_excess = max((x['gpu_tokens']-x['gpu_capacity'] for x in ledger), default=0)
    link_excess = max((x['sent_mb']-x['link_capacity'] for x in ledger), default=0)
    wait_error = abs(summary['observed_wait_s']-summary['completed_wait_s']-summary['censored_wait_s'])
    traffic_error = abs(summary['transfer_mb']-sum(x['sent_mb'] for x in ledger))
    if max(gpu_excess, link_excess, wait_error, traffic_error) > 1e-6:
        raise AssertionError('resource/wait/traffic invariant failed')
    if summary['memory_violations'] or summary['memory_after_cleanup_reserved_mb']:
        raise AssertionError('memory invariant/cleanup failed')
    streaks, last, episodes = {}, {}, []
    for ev in audit['memory'].events:
        if ev['event'] != 'defer':
            continue
        owner, t = tuple(ev['owner']), ev['t']
        if owner not in last or t-last[owner] > dt+1e-7:
            if owner in streaks:
                episodes.append(streaks[owner])
            streaks[owner] = 0.
        streaks[owner] += dt
        last[owner] = t
    episodes.extend(streaks.values())
    ages = [max(0, end-j.release) for j in audit['pending'] if not j.background]
    return dict(max_gpu_excess=max(0, gpu_excess), max_link_excess=max(0, link_excess),
                wait_error=wait_error, traffic_error=traffic_error,
                memory_block_max_s=max(episodes, default=0), memory_block_p99_s=percentile(episodes, 99),
                memory_block_episodes_ge10s=sum(x >= 10-1e-7 for x in episodes),
                pending_move_max_age_s=max(ages, default=0),
                pending_moves_ge10s=sum(x >= 10-1e-7 for x in ages),
                observed_wait_per_user_s=summary['observed_wait_s']/task['users'],
                observed_wait_fraction=summary['observed_wait_s']/(task['users']*end))


def sources():
    paths = sorted((ROOT/'sim').glob('*.py')) + [Path(__file__).resolve()]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=('settings', 'representative'), default='settings')
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    planned = tasks(args.stage)
    manifest = dict(schema='unified-experiment-v1', stage=args.stage, tasks=planned,
                    source_sha256=sources(), python=sys.version,
                    base_config=vars(config(planned[0])),
                    trace_dt=FINE_DT, policies=POLICIES, early_seconds=1., timing_gap=.5,
                    GPU='FCFS shared for all; planner full keeps its EDF-aware prediction',
                    memory='destination migration workspace 6000 MB/target; not total VRAM',
                    workload='fixed 128 output tokens, fixed 4s think, closed-loop; no empirical workload',
                    thresholds=dict(long_memory_block_s=10, sensitivity_relative_change=.2),
                    purpose='settings gate / exploratory representative comparison, not final paper claim')
    directory = ROOT/'sim/results/unified_experiment_v1'/args.stage/digest(manifest)
    print(f"{args.stage}: {len(planned)} runs; directory={directory}", flush=True)
    if not args.execute:
        print('DRY RUN: no trace, simulation, or output files created')
        return
    publish(directory/'manifest.json', json.dumps(manifest, indent=2, sort_keys=True)+'\n')
    cache, rows = {}, []
    for index, task in enumerate(planned, 1):
        cfg = config(task)
        name = f"s{cfg.seed}_dt{cfg.dt}_{task['activation']}_{task['policy']}"
        path = directory/'runs'/(name+'.json')
        if path.exists() and args.resume:
            row = json.loads(path.read_text())
            if row['task'] != task or row['manifest_sha256'] != digest(manifest):
                raise ValueError('resume identity mismatch')
            rows.append(row)
            print(f'[{index}/{len(planned)}] reuse {name}', flush=True)
            continue
        if cfg.seed not in cache:
            cache.clear()
            ref = copy.copy(cfg)
            ref.dt, ref.pred_step = FINE_DT, FINE_DT
            ref.steps = round(task['seconds']/FINE_DT)
            servers = build_servers(ref, random.Random(cfg.seed+999))
            fine = precompute_trace(ref, servers)
            cache[cfg.seed] = servers, fine
        servers, fine = cache[cfg.seed]
        trace = sample_trace(fine, cfg.dt)
        trace_hash = hashlib.sha256(pickle.dumps(trace, protocol=4)).hexdigest()
        print(f'[{index}/{len(planned)}] start {name}', flush=True)
        started = time.monotonic()
        audit = {}
        result = run_unified_policy(make_policy(task['policy']), cfg, servers, trace, audit)
        diag = diagnostics(audit, result, task)
        row = dict(task=task, config=vars(cfg), manifest_sha256=digest(manifest),
                   trace_sha256=trace_hash, summary=result, diagnostics=diag,
                   elapsed_s=time.monotonic()-started)
        publish(path, json.dumps(row, indent=2, sort_keys=True)+'\n')
        rows.append(row)
        print(f"  SIT={result['sit_mean_s']:.4f} p99={result['sit_p99_s']:.4f}; "
              f"responses={result['responses_completed']}; memory-block-max={diag['memory_block_max_s']:.2f}s; "
              f"elapsed={row['elapsed_s']:.1f}s", flush=True)
    groups = {}
    for row in rows:
        t = row['task']
        groups.setdefault((t['dt'], t['activation'], t['policy']), []).append(row)
    means = []
    for (dt, activation, policy), group in groups.items():
        means.append(dict(dt=dt, activation=activation, policy=policy, seeds=len(group),
                          summary={k: statistics.mean(r['summary'][k] for r in group)
                                   for k in group[0]['summary']},
                          diagnostics={k: statistics.mean(r['diagnostics'][k] for r in group)
                                       for k in group[0]['diagnostics']}))
    report = dict(manifest_sha256=digest(manifest), runs=len(rows), seed_means=means,
                  caution='p99 entries are means of per-seed percentiles, not pooled p99')
    publish(directory/'report.json', json.dumps(report, indent=2, sort_keys=True)+'\n')
    print(f'Complete: {directory}/report.json', flush=True)


if __name__ == '__main__':
    main()
