"""Prepare/run 30 paired five-policy checks with frozen Qwen3-32B costs.

Dry-run default. One burst + common drain horizon, not repeated 60s resets.
Completed records resume automatically; pending moves are retained as censored
observations, NOT zero waits or a passed completion gate. No final-paper claim.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import pickle
import statistics
import sys
import threading
import time

import burst_experiment as base
from burst_policy_comparison import group_metrics, csv_text
from external_model_profiles import make_policy, validate_main_config, POLICIES
from unified_run import run_unified_policy

ROOT = base.ROOT
SEEDS = (8201, 8202, 8203)
MEMORY_MB = 8192.
LABELS = {'reactive': 'ReactiveHybrid (ctHO approximation)',
    'edgeflow-approx': 'EdgeFlow-approx (fixed target, GQA -> direct KV)',
    'pallas': 'Pallas-aligned approximation',
    'symphony-inspired': 'SYMPHONY-inspired (remote source KV, full restore)',
    'full': 'Full: queue-aware recovery split + CPU optimization (NOT replan)'}


def tasks(seconds=900, dt=.0625):
    if (type(seconds) is not int or seconds < 30 or seconds > 3600
            or dt not in (.125, .0625, .03125)):
        raise ValueError('integer seconds in [30,3600] and supported dt required')
    return [dict(stage='external-pilot', cohort=n, spread=1., background=2,
                 slots=8, seed=s, policy=p, dt=dt, episodes=1, seconds=seconds)
            for n in (8,16) for s in SEEDS for p in POLICIES]


def config(task):
    cfg = base.config(task)
    cfg.vram_mb = MEMORY_MB  # absolute budget, never fitted to cohort size
    if cfg.model != 'qwen32b' or cfg.users != task['cohort']+2 or task['episodes'] != 1:
        raise ValueError('pilot requires Qwen3-32B, one burst and 2 prior recoveries')
    validate_main_config(cfg)
    return cfg


def groups(events, cohort):
    result = group_metrics(events, cohort, 1)
    for group in result.values():
        # Completion may be after 60s: do NOT bin maxima by completion minute.
        # Exactly ONE episode; max_s covers every observed completion.
        for key in ('episode_max_mean_s', 'episodes_with_completion', 'p99_s'):
            group.pop(key)
    return result


def make_manifest(planned):
    paths = sorted((ROOT/'sim').glob('*.py')) + [Path(__file__).resolve()]
    paths += [ROOT/'scripts'/name for name in (
        'burst_experiment.py', 'burst_policy_comparison.py', 'unified_experiment.py',
        'resume_coordination_diagnosis.py', 'coordination_diagnosis.py')]
    return dict(schema='external-policy-pilot-v1', tasks=planned, labels=LABELS,
        sources={str(p.relative_to(ROOT)):base.sha(p) for p in paths}, python=sys.version,
        cost_contract=validate_main_config(config(planned[0])),
        scenario='one same-target burst within 1s at t=20..21; 2 prior recoveries at 14/14.25s; no resets',
        pairing='identical input per cohort/seed across 5 policies; 8 and 16 are not nested samples',
        scope='preflight only; fitted simulator timings, NOT original systems or physical calibration',
        completion_gate='all expected moves complete, zero cancelled/pending, resource checks pass',
        censoring='incomplete runs saved and reported; completed-event means alone cannot establish superiority',
        metrics='cohort/background/all completed-event mean and maximum; no p99 claim with small samples',
        limitations='perfect constant-velocity hints; no resident decode GPU contention; '
                    '900s horizon and dt=.0625 not a convergence result',
        resume='whole completed run only; selection excluded from identity; never overwrite artifacts')


def source_check(manifest):
    for name, expected in manifest['sources'].items():
        if base.sha(ROOT/name) != expected:
            raise ValueError('source changed: '+name+'; stop and use a new experiment identity')


def run_task(task):
    cfg = config(task)
    before = base.digest(vars(cfg))
    servers, trace, scenario = base.scenario(task, cfg)
    trace_hash = hashlib.sha256(pickle.dumps(trace, protocol=4)).hexdigest()
    policy, audit = make_policy(task['policy'], cfg), {}
    started = time.monotonic()
    summary = run_unified_policy(policy, cfg, servers, trace, audit)
    if (before != base.digest(vars(cfg)) or trace_hash !=
            hashlib.sha256(pickle.dumps(trace, protocol=4)).hexdigest()):
        raise AssertionError('policy mutated paired configuration/trace')
    diagnostics = base.diagnostics(audit, summary, dict(task, users=cfg.users))
    if task['policy'] == 'edgeflow-approx':
        if any(r['partition'] != 0 or r['source_activation_mb'] != 0 for r in policy.records):
            raise AssertionError('main GQA profile used synthetic activation path')
    if task['policy'] == 'symphony-inspired':
        if not math.isclose(summary['symphony_fetched_mb'], summary['unified_sent_mb'], abs_tol=1e-6):
            raise AssertionError('source fetch/reload escaped shared link ledger')
    return dict(task=task, config=vars(cfg), cost_contract=validate_main_config(cfg),
        policy_name=policy.name, trace_sha256=trace_hash, scenario=scenario,
        summary=summary, diagnostics=diagnostics, groups=groups(audit['events'], task['cohort']),
        events=audit['events'], ledger=audit['ledger'], memory_events=audit['memory'].events,
        external_events=audit.get('external_events', []),
        forecast_records=getattr(policy, 'forecast_records', []),
        elapsed_s=time.monotonic()-started)


def validate(rows, planned, identity):
    if len(rows) != len(planned) or sorted(base.name(r['task']) for r in rows) != sorted(base.name(t) for t in planned):
        raise ValueError('missing or duplicate run records')
    expected_tasks = {base.name(t):t for t in planned}
    paired = {}
    for row in rows:
        t = row['task']; s = row['summary']; d = row['diagnostics']
        if t != expected_tasks[base.name(t)] or row['manifest_sha256'] != identity:
            raise ValueError('task/manifest identity mismatch')
        if row['config'] != vars(config(t)) or row['cost_contract'] != validate_main_config(config(t)):
            raise ValueError('configuration/cost contract mismatch')
        if row['groups'] != groups(row['events'], t['cohort']):
            raise ValueError('stored group metrics differ from raw events')
        for label, expected in (('cohort',t['cohort']), ('background',2)):
            if row['groups'][label]['arrivals'] != expected:
                raise ValueError('unexpected one-burst arrival count')
        g = row['groups']['all']
        if (g['completed'],g['cancelled'],g['pending']) != tuple(s['unified_'+k+'_moves'] for k in ('completed','cancelled','pending')):
            raise ValueError('summary/event completion accounting differs')
        errors = [d[k] for k in ('max_gpu_excess','max_link_excess','traffic_error','wait_error')]
        errors += [abs(s['observed_wait_s']-s['completed_wait_s']-s['censored_wait_s']),
                   abs(s['transfer_mb']-sum(x['sent_mb'] for x in row['ledger']))]
        errors += [max(0., x[a]-x[b]) for x in row['ledger']
                   for a,b in (('sent_mb','link_capacity'),('gpu_tokens','gpu_capacity'))]
        if any(not math.isfinite(e) or e > 1e-6 for e in errors):
            raise ValueError('resource/wait/traffic ledger violation')
        if s['memory_violations'] or s['memory_after_cleanup_reserved_mb']:
            raise ValueError('memory invariant/cleanup failed')
        key = t['cohort'],t['seed']
        if paired.setdefault(key,row['trace_sha256']) != row['trace_sha256']:
            raise ValueError('unpaired policy inputs')


def seal(row, identity):
    result = dict(row, manifest_sha256=identity)
    result['record_sha256'] = base.digest(result)
    return result


def load_record(path, task, identity):
    row = json.loads(path.read_text())
    content = {k:v for k,v in row.items() if k != 'record_sha256'}
    if base.digest(content) != row.get('record_sha256'):
        raise ValueError('saved record checksum mismatch: '+str(path))
    validate([row],[task],identity)
    return row


def gate(row):
    g = row['groups']['all']
    return g['completed'] == g['arrivals'] and g['cancelled'] == g['pending'] == 0


def summary_table(rows):
    buckets = {}
    for r in rows:
        buckets.setdefault((r['task']['cohort'],r['task']['policy']),[]).append(r)
    result = []
    for (n,p), rs in sorted(buckets.items()):
        out = dict(cohort_users=n, background_users=2, total_users=n+2, memory_model_mb=MEMORY_MB,
                   policy=p, label=LABELS[p], seeds=len(rs), all_moves_completed=all(map(gate,rs)))
        for label in ('cohort','background','all'):
            for key in ('mean_s','max_s'):
                xs = [r['groups'][label][key] for r in rs]
                out[label+'_'+key[:-2]+'_seed_mean_s'] = statistics.mean(xs) if all(x is not None for x in xs) else None
            xs = [r['groups'][label]['max_s'] for r in rs if r['groups'][label]['max_s'] is not None]
            out[label+'_max_observed_s'] = max(xs,default=None)
            for key in ('arrivals','completed','cancelled','pending'):
                out[label+'_'+key+'_total'] = sum(r['groups'][label][key] for r in rs)
        for key in ('observed_wait_s','completed_wait_s','censored_wait_s','transfer_mb',
                    'memory_defer_attempts','memory_peak_reserved_target_mb','memory_peak_actual_target_mb',
                    'memory_violations','unified_censored_move_age_s'):
            out[key+'_seed_mean'] = statistics.mean(r['summary'][key] for r in rs)
        result.append(out)
    return result


def publish_reports(directory, rows, planned, identity):
    for cohorts in ((8,),(16,),(8,16)):
        subset = [r for r in rows if r['task']['cohort'] in cohorts]
        expected = [t for t in planned if t['cohort'] in cohorts]
        if len(subset) != len(expected):
            continue
        validate(subset,expected,identity)
        table = summary_table(subset)
        stem = 'users_all' if len(cohorts)==2 else 'users_'+str(cohorts[0])
        report = dict(manifest_sha256=identity, execution_complete=True, runs=len(subset),
            completion_gate_passed=all(map(gate,subset)), performance_claim_validated=False,
            rows=table, caution='completed-event means/maxima only; inspect cancellation/pending/censored waits')
        base.publish_if_identical(directory/'reports'/(stem+'.json'),report)
        path = directory/'reports'/(stem+'.csv'); content = csv_text(table)
        if path.exists():
            if path.read_text() != content:
                raise ValueError('existing report differs: '+str(path))
        else:
            base.publish(path,content)
        print('Report: '+str(path),flush=True)


@contextmanager
def heartbeat(name):
    stopped = threading.Event(); start = time.monotonic()
    def report():
        while not stopped.wait(30):
            print(f'  running {name}; elapsed={time.monotonic()-start:.0f}s (wall clock)',flush=True)
    thread = threading.Thread(target=report,daemon=True); thread.start()
    try:
        yield
    finally:
        stopped.set(); thread.join()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--users',choices=('8','16','all'),default='all')
    ap.add_argument('--seconds',type=int,default=900,help='common simulated horizon, not wall-clock runtime')
    ap.add_argument('--dt',type=float,choices=(.125,.0625,.03125),default=.0625)
    ap.add_argument('--execute',action='store_true')
    ap.add_argument('--resume',action='store_true',help='optional: matching completed runs are always resumed')
    args = ap.parse_args(argv)
    try:
        planned = tasks(args.seconds,args.dt)
    except ValueError as error:
        ap.error(str(error))
    selected = [t for t in planned if args.users=='all' or t['cohort']==int(args.users)]
    manifest = make_manifest(planned); identity = base.digest(manifest)
    directory = ROOT/'sim/results/external_policy_pilot_v1'/identity
    print(f'{len(selected)}/{len(planned)} runs; Qwen3-32B; memory=8192 model MB; '
          f'cohort={args.users} + 2 prior recoveries; seeds={SEEDS}; dt={args.dt}; horizon={args.seconds}s',flush=True)
    print('ONE burst, no session resets; main model profile, NOT synthetic smoke costs.',flush=True)
    for p in POLICIES: print('  '+p+' -> '+LABELS[p])
    print('Results: '+str(directory),flush=True)
    if not args.execute:
        print('DRY RUN: no trace, simulation or result files created. Add --execute to run.')
        return
    source_check(manifest)
    base.publish_if_identical(directory/'manifest.json',manifest)
    # Snapshot the exact source text; no changes to historical result folders.
    for name in manifest['sources']:
        target = directory/'source_snapshots'/name
        if target.exists():
            if base.sha(target) != manifest['sources'][name]:
                raise ValueError('source snapshot mismatch: '+name)
        else:
            base.publish(target,(ROOT/name).read_text())
    rows = []
    for t in planned:
        path = directory/'runs'/(base.name(t)+'.json')
        if path.exists():
            rows.append(load_record(path,t,identity))
    validate(rows,[r['task'] for r in rows],identity)
    saved = {base.name(r['task']) for r in rows}
    for index,t in enumerate(selected,1):
        name = base.name(t)
        if name in saved:
            print(f'[{index}/{len(selected)}] reuse '+name,flush=True)
            continue
        source_check(manifest)
        print(f'[{index}/{len(selected)}] start '+name,flush=True)
        with heartbeat(name):
            row = seal(run_task(t),identity)
        validate(rows+[row],[r['task'] for r in rows]+[t],identity)
        source_check(manifest)
        base.publish_if_identical(directory/'runs'/(name+'.json'),row)
        rows.append(row)
        c = row['groups']['cohort']; b = row['groups']['background']
        print(f"  saved cohort={c['completed']}/{c['arrivals']} background={b['completed']}/{b['arrivals']} "
              f"mean={c['mean_s']} max={c['max_s']} completion_gate={'PASS' if gate(row) else 'REVIEW'}",flush=True)
        publish_reports(directory,rows,planned,identity)
    source_check(manifest)
    subset = [r for r in rows if r['task'] in selected]
    validate(subset,selected,identity)
    publish_reports(directory,rows,planned,identity)
    status = 'PASS' if all(map(gate,subset)) else 'REVIEW: unfinished/cancelled moves; inspect report before scaling'
    print(f'Complete: {len(selected)} selected runs validated; completion gate {status}.',flush=True)


if __name__=='__main__':
    main()
