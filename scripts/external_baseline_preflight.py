"""HISTORICAL three-policy preflight, NOT the current five-policy driver.

The three-adapter registry is frozen to reproduce the initial audit. For the
implemented five-policy validation use external_baseline_validation.py.
Literature reference functions
below are test oracles, not EdgeFlow/SYMPHONY simulator implementations. Missing
adapters fail closed; they must never silently fall back to another policy.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import pickle
import sys

import burst_experiment as base
from burst_policy_comparison import group_metrics
from coordination_policies import PallasAligned
from policies import ReactiveHybrid
from queue_coordinated import QueueCoordinated
from unified_run import run_unified_policy

ROOT = base.ROOT
POLICIES = ('reactive', 'edgeflow-approx', 'pallas', 'symphony-inspired', 'full')
AVAILABLE = ('reactive', 'pallas', 'full')
BLOCKERS = {
    'edgeflow-approx': [
        'No integrated layer-wise activation-transfer -> projection dependency.',
        'Activation bytes, resulting KV bytes and transient memory need separate accounting.',
        'Model-specific activation availability/size and projection cost are not calibrated.',
    ],
    'symphony-inspired': [
        'No integrated layer-aware cache prefetch/eviction/reload adapter.',
        'No accounted lower-tier backing copies, reads/writes or advisory invalidation.',
        'Current memory admission retains existing reservations; it is not cooperative cache purging.',
    ],
}


def make_policy(name):
    if name == 'reactive':
        return ReactiveHybrid()
    if name == 'pallas':
        return PallasAligned()
    if name == 'full':
        # The accepted Full, NOT coordination_policies.make_policy('full').
        return QueueCoordinated(level='memory')
    if name in BLOCKERS:
        raise NotImplementedError(name + ': ' + '; '.join(BLOCKERS[name]))
    raise ValueError('unknown policy: ' + name)


def pipeline_reference(layers, partition, act_s, projection_s, kv_s):
    """Homogeneous serial-layer oracle for EdgeFlow Fig. 4, in seconds.

    One link, one projection stream, all activations first. Constant costs must
    be supplied explicitly. Does NOT silently turn Eq. (9)'s aggregate lower
    bound into the completion time; dependency/startup time is included.
    This function is NOT the paper's full Algorithm 1/2 reproduction.
    """
    if (not isinstance(layers, int) or isinstance(layers, bool) or layers < 1
            or not isinstance(partition, int) or isinstance(partition, bool)
            or not 0 <= partition <= layers):
        raise ValueError('integer layers >= 1 and 0 <= partition <= layers required')
    if any(not math.isfinite(x) or x < 0 for x in (act_s, projection_s, kv_s)):
        raise ValueError('finite nonnegative costs required')
    network_finish = compute_finish = 0.0
    timeline = []
    for layer in range(partition):
        network_finish += act_s
        start = max(network_finish, compute_finish)
        compute_finish = start + projection_s
        timeline.append(dict(layer=layer, activation_ready_s=network_finish,
                             projection_start_s=start, projection_finish_s=compute_finish))
    network_finish += (layers-partition)*kv_s
    return dict(finish_s=max(network_finish, compute_finish), timeline=timeline)


def purge_order_reference(blocks):
    """Narrow oracle for SYMPHONY §3.4: later layers, then LRU.

    Caller supplies disposable advisory-cache blocks ONLY, not active inference
    state. A free purge is disallowed without a current backing copy. No memory
    manager or performance result is implemented by this ordering helper.
    """
    if any(not b['backing_current'] for b in blocks):
        raise ValueError('free purge requires a current lower-tier copy')
    return sorted(blocks, key=lambda b: (-b['layer'], b['last_use'], b['session']))


def tasks():
    # 12 tiny runs: 2/4 arrivals + 2 prior recoveries, normal/tight workspace.
    return [dict(stage='external-preflight', cohort=n, spread=1., background=2,
                 slots=memory//1024, seed=8101, policy=p, dt=.125,
                 episodes=1, seconds=60)
            for n in (2, 4) for memory in (4096, 8192) for p in AVAILABLE]


def run_case(task):
    cfg = base.config(task)
    servers, trace, episodes = base.scenario(task, cfg)
    before = base.digest(vars(cfg))
    trace_hash = hashlib.sha256(pickle.dumps(trace, protocol=4)).hexdigest()
    policy = make_policy(task['policy'])
    audit = {}
    summary = run_unified_policy(policy, cfg, servers, trace, audit)
    if base.digest(vars(cfg)) != before:
        raise AssertionError('policy changed shared configuration')
    if hashlib.sha256(pickle.dumps(trace, protocol=4)).hexdigest() != trace_hash:
        raise AssertionError('policy mutated the shared trace')
    diag = base.diagnostics(audit, summary, dict(task, users=cfg.users))
    groups = group_metrics(audit['events'], task['cohort'], 1)
    for name, expected in (('cohort', task['cohort']), ('background', 2)):
        g = groups[name]
        if (g['arrivals'], g['completed'], g['cancelled'], g['pending']) != (expected, expected, 0, 0):
            raise AssertionError('small case did not complete all arrivals: ' + name)
    if task['policy'] == 'reactive' and (summary['prep_rate_pct'] or summary['memory_promotions']):
        raise AssertionError('reactive must not use proactive preparation')
    if task['policy'] != 'reactive' and not summary['memory_promotions']:
        raise AssertionError('fixture did not exercise proactive promotion')
    if task['policy'] == 'full' and not policy.forecast_records:
        raise AssertionError('fixture did not exercise current Full planner')
    return dict(task=task, policy_name=policy.name, config=vars(cfg), trace_sha256=trace_hash,
                scenario=episodes, checks='passed', groups=groups, summary=summary,
                diagnostics=diag, events=audit['events'],
                memory_events=audit['memory'].events, ledger=audit['ledger'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--execute', action='store_true')
    args = ap.parse_args(argv)
    print('HISTORICAL three-policy preflight. Current five-policy driver: external_baseline_validation.py')
    print('This frozen registry intentionally excludes the two new adapters; NOT a performance ranking.')
    for name, reasons in BLOCKERS.items():
        print(name + ': excluded from HISTORICAL registry — use current five-policy driver')
    planned = tasks()
    paths = sorted((ROOT/'sim').glob('*.py')) + [Path(__file__).resolve(),
        ROOT/'scripts/burst_experiment.py', ROOT/'scripts/burst_policy_comparison.py',
        ROOT/'scripts/unified_experiment.py', ROOT/'scripts/resume_coordination_diagnosis.py']
    manifest = dict(schema='external-baseline-preflight-v1', tasks=planned,
                    sources={str(p.relative_to(ROOT)): base.sha(p) for p in paths},
                    python=sys.version, requested_policies=POLICIES,
                    executable_policies=AVAILABLE, blocked=BLOCKERS,
                    scope='implementation readiness and invariants only; not five-policy validation',
                    limits='one seed, one episode, dt .125; no significance or performance superiority claim')
    identity = base.digest(manifest)
    directory = ROOT/'sim/results/external_baseline_preflight_v1'/identity
    print(f'{len(planned)} small smoke runs; outputs: {directory}', flush=True)
    if not args.execute:
        print('DRY RUN: no simulation or output files created.')
        return
    base.publish_if_identical(directory/'manifest.json', manifest)
    rows, paired = [], {}
    for i, task in enumerate(planned, 1):
        print(f'[{i}/{len(planned)}] {base.name(task)}', flush=True)
        row = run_case(task)
        key = (task['cohort'], task['slots'])
        if paired.setdefault(key, row['trace_sha256']) != row['trace_sha256']:
            raise AssertionError('policies received different traces')
        base.publish_if_identical(directory/'runs'/(base.name(task)+'.json'), row)
        rows.append(dict(task=task, checks=row['checks'], groups=row['groups'],
                         memory_violations=row['summary']['memory_violations'],
                         memory_defer_attempts=row['summary']['memory_defer_attempts'],
                         diagnostics=row['diagnostics']))
    for name, expected in manifest['sources'].items():
        if base.sha(ROOT/name) != expected:
            raise AssertionError('source changed during audit: ' + name)
    report = dict(all_five_validated=False, existing_policy_smoke_passed=True,
                  runs=rows, blocked=BLOCKERS, manifest_sha256=identity)
    base.publish_if_identical(directory/'report.json', report)
    print('Historical three-policy replay: PASSED. This is NOT current five-policy readiness.')
    print('Report: ' + str(directory/'report.json'))


if __name__ == '__main__':
    main()
