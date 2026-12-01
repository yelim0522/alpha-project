"""Five-policy SMALL implementation validation. No large performance sweep.

Explicit synthetic EdgeFlow cost profile: results are correctness fixtures,
not measurements of Qwen projection cost or original EdgeFlow/SYMPHONY systems.
"""
import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
import pickle
import sys

import burst_experiment as base
from burst_policy_comparison import group_metrics
from coordination_policies import PallasAligned
from external_policies import EdgeProfile, EdgeFlowApprox, SymphonyInspired
from policies import ReactiveHybrid
from optimized_coordinated import OptimizedQueueCoordinated
from unified_run import run_unified_policy

ROOT = base.ROOT
POLICIES = ('reactive', 'edgeflow-approx', 'pallas', 'symphony-inspired', 'full')
SMOKE_PROFILE = EdgeProfile(8, .5, .25, 'retained-source-activations',
                           'synthetic-smoke-MHA-shaped-NOT-Qwen-calibration')


def make_policy(name):
    factories = {'reactive': ReactiveHybrid, 'pallas': PallasAligned,
                 'full': lambda: OptimizedQueueCoordinated(level='memory'),
                 'edgeflow-approx': lambda: EdgeFlowApprox(SMOKE_PROFILE),
                 'symphony-inspired': lambda: SymphonyInspired(layers=8)}
    if name not in factories:
        raise ValueError('unknown external comparison policy: '+name)
    return factories[name]()


def tasks():
    return [dict(stage='five-policy-smoke', cohort=n, spread=1., background=2,
                 slots=slots, seed=8101, policy=p, dt=.125, episodes=1, seconds=360)
            for n in (2, 4) for slots in (4, 8) for p in POLICIES]


def run_case(task):
    cfg = base.config(task)
    config_hash = base.digest(vars(cfg))
    servers, trace, scenario = base.scenario(task, cfg)
    trace_hash = hashlib.sha256(pickle.dumps(trace, protocol=4)).hexdigest()
    policy, audit = make_policy(task['policy']), {}
    summary = run_unified_policy(policy, cfg, servers, trace, audit)
    if config_hash != base.digest(vars(cfg)) or trace_hash != hashlib.sha256(pickle.dumps(trace, protocol=4)).hexdigest():
        raise AssertionError('policy mutated shared inputs')
    diagnostics = base.diagnostics(audit, summary, dict(task, users=cfg.users))
    groups = group_metrics(audit['events'], task['cohort'], 1)
    # One arrival episode plus drain, not six independent 60-second episodes.
    for group in groups.values():
        group.pop('episode_max_mean_s')
        group.pop('episodes_with_completion')
    for label, count in (('cohort', task['cohort']), ('background', 2)):
        g = groups[label]
        if (g['arrivals'], g['completed'], g['cancelled'], g['pending']) != (count, count, 0, 0):
            raise AssertionError('unfinished or incorrectly counted smoke arrivals: '+label)
    if task['policy'] in ('reactive', 'edgeflow-approx') and summary['prep_rate_pct']:
        raise AssertionError('reactive policy unexpectedly uses preparation')
    if task['policy'] == 'edgeflow-approx':
        if len(policy.records) != cfg.users:
            raise AssertionError('EdgeFlow migration path not exercised')
        for w in policy.works:
            if abs(w.actual_mb()-w.kv_mb) > 1e-6:
                raise AssertionError('incomplete or incorrect reconstructed KV')
            ready = {e['layer']: e['t'] for e in w.events if e['event']=='activation-ready'}
            for e in w.events:
                if e['event']=='projection-start' and e['t']+1e-9 < ready[e['layer']]:
                    raise AssertionError('projection violated activation dependency')
    if task['policy'] == 'symphony-inspired':
        if summary['symphony_advisories'] != task['cohort']:
            raise AssertionError('advisory path not exercised exactly once per cohort user')
        if abs(summary['symphony_fetched_mb']-summary['unified_sent_mb']) > 1e-6:
            raise AssertionError('cache fetch/reload escaped common communication ledger')
        if any(w.frozen and abs(w.actual_mb()-sum(w.sizes)) > 1e-6 for w in policy.works):
            raise AssertionError('handover completed without full KV restoration')
    return dict(task=task, config=vars(cfg), trace_sha256=trace_hash, scenario=scenario,
                policy_name=policy.name, summary=summary, diagnostics=diagnostics,
                groups=groups, events=audit['events'], ledger=audit['ledger'],
                memory_events=audit['memory'].events,
                external_events=audit.get('external_events', []))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--execute', action='store_true')
    args = ap.parse_args(argv)
    planned = tasks()
    paths = sorted((ROOT/'sim').glob('*.py')) + [Path(__file__).resolve(),
        ROOT/'scripts/burst_experiment.py', ROOT/'scripts/burst_policy_comparison.py',
        ROOT/'scripts/unified_experiment.py', ROOT/'scripts/resume_coordination_diagnosis.py']
    manifest = dict(schema='five-policy-implementation-smoke-v1', tasks=planned,
        edgeflow_profile=asdict(SMOKE_PROFILE), symphony_layers=8,
        sources={str(p.relative_to(ROOT)): base.sha(p) for p in paths}, python=sys.version,
        purpose='implementation correctness only, NOT performance/physical calibration',
        assumptions=['retained source activations: extra source storage reported; creation cost excluded',
            'one arrival episode at 14..21s; common 360s horizon drains transfer-heavy policies',
            'SYMPHONY uses existing source KV as remote backing; every reload pays target ingress',
            'all policies need complete target KV before common activation/resume',
            'shared destination GPU/link/workspace, no resident decode contention',
            'same mobility predictions and fixed handoff target; no algorithm-2/load-balancing claims'])
    identity = base.digest(manifest)
    directory = ROOT/'sim/results/external_baseline_validation_v1'/identity
    print(f'5 policies; {len(planned)} SMALL runs; synthetic EdgeFlow cost profile.', flush=True)
    print('Results: '+str(directory))
    if not args.execute:
        print('DRY RUN. Add --execute for small validation only. No main experiment configured.')
        return
    base.publish_if_identical(directory/'manifest.json', manifest)
    rows, pairing = [], {}
    for i, task in enumerate(planned, 1):
        print(f'[{i}/{len(planned)}] '+base.name(task), flush=True)
        row = run_case(task)
        key = (task['cohort'], task['slots'])
        if pairing.setdefault(key, row['trace_sha256']) != row['trace_sha256']:
            raise AssertionError('unpaired policy inputs')
        base.publish_if_identical(directory/'runs'/(base.name(task)+'.json'), row)
        rows.append(dict(task=task, summary=row['summary'], diagnostics=row['diagnostics'], groups=row['groups']))
    if not any(r['summary'].get('symphony_purged_mb', 0) > 0 for r in rows):
        raise AssertionError('small integration cases did not exercise cache purge')
    if not any(r['summary'].get('symphony_reloaded_mb', 0) > 0 for r in rows):
        raise AssertionError('small integration cases did not exercise paid reload')
    if not any(r['summary'].get('edgeflow_activation_layers', 0) > 0 for r in rows):
        raise AssertionError('small integration cases did not exercise activation projection')
    for name, expected in manifest['sources'].items():
        if base.sha(ROOT/name) != expected:
            raise AssertionError('source changed during validation: '+name)
    report = dict(all_five_implementation_smoke_passed=True, performance_claim_validated=False,
                  physical_costs_calibrated=False, manifest_sha256=identity, runs=rows)
    base.publish_if_identical(directory/'report.json', report)
    print('PASS: five-policy small implementation validation. Main experiment NOT run.')
    print('Report: '+str(directory/'report.json'))


if __name__ == '__main__':
    main()
