"""Small integration validation, NOT a paper performance experiment.

8 users x 50 seconds x 2 seeds x 8 policies x 2 scheduler settings.
Writes an immutable, source-hashed report separate from previous experiments.
"""
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'sim'))

from coordination_experiment import digest, publish
from policies import all_policies, TurnBoundary, HedgedPallas
from run import build_parser, finalize_cfg, build_servers, precompute_trace
from unified_run import run_unified_policy


def collect():
    results = []
    configurations = []
    for seed in (0, 1):
        for gpu, priority in (('fcfs', False), ('edf', True)):
            cfg = finalize_cfg(build_parser().parse_args([
                '--resource-engine', 'unified-v3', '--conversation-clock', 'closed-loop',
                '--users', '8', '--steps', '100', '--turn-output-tokens', '16',
                '--think-time', '0', '--unified-gpu-order', gpu]))
            cfg.seed, cfg.unified_recovery_priority = seed, priority
            configurations.append(vars(cfg).copy())
            servers = build_servers(cfg, random.Random(seed+999))
            trace = precompute_trace(cfg, servers)
            for policy in all_policies()+[TurnBoundary(), HedgedPallas()]:
                audit = {}
                summary = run_unified_policy(policy, cfg, servers, trace, audit)
                ledger = audit['ledger']
                gpu_excess = max(r['gpu_tokens']-r['gpu_capacity'] for r in ledger)
                link_excess = max(r['sent_mb']-r['link_capacity'] for r in ledger)
                wait_error = abs(summary['observed_wait_s']-summary['completed_wait_s']
                                 -summary['censored_wait_s'])
                traffic_error = abs(summary['transfer_mb']-sum(r['sent_mb'] for r in ledger))
                assert gpu_excess <= 1e-7 and link_excess <= 1e-7
                assert wait_error <= 1e-7 and traffic_error <= 1e-7
                assert summary['handovers'] > 0
                results.append(dict(policy=policy.name, seed=seed, gpu=gpu,
                                    recovery_priority=priority, summary=summary,
                                    max_gpu_excess=max(0, gpu_excess),
                                    max_link_excess=max(0, link_excess),
                                    wait_accounting_error=wait_error,
                                    traffic_accounting_error=traffic_error))
    source = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((ROOT/'sim').glob('*.py'))}
    source['scripts/validate_unified_resources.py'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(schema='unified-resource-validation-v3', source_sha256=source,
                configurations=configurations, checks_passed=True, runs=len(results), results=results,
                memory_validated=False, ready_for_fair_figure_revalidation=False,
                scope='small execution/accounting validation, not policy performance evidence')


if __name__ == '__main__':
    report = collect()
    path = ROOT/'sim/results/unified_resource_validation_v3'/digest(report)/'validation.json'
    publish(path, json.dumps(report, indent=2, sort_keys=True)+'\n')
    print(f"PASS: {report['runs']} small replays; shared GPU/link, wait and traffic accounting")
    print('Fair figure revalidation: NOT ready (common memory admission still pending).')
    print(path)
