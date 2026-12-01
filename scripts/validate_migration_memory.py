"""Small common-memory integration checks, not publication performance runs."""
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
    results, configurations = [], []
    for seed in (0, 1):
        for budget in (0, 1000, 6000):
            cfg = finalize_cfg(build_parser().parse_args([
                '--resource-engine', 'unified-v3', '--conversation-clock', 'closed-loop',
                '--memory-mode', 'migration-reserved', '--vram-mb', str(budget),
                '--users', '8', '--steps', '100', '--turn-output-tokens', '16',
                '--think-time', '0', '--pred-candidates', '2', '--pred-samples', '2']))
            cfg.seed = seed
            configurations.append(vars(cfg).copy())
            servers = build_servers(cfg, random.Random(seed+999))
            trace = precompute_trace(cfg, servers)
            for policy in all_policies()+[TurnBoundary(), HedgedPallas()]:
                audit = {}
                r = run_unified_policy(policy, cfg, servers, trace, audit)
                assert r['memory_violations'] == 0
                assert r['memory_peak_reserved_target_mb'] <= budget+1e-7
                assert r['memory_peak_actual_target_mb'] <= r['memory_peak_reserved_target_mb']+1e-7
                assert r['memory_after_cleanup_reserved_mb'] == 0
                assert not audit['memory'].entries
                assert abs(r['observed_wait_s']-r['completed_wait_s']-r['censored_wait_s']) < 1e-7
                assert abs(r['transfer_mb']-sum(x['sent_mb'] for x in audit['ledger'])) < 1e-7
                for x in audit['ledger']:
                    assert x['gpu_tokens'] <= x['gpu_capacity']+1e-7
                    assert x['sent_mb'] <= x['link_capacity']+1e-7
                if budget == 0:
                    assert r['unified_gpu_tokens'] == r['unified_sent_mb'] == 0
                    assert r['unified_completed_moves'] == 0
                results.append(dict(policy=policy.name, seed=seed, budget_mb=budget,
                                    summary=r, memory_events=audit['memory'].events))
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted((ROOT/'sim').glob('*.py'))}
    sources['scripts/validate_migration_memory.py'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(schema='migration-memory-validation-v1', source_sha256=sources,
                configurations=configurations, runs=len(results), results=results,
                checks_passed=True, memory_scope='destination additional migration KV; excludes resident/weights',
                ready_for_final_performance_claim=False,
                scope='small integration/accounting checks; no policy superiority claim')


if __name__ == '__main__':
    report = collect()
    path = ROOT/'sim/results/migration_memory_validation_v1'/digest(report)/'validation.json'
    publish(path, json.dumps(report, indent=2, sort_keys=True)+'\n')
    print(f"PASS: {report['runs']} replays; memory/GPU/link/wait/cleanup invariants")
    print('No final performance claim; resident KV and weights are outside this memory budget.')
    print(path)
