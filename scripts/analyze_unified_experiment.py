"""Read-only verification and derived comparison of unified experiment runs."""
import argparse
import json
from pathlib import Path
import statistics

from unified_experiment import digest, POLICIES


def load(directory):
    manifest = json.loads((directory/'manifest.json').read_text())
    rows = [json.loads(p.read_text()) for p in sorted((directory/'runs').glob('*.json'))]
    expected = {digest(t) for t in manifest['tasks']}
    if len(rows) != len(expected) or {digest(r['task']) for r in rows} != expected:
        raise ValueError('missing or duplicate runs')
    cohorts = {}
    for r in rows:
        if r['manifest_sha256'] != digest(manifest):
            raise ValueError('manifest mismatch')
        s, d, t = r['summary'], r['diagnostics'], r['task']
        if s['memory_violations'] or s['memory_after_cleanup_reserved_mb']:
            raise ValueError('memory check failed')
        if max(d[k] for k in ('max_gpu_excess', 'max_link_excess', 'wait_error', 'traffic_error')) > 1e-6:
            raise ValueError('resource check failed')
        cohorts.setdefault((t['seed'], t['dt']), set()).add(r['trace_sha256'])
    if any(len(hashes) != 1 for hashes in cohorts.values()):
        raise ValueError('policies did not share identical traces')
    groups = {}
    for r in rows:
        t = r['task']
        groups.setdefault((t['dt'], t['activation'], t['policy']), []).append(r)
    means = {k: {m: statistics.mean(r['summary'][m] for r in rs)
                 for m in rs[0]['summary']} for k, rs in groups.items()}
    return manifest, rows, means


def changes(coarse, fine):
    return (coarse/fine-1)*100 if fine else None


def analyze(settings, representative=None):
    manifest, rows, means = load(settings)
    sensitivity = []
    for activation in ('common', 'policy'):
        for p in POLICIES:
            a, b = means[(.25, activation, p)], means[(.125, activation, p)]
            sensitivity.append(dict(activation=activation, policy=p,
                sit_coarse_vs_fine_pct=changes(a['sit_mean_s'], b['sit_mean_s']),
                sit_reduction_from_coarse_pct=100*(1-b['sit_mean_s']/a['sit_mean_s']),
                p99_coarse_vs_fine_pct=changes(a['sit_p99_s'], b['sit_p99_s']),
                rounding_mean_coarse_s=a['unified_completion_rounding_s']/a['unified_completed_moves'],
                rounding_mean_fine_s=b['unified_completion_rounding_s']/b['unified_completed_moves']))
    output = dict(settings_runs=len(rows), fine_pair_sensitivity=sensitivity,
                  coarse_grid_screen_pass=all(abs(x['sit_coarse_vs_fine_pct']) <= 20
                                             and abs(x['p99_coarse_vs_fine_pct']) <= 20 for x in sensitivity),
                  settings_max_memory_block_s=max(r['diagnostics']['memory_block_max_s'] for r in rows),
                  final_convergence_proven=False,
                  note='20% is a predeclared coarse screening threshold, NOT a proof of convergence')
    if representative:
        _, main_rows, main = load(representative)
        early = main[(.25, 'common', 'early')]
        output['representative_runs'] = len(main_rows)
        output['representative'] = []
        for p in POLICIES:
            group = [r for r in main_rows if r['task']['policy'] == p]
            s = main[(.25, 'common', p)]
            output['representative'].append(dict(policy=p, summary=s,
                sit_vs_early_pct=changes(s['sit_mean_s'], early['sit_mean_s']),
                p99_vs_early_pct=changes(s['sit_p99_s'], early['sit_p99_s']),
                responses_vs_early_pct=changes(s['responses_completed'], early['responses_completed']),
                max_memory_block_s=max(r['diagnostics']['memory_block_max_s'] for r in group),
                block_episodes_ge10s=sum(r['diagnostics']['memory_block_episodes_ge10s'] for r in group),
                max_pending_move_age_s=max(r['diagnostics']['pending_move_max_age_s'] for r in group),
                seeds=[dict(seed=r['task']['seed'], sit=r['summary']['sit_mean_s'],
                            p99=r['summary']['sit_p99_s'], responses=r['summary']['responses_completed'])
                       for r in group]))
    return output


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('settings', type=Path)
    ap.add_argument('representative', type=Path, nargs='?')
    args = ap.parse_args()
    print(json.dumps(analyze(args.settings, args.representative), indent=2, sort_keys=True))
