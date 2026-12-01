"""Summarize matched diagnostic runs, never treating partial outputs as complete."""
import argparse
import json
from pathlib import Path
import statistics

import coordination_diagnosis as exp


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory', type=Path)
    ap.add_argument('--complete', action='store_true')
    ap.add_argument('--reference', type=Path)
    args = ap.parse_args()
    manifest = json.loads((args.directory/'manifest.json').read_text())
    rows = [json.loads(p.read_text()) for p in sorted((args.directory/'runs').glob('*.json'))]
    if args.complete:
        exp.validate(rows, manifest['tasks'])
    identity = exp.digest(manifest)
    for r in rows:
        if r['manifest_sha256'] != identity:
            raise AssertionError('manifest identity mismatch')
        if r['summary']['memory_violations'] or max(r['diagnostics'][k] for k in
                ('max_gpu_excess', 'max_link_excess', 'wait_error', 'traffic_error')) > 1e-6:
            raise AssertionError('invariants failed')
    groups = {}
    for r in rows:
        t = r['task']
        groups.setdefault((t['users'], t['memory_mb'], t['policy']), []).append(r)
    print(f'Runs {len(rows)}/{len(manifest["tasks"])}')
    print('users MB policy seeds SIT p99 responses prep% wait/user mem_job_s gpu_stall_job_s gpu_util link_util')
    means = {}
    for key, group in sorted(groups.items()):
        def avg(fn):
            return statistics.mean(fn(r) for r in group)
        s = {k: avg(lambda r: r['summary'][k]) for k in
             ('sit_mean_s', 'sit_p99_s', 'responses_completed', 'prep_rate_pct')}
        means[key] = s
        values = [*s.values(), avg(lambda r: r['diagnostics']['observed_wait_per_user_s']),
                  avg(lambda r: sum(v['memory_block_s'] for v in r['observer']['job_totals'].values())),
                  avg(lambda r: sum(v['gpu_stall_s'] for v in r['observer']['job_totals'].values())),
                  avg(lambda r: r['observer']['gpu_utilization']),
                  avg(lambda r: r['observer']['link_utilization'])]
        print(*key, len(group), ' '.join(f'{v:.4f}' for v in values))
    print('Full vs early (% changes of seed means: meanSIT / p99 / responses)')
    for u, m, p in sorted(means):
        if p != 'full' or (u, m, 'early') not in means:
            continue
        fs = {r['task']['seed'] for r in groups[(u, m, 'full')]}
        es = {r['task']['seed'] for r in groups[(u, m, 'early')]}
        if fs != es or fs != {0, 1, 2}:
            print(u, m, 'comparison pending: require all three matched seeds')
            continue
        f, e = means[(u, m, p)], means[(u, m, 'early')]
        print(u, m, {k: round(100*(f[k]/e[k]-1), 3) for k in
                     ('sit_mean_s', 'sit_p99_s', 'responses_completed')})
    print('Full planner diagnostics: completed-prefix error pooled over completed prefixes only')
    for (u, m, p), group in sorted(groups.items()):
        if p != 'full':
            continue
        jobs = [j for r in group for j in r['job_records'] if j.get('plan')]
        done = [j for j in jobs if j['prefix_done_t'] is not None]
        errors = [j['prefix_done_t']-j['plan']['start']-j['plan']['dur'] for j in done]
        planning = {k: sum(r['observer']['planning'].get(k, 0) for r in group) for k in
                    ('calls', 'calls_with_recovery_work', 'calls_with_previously_unadmitted_prep')}
        print(u, m, dict(plans_triggered=len(jobs), prefix_done=len(done),
                         finish_error=exp.stats(errors), planning=planning,
                         late_over_dt=sum(x > .25 for x in errors)))
    print('Trace bursts (one policy per user/seed; same-target 0.25 s bins, excludes resets)')
    for r in rows:
        if r['task']['policy'] == 'p1' and r['task']['memory_mb'] == 6000:
            print(r['task']['users'], r['task']['seed'], r['trace_bursts'])
    if args.reference:
        count = 0
        for r in rows:
            t = r['task']
            if t['users'] != 192 or t['memory_mb'] != 6000:
                continue
            ref = json.loads((args.reference/'runs'/f"s{t['seed']}_dt0.25_common_{t['policy']}.json").read_text())
            if r['summary'] != ref['summary'] or r['trace_sha256'] != ref['trace_sha256']:
                raise AssertionError('previous representative run was not reproduced exactly')
            count += 1
        print(f'Exact previous-representative reproduction: {count}/12')


if __name__ == '__main__':
    main()
