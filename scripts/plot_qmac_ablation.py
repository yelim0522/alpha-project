"""Compact three-panel figure from completed ablation reports; no simulation."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
IDENTITY = 'dbfbfda187b8c947bf2624b2d1889d4db0548b0fcb93fdf982b0eabf0c8ac2e8'
SOURCE = ROOT / 'sim/results/qmac_ablation_evaluation_v1' / IDENTITY
COHORTS = (4, 8, 12, 16, 24)
POLICIES = ('pallas', 'early', 'queue-work', 'queue-memory', 'full')
SEEDS = tuple(range(10001, 10051))
STYLES = (
    ('Pallas-approx', '#777777', 'o', '--'),
    ('1 s early start', '#D55E00', 's', ':'),
    ('Queue timing', '#009E73', '^', '-.'),
    ('+ Memory forecast', '#A766A1', 'v', '--'),
    ('Q-MAC (+ recovery split)', '#0072B2', 'D', '-'),
)
METRICS = (
    ('cohort_mean_s', '(a) Main users', 'Mean wait (s)'),
    ('background_mean_s', '(b) Prior recoveries', 'Mean wait (s)'),
    ('transfer_mb', '(c) KV transfer', 'Transferred (model MB)'),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def prepare(source=SOURCE):
    report = json.loads((source / 'reports/users_all.json').read_text())
    if (report['manifest_sha256'] != IDENTITY or report['runs'] != 1250
            or not report['execution_complete'] or not report['completion_gate_passed']):
        raise ValueError('completed 1250-run evaluation required')
    seeds = read_csv(source / 'reports/users_all_seeds.csv')
    summary = read_csv(source / 'reports/users_all.csv')
    indexed = {(int(r['cohort_users']), int(r['seed']), r['policy']): r for r in seeds}
    expected = {(n, s, p) for n in COHORTS for s in SEEDS for p in POLICIES}
    aggregate = {(int(r['cohort_users']), r['policy']): r for r in summary}
    if (len(seeds) != 1250 or set(indexed) != expected or len(summary) != 25
            or set(aggregate) != {(n, p) for n in COHORTS for p in POLICIES}):
        raise ValueError('missing or duplicate condition/seed')
    rows = []
    for n in COHORTS:
        for policy in POLICIES:
            stored = aggregate[n, policy]
            if (stored['all_moves_completed'] != 'True' or int(stored['seeds']) != 50
                    or float(stored['memory_model_mb']) != 8192
                    or int(stored['background_users']) != 2
                    or float(stored['memory_violations_seed_mean']) != 0):
                raise ValueError('completion/memory/settings mismatch')
            for metric, _, _ in METRICS:
                observations = [indexed[n, s, policy] for s in SEEDS]
                if any(r['completion_gate_passed'] != 'True' for r in observations):
                    raise ValueError('incomplete seed')
                xs = [float(r[metric]) for r in observations]
                if any(not math.isfinite(x) or x < 0 for x in xs):
                    raise ValueError('invalid metric')
                mean = statistics.mean(xs)
                half = 2.0095752371292397 * statistics.stdev(xs) / math.sqrt(50)
                for field, value in (('_seed_mean', mean), ('_ci95_low', mean-half),
                                     ('_ci95_high', mean+half)):
                    if not math.isclose(float(stored[metric+field]), value, abs_tol=1e-9):
                        raise ValueError('summary/seed mismatch')
                rows.append(dict(cohort_users=n, policy=policy, metric=metric,
                                 seeds=50, mean=mean, ci95_low=mean-half, ci95_high=mean+half))
    return rows


def render(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 3.05))
    fig.subplots_adjust(left=.065, right=.99, bottom=.24, top=.70, wspace=.36)
    lookup = {(r['cohort_users'], r['policy'], r['metric']): r for r in rows}
    for ax, (metric, title, ylabel) in zip(axes, METRICS):
        for policy, (label, color, marker, line) in zip(POLICIES, STYLES):
            points = [lookup[n, policy, metric] for n in COHORTS]
            ys = [p['mean'] for p in points]
            err = [p['ci95_high']-p['mean'] for p in points]
            ax.errorbar(COHORTS, ys, yerr=err, color=color, marker=marker,
                        linestyle=line, label=label, linewidth=1.6 if policy=='full' else 1.15,
                        markersize=4.2, markerfacecolor='white', markeredgewidth=1,
                        elinewidth=.6, capsize=1.6, zorder=5 if policy=='full' else 3)
        ax.set(ylabel=ylabel, xticks=COHORTS, xlim=(3,25))
        ax.set_ylim(bottom=0)
        ax.set_title(title, loc='left', fontsize=10, fontweight='bold')
        ax.grid(axis='y', color='#E5E5E5', linewidth=.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8.5, length=3)
    handles, labels = axes[0].get_legend_handles_labels()
    # Row-major legend: three baseline/planning stages above the last two stages.
    order = (0,3,1,4,2)
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc='upper center', bbox_to_anchor=(.52,1.01), ncol=3,
               frameon=False, columnspacing=1.4, handlelength=2.5, fontsize=9)
    fig.supxlabel('Same-target burst users', y=.12, fontsize=9)
    fig.text(.5,.035,'50 paired seeds | 8,192 model MB | 2 prior recoveries | Bars: 95% t CI',
             ha='center', fontsize=8)
    output.mkdir(parents=True, exist_ok=True)
    for ext in ('png','pdf','svg'):
        meta = {'CreationDate': None, 'ModDate': None} if ext=='pdf' else {'Date': None} if ext=='svg' else {}
        fig.savefig(output / ('qmac_ablation_compact.'+ext), dpi=300, metadata=meta)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'paper/figures')
    args = parser.parse_args()
    rows = prepare()
    render(rows, args.output_dir)
    with (args.output_dir/'qmac_ablation_compact_data.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    paths = [SOURCE/'manifest.json', *(SOURCE/'reports'/name for name in
             ('users_all.json','users_all.csv','users_all_seeds.csv')), Path(__file__).resolve()]
    manifest = dict(source_identity=IDENTITY, cohorts=COHORTS, policies=POLICIES,
                    metrics=[x[0] for x in METRICS], runs=1250,
                    statistics='seed means; pointwise 95% t intervals df=49; no multiplicity correction',
                    inputs={str(p.relative_to(ROOT)):sha(p) for p in paths},
                    caution='transfer bytes are not resident memory; CPU and maximum waits omitted only from this figure')
    (args.output_dir/'qmac_ablation_compact_manifest.json').write_text(
        json.dumps(manifest, indent=2)+'\n')
    print('Validated 1250 seed rows and 75 plotted estimates. Figure: '+str(args.output_dir/'qmac_ablation_compact.png'))


if __name__=='__main__':
    main()
