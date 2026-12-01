"""Render audited figures from the completed 30-seed policy validation.

This script only reads saved reports; it never runs the simulator.  The main
figure contains the three policies retained for the paper.  Bounded replanning
is disclosed separately as a rejected-candidate diagnostic.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
COHORTS = (4, 8, 12, 16, 24, 36)
POLICIES = ("p1", "early", "queue-memory", "replan")
MAIN_POLICIES = POLICIES[:3]
LABELS = {"p1": "Pallas approx.", "early": "Pallas + 1 s early",
          "queue-memory": "Full coordination", "replan": "Full + replanning"}
COLORS = {"p1": "#7B8794", "early": "#CC79A7",
          "queue-memory": "#0072B2", "replan": "#D55E00"}
MARKERS = {"p1": "o", "early": "s", "queue-memory": "D", "replan": "^"}
SEEDS = tuple(range(5001, 5031))
T95_DF29 = 2.045229642
METRICS = {
    "cohort_mean_seed_mean_s": "Burst-user mean wait (s)",
    "cohort_episode_max_mean_seed_mean_s": "Episode-maximum wait (s)",
    "background_mean_seed_mean_s": "Prior-recovery mean wait (s)",
    "memory_defer_attempts_seed_mean": "Memory admission deferrals",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def default_result_dir():
    root = ROOT / "sim/results/burst_policy_validation_v1"
    candidates = []
    for manifest_path in root.glob("*/manifest.json"):
        directory = manifest_path.parent
        report = directory / "reports/users_all.json"
        if report.exists() and json.loads(report.read_text()).get("complete"):
            candidates.append(directory)
    if len(candidates) != 1:
        raise ValueError(f"expected one complete validation result, found {len(candidates)}; use --results-dir")
    return candidates[0]


def read_rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def validate(rows, manifest, report):
    expected = {(n, seed, policy) for n in COHORTS for seed in SEEDS for policy in POLICIES}
    indexed = {}
    numeric_fields = set(METRICS) | {
        "cohort_arrivals_total", "cohort_completed_total", "cohort_cancelled_total",
        "cohort_pending_total", "background_arrivals_total", "background_completed_total",
        "background_cancelled_total", "background_pending_total", "all_arrivals_total",
        "all_completed_total", "all_cancelled_total", "all_pending_total",
        "memory_violations_seed_mean", "elapsed_s_seed_mean", "replan_batches_total",
        "replan_accepted_total",
    }
    for row in rows:
        key = int(row["cohort_users"]), int(row["seed"]), row["policy"]
        if key in indexed:
            raise ValueError("duplicate row: %r" % (key,))
        values = {field: float(row[field]) for field in numeric_fields}
        if not all(math.isfinite(value) and value >= 0 for value in values.values()):
            raise ValueError("nonfinite or negative value: %r" % (key,))
        n = key[0]
        if (int(row["background_users"]), int(row["total_users"]), float(row["memory_mb"]),
                int(row["seeds"])) != (2, n + 2, 8192.0, 1):
            raise ValueError("configuration mismatch: %r" % (key,))
        if (values["cohort_arrivals_total"], values["cohort_completed_total"]) != (3*n, 3*n):
            raise ValueError("cohort completion mismatch: %r" % (key,))
        if (values["background_arrivals_total"], values["background_completed_total"]) != (6, 6):
            raise ValueError("background completion mismatch: %r" % (key,))
        if (values["all_arrivals_total"], values["all_completed_total"]) != (3*(n+2), 3*(n+2)):
            raise ValueError("all completion mismatch: %r" % (key,))
        zero = ("cohort_cancelled_total", "cohort_pending_total", "background_cancelled_total",
                "background_pending_total", "all_cancelled_total", "all_pending_total",
                "memory_violations_seed_mean")
        if any(values[field] != 0 for field in zero):
            raise ValueError("failure or memory violation: %r" % (key,))
        if key[2] != "replan" and (values["replan_batches_total"] or values["replan_accepted_total"]):
            raise ValueError("replan accounting on control: %r" % (key,))
        indexed[key] = values
    if set(indexed) != expected:
        raise ValueError("incomplete or unexpected paired design")
    tasks = manifest.get("tasks", [])
    if manifest.get("schema") != "burst-policy-validation-v1" or len(tasks) != 720:
        raise ValueError("manifest mismatch")
    if not report.get("complete") or report.get("runs") != 720 or report.get("cohort_counts") != list(COHORTS):
        raise ValueError("completion report mismatch")
    return indexed


def sample(indexed, cohort, policy, metric):
    return [indexed[cohort, seed, policy][metric] for seed in SEEDS]


def mean_ci(values):
    mean = statistics.mean(values)
    half = T95_DF29 * statistics.stdev(values) / math.sqrt(len(values))
    return mean, mean-half, mean+half


def main_plot_rows(indexed):
    rows = []
    for n in COHORTS:
        for policy in MAIN_POLICIES:
            for metric in METRICS:
                mean, low, high = mean_ci(sample(indexed, n, policy, metric))
                rows.append(dict(cohort_users=n, policy=policy, metric=metric,
                                 mean=mean, ci95_low=low, ci95_high=high))
    return rows


def replan_plot_rows(indexed):
    rows = []
    for n in COHORTS:
        full = sample(indexed, n, "queue-memory", "cohort_mean_seed_mean_s")
        replan = sample(indexed, n, "replan", "cohort_mean_seed_mean_s")
        differences = [1000*(b-a) for a, b in zip(full, replan)]
        runtime_full = sample(indexed, n, "queue-memory", "elapsed_s_seed_mean")
        runtime_replan = sample(indexed, n, "replan", "elapsed_s_seed_mean")
        overhead = [100*(b/a-1) for a, b in zip(runtime_full, runtime_replan)]
        batches = sum(sample(indexed, n, "replan", "replan_batches_total"))
        accepted = sum(sample(indexed, n, "replan", "replan_accepted_total"))
        dmean, dlow, dhigh = mean_ci(differences)
        rmean, rlow, rhigh = mean_ci(overhead)
        rows.append(dict(cohort_users=n, wait_difference_ms=dmean,
                         wait_difference_ci95_low=dlow, wait_difference_ci95_high=dhigh,
                         runtime_overhead_pct=rmean, runtime_overhead_ci95_low=rlow,
                         runtime_overhead_ci95_high=rhigh, replan_batches=int(batches),
                         replan_accepted=int(accepted), acceptance_pct=100*accepted/batches if batches else 0.0))
    return rows


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, out, stem):
    for extension in ("png", "pdf", "svg"):
        metadata = ({"CreationDate": None, "ModDate": None} if extension == "pdf"
                    else {"Date": None} if extension == "svg" else {})
        path = out / f"{stem}.{extension}"
        fig.savefig(path, dpi=220, facecolor="white", metadata=metadata)
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")


def render(indexed, replan_rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "pdf.fonttype": 42,
                         "svg.hashsalt": "alpha-policy-validation-v1"})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.8))
    fig.subplots_adjust(left=.09, right=.98, top=.80, bottom=.14, hspace=.52, wspace=.28)
    fig.suptitle("Resource-aware coordination under same-target handoff bursts", fontsize=15, y=.98)
    fig.text(.5, .93, "8192 model-MB migration workspace | 2 prior recoveries | 30 paired seeds × 3 episodes",
             ha="center", fontsize=10)
    panels = (("cohort_mean_seed_mean_s", "(a) Burst-user mean wait"),
              ("cohort_episode_max_mean_seed_mean_s", "(b) Burst-user episode maximum"),
              ("background_mean_seed_mean_s", "(c) Prior-recovery mean wait"),
              ("memory_defer_attempts_seed_mean", "(d) Memory admission deferrals"))
    for ax, (metric, title) in zip(axes.flat, panels):
        for policy in MAIN_POLICIES:
            stats = [mean_ci(sample(indexed, n, policy, metric)) for n in COHORTS]
            means = [x[0] for x in stats]
            errors = [[x[0]-x[1] for x in stats], [x[2]-x[0] for x in stats]]
            ax.errorbar(COHORTS, means, yerr=errors, label=LABELS[policy], color=COLORS[policy],
                        marker=MARKERS[policy], linewidth=1.8, markersize=5, capsize=2.8)
        ax.set(title=title, xlabel="Burst users", ylabel=METRICS[metric], xticks=COHORTS)
        ax.grid(axis="y", alpha=.22)
        if metric == "memory_defer_attempts_seed_mean":
            ax.set_yscale("log")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .875), ncol=3, frameon=False)
    fig.text(.09, .035,
             "Markers: means across 30 paired seeds; whiskers: 95% t confidence intervals across seeds.\n"
             "Each seed aggregates three 60-s episodes. Panel (b) averages each episode's maximum; it is not p99 or the absolute maximum.\n"
             "The full four-policy evaluation completed all 40,320 migrations; cancellations, pending migrations, and memory violations were zero. Lower is better.",
             fontsize=8.5, color="#444444")
    save_figure(fig, out, "coordination_policy_validation")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7))
    fig.subplots_adjust(left=.09, right=.98, top=.79, bottom=.23, wspace=.30)
    fig.suptitle("Bounded replanning candidate: negligible latency gain, higher planning cost", fontsize=14, y=.97)
    fig.text(.5, .90, "Paired against unchanged Full coordination", ha="center", fontsize=10)
    x = [r["cohort_users"] for r in replan_rows]
    y = [r["wait_difference_ms"] for r in replan_rows]
    yerr = [[r["wait_difference_ms"]-r["wait_difference_ci95_low"] for r in replan_rows],
            [r["wait_difference_ci95_high"]-r["wait_difference_ms"] for r in replan_rows]]
    axes[0].errorbar(x, y, yerr=yerr, color=COLORS["replan"], marker="D", capsize=3, linewidth=1.6)
    axes[0].axhline(0, color="#666666", linestyle="--", linewidth=1)
    axes[0].set(title="(a) Main-cohort mean difference", xlabel="Burst users",
                ylabel="Replanning − Full (ms)", xticks=COHORTS)
    overhead = [r["runtime_overhead_pct"] for r in replan_rows]
    oerr = [[r["runtime_overhead_pct"]-r["runtime_overhead_ci95_low"] for r in replan_rows],
            [r["runtime_overhead_ci95_high"]-r["runtime_overhead_pct"] for r in replan_rows]]
    axes[1].bar(x, overhead, width=3.0, color=COLORS["replan"], alpha=.85)
    axes[1].errorbar(x, overhead, yerr=oerr, fmt="none", ecolor="#333333", capsize=3)
    for row in replan_rows:
        axes[1].text(row["cohort_users"], row["runtime_overhead_pct"]+3,
                     f"{row['acceptance_pct']:.1f}%", ha="center", fontsize=8)
    axes[1].set(title="(b) Experiment runtime overhead", xlabel="Burst users",
                ylabel="Runtime increase (%)", xticks=COHORTS, ylim=(0, max(overhead)+14))
    for ax in axes:
        ax.grid(axis="y", alpha=.22)
    fig.text(.09, .055,
             "Whiskers: paired-seed 95% t confidence intervals. All latency-difference intervals include zero.\n"
             "Labels above bars: accepted-replan rate among replanning batches. Runtime is experiment-side planning cost and is not charged to simulated wait.",
             fontsize=8.5, color="#444444")
    save_figure(fig, out, "coordination_replan_diagnostic")
    plt.close(fig)
    return matplotlib.__version__


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/figures")
    args = parser.parse_args(argv)
    directory = args.results_dir or default_result_dir()
    files = {"seeds": directory / "reports/users_all_seeds.csv",
             "report": directory / "reports/users_all.json", "manifest": directory / "manifest.json"}
    manifest = json.loads(files["manifest"].read_text())
    report = json.loads(files["report"].read_text())
    indexed = validate(read_rows(files["seeds"]), manifest, report)
    main_rows, replan_rows = main_plot_rows(indexed), replan_plot_rows(indexed)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "coordination_policy_validation_data.csv", main_rows)
    write_csv(out / "coordination_replan_diagnostic_data.csv", replan_rows)
    version = render(indexed, replan_rows, out)
    audit = {"result_directory": str(directory.relative_to(ROOT)),
             "inputs_sha256": {name: sha256(path) for name, path in files.items()},
             "plot_source_sha256": sha256(Path(__file__)), "matplotlib": version,
             "rows_checked": len(indexed), "seeds": list(SEEDS), "cohort_counts": list(COHORTS),
             "main_policies": list(MAIN_POLICIES), "rejected_candidate": "replan",
             "statistics": "seed mean and paired-seed 95% t CI (df=29); no multiplicity correction",
             "completion": "40320/40320; zero cancellation, pending, and memory violation",
             "p99": "not plotted or used; episode-maximum mean is distinct from p99 and absolute maximum"}
    (out / "coordination_policy_validation_manifest.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Validated {len(indexed)} seed-policy-condition rows; wrote 2 figures (PNG/PDF/SVG) to {out}")


if __name__ == "__main__":
    main()
