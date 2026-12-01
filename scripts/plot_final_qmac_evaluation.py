"""Plot the completed 50-seed Q-MAC evaluation without running a simulation.

The overview includes Reactive-hybrid. Paired Q-MAC minus Pallas panels keep
their much smaller differences legible on an honest zero-centered scale.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = ROOT / "sim/results/final_policy_evaluation_v2"
CURRENT_ID = "fcd96ebf6ff8b985ff63713d69bd338de744cc77dfadbd6d717bb72314a22723"
PRIOR_ID = "6f50f0c12092c515965a5f3c32959b5811e4bec765f2c1ba6fb5315a49f12a50"
COHORTS = (4, 8, 12, 16, 24, 36)
SEEDS = tuple(range(10001, 10051))
POLICIES = ("reactive", "pallas", "full")
LABELS = {"reactive": "Reactive-hybrid", "pallas": "Pallas-approx", "full": "Q-MAC"}
COLORS = {"reactive": "#818C99", "pallas": "#D55E00", "full": "#0072B2"}
MARKERS = {"reactive": "o", "pallas": "s", "full": "D"}
T95_DF49 = 2.0095752371292397


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean_ci(xs):
    mean = statistics.mean(xs)
    half = T95_DF49 * statistics.stdev(xs) / math.sqrt(len(xs))
    return mean, mean - half, mean + half


def prepare(current, prior):
    current_manifest = json.loads((current / "manifest.json").read_text())
    prior_manifest = json.loads((prior / "manifest.json").read_text())
    report = json.loads((current / "reports/users_all.json").read_text())
    if (current.name != CURRENT_ID or prior.name != PRIOR_ID or
            current_manifest["schema"] != "final-policy-evaluation-v2" or
            current_manifest["implementations"]["full"] != "FastRecoveryFull" or
            prior_manifest["implementations"]["full"] != "RecoveryFull" or
            current_manifest["tasks"] != prior_manifest["tasks"] or
            current_manifest["cost_contract"] != prior_manifest["cost_contract"] or
            report["manifest_sha256"] != current.name or report["runs"] != 900 or
            not report["execution_complete"] or not report["completion_gate_passed"]):
        raise ValueError("the completed, paired final evaluation is required")

    summary = read_csv(current / "reports/users_all.csv")
    seeds = read_csv(current / "reports/users_all_seeds.csv")
    prior_seeds = read_csv(prior / "reports/users_all_seeds.csv")
    paired = read_csv(current / "reports/users_all_paired.csv")
    keyed = {(int(r["cohort_users"]), r["policy"]): r for r in summary}
    new = {(int(r["cohort_users"]), int(r["seed"]), r["policy"]): r for r in seeds}
    old = {(int(r["cohort_users"]), int(r["seed"]), r["policy"]): r for r in prior_seeds}
    diff = {(int(r["cohort_users"]), r["comparison"], r["group"], r["metric"]): r
            for r in paired}
    expected = {(n, seed, p) for n in COHORTS for seed in SEEDS for p in POLICIES}
    if (len(summary) != 18 or set(keyed) != {(n, p) for n in COHORTS for p in POLICIES}
            or len(seeds) != 900 or set(new) != expected or set(old) != expected
            or len(paired) != 72 or len(diff) != 72):
        raise ValueError("missing or duplicate conditions, policies, or seeds")
    for n, p in keyed:
        row = keyed[n, p]
        if (int(row["seeds"]) != 50 or row["all_moves_completed"] != "True" or
                int(row["total_users"]) != n + 2 or
                float(row["memory_model_mb"]) != 8192 or
                any(int(row[f"{g}_{k}_total"]) != (n if g == "cohort" else 2 if g == "background" else n + 2) * 50
                    for g in ("cohort", "background", "all") for k in ("arrivals", "completed")) or
                any(int(row[f"{g}_{k}_total"]) for g in ("cohort", "background", "all")
                    for k in ("cancelled", "pending")) or
                float(row["memory_violations_seed_mean"]) != 0):
            raise ValueError("completion, memory, or experiment setting mismatch")
    for key, row in new.items():
        if row["all_moves_completed"] != "True" or any(int(row[f"{g}_pending"]) or
                int(row[f"{g}_cancelled"]) for g in ("cohort", "background", "all")):
            raise ValueError("incomplete seed: %r" % (key,))
        if (float(row["memory_defer_attempts"]) < 0 or
                not math.isfinite(float(row["transfer_mb"])) or
                not math.isfinite(float(row["simulator_cpu_s"]))):
            raise ValueError("invalid resource observation: %r" % (key,))
    for n in COHORTS:
        for p in POLICIES:
            for raw, aggregate in (("cohort_mean_s", "cohort_mean_seed_mean_s"),
                                   ("background_mean_s", "background_mean_seed_mean_s"),
                                   ("transfer_mb", "transfer_mb_seed_mean"),
                                   ("memory_defer_attempts", "memory_defer_attempts_seed_mean"),
                                   ("simulator_cpu_s", "simulator_cpu_s_seed_mean")):
                m = statistics.mean(float(new[n, s, p][raw]) for s in SEEDS)
                if not math.isclose(m, float(keyed[n, p][aggregate]), abs_tol=1e-7):
                    raise ValueError("stored summary differs from seed data: %r %s" % ((n, p), raw))
        for group in ("cohort", "background"):
            for metric in ("mean_s", "max_s"):
                recorded = diff[n, "full-minus-pallas", group, metric]
                observed = paired_stats(new, n, group + "_" + metric)
                for field, value in zip(("mean_difference_s", "ci95_low_s", "ci95_high_s"), observed):
                    if not math.isclose(float(recorded[field]), value, abs_tol=1e-8):
                        raise ValueError("paired wait report differs from seed data: %d %s %s" %
                                         (n, group, metric))
    return keyed, new, old, diff


def stats_from_seeds(indexed, n, policy, field):
    return mean_ci([float(indexed[n, s, policy][field]) for s in SEEDS])


def paired_stats(indexed, n, field, left="full", right="pallas"):
    return mean_ci([float(indexed[n, s, left][field]) - float(indexed[n, s, right][field])
                    for s in SEEDS])


def whiskers(ax, policy, stats, users=COHORTS, **kwargs):
    means = [x[0] for x in stats]
    yerr = [[x[0] - x[1] for x in stats], [x[2] - x[0] for x in stats]]
    ax.errorbar(users, means, yerr=yerr, color=COLORS[policy], marker=MARKERS[policy],
                linewidth=1.65, markersize=4.5, capsize=2.7, label=LABELS[policy], **kwargs)


def paired_whiskers(ax, stats, users=COHORTS, color="#0072B2"):
    means = [x[0] for x in stats]
    yerr = [[x[0] - x[1] for x in stats], [x[2] - x[0] for x in stats]]
    ax.axhline(0, color="#666666", linewidth=1, linestyle="--")
    ax.errorbar(users, means, yerr=yerr, color=color, marker="D",
                linewidth=1.7, markersize=5, capsize=3)


def axes_style(ax, title, ylabel, users=COHORTS):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set(xlabel="Same-target burst users", ylabel=ylabel, xticks=users)
    ax.grid(axis="y", color="#D9D9D9", linewidth=.7)
    ax.set_axisbelow(True)


def save(fig, output, stem):
    for ext in ("png", "pdf", "svg"):
        metadata = ({"CreationDate": None, "ModDate": None} if ext == "pdf"
                    else {"Date": None} if ext == "svg" else {})
        fig.savefig(output / f"{stem}.{ext}", dpi=220, facecolor="white", metadata=metadata)


def render_cohort_snapshot(plt, new, n, output):
    """Four-panel, bar-and-whisker view for one selected burst size."""
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.8))
    fig.subplots_adjust(left=.09, right=.98, top=.84, bottom=.16, hspace=.58, wspace=.29)
    fig.suptitle(f"Same-target handoff burst: {n} main users", fontsize=15, y=.98)
    fig.text(.5, .925, "2 prior recoveries | 8,192 model-MB migration budget | 50 paired seeds",
             ha="center", fontsize=10)
    panels = (
        ("cohort_mean_s", "(a) Main-user mean wait", "Wait (s)", ".3f"),
        ("background_mean_s", "(b) Prior-recovery mean wait", "Wait (s)", ".3f"),
        ("transfer_mb", "(c) Backhaul KV traffic", "Transferred KV (model MB)", ".1f"),
        ("simulator_cpu_s", "(d) Simulator CPU cost", "CPU time per run (s)", ".2f"),
    )
    names = ("Reactive-\nhybrid", "Pallas-\napprox", "Q-MAC")
    for ax, (field, title, unit, fmt) in zip(axes.flat, panels):
        stats = [stats_from_seeds(new, n, p, field) for p in POLICIES]
        means = [x[0] for x in stats]
        errors = [[x[0] - x[1] for x in stats], [x[2] - x[0] for x in stats]]
        upper = max(x[2] for x in stats)
        bars = ax.bar(range(3), means, width=.58, color=[COLORS[p] for p in POLICIES])
        ax.errorbar(range(3), means, yerr=errors, fmt="none", color="#303030",
                    linewidth=1.1, capsize=3)
        ax.set_ylim(0, upper * 1.26)
        ax.set_xticks(range(3), names)
        ax.set_ylabel(unit)
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
        ax.grid(axis="y", color="#DFDFDF", linewidth=.7)
        ax.set_axisbelow(True)
        for bar, value, (_, _, high) in zip(bars, means, stats):
            ax.text(bar.get_x() + bar.get_width() / 2, high + upper * .025,
                    format(value, fmt), ha="center", va="bottom", fontsize=9.4)
        relative = 100 * (means[2] / means[1] - 1)
        ax.text(.98, .97, f"Q-MAC vs Pallas: {relative:+.1f}%", transform=ax.transAxes,
                ha="right", va="top", color=COLORS["full"], fontsize=9.2)
    fig.text(.09, .045,
             "Bars: mean across 50 paired seeds; whiskers: pointwise 95% t confidence intervals across seeds."
             " Lower is better.\n"
             "CPU time is measured for the simulator call and is not added to simulated wait;"
             " Pallas and Q-MAC are simulator approximations.",
             fontsize=8.5, color="#444444")
    save(fig, output, f"qmac_final_{n}_users")
    plt.close(fig)


def render(keyed, new, old, diff, output, exclude_36=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.hashsalt": "final-qmac-cpu-v1"})
    shown = COHORTS[:-1] if exclude_36 else COHORTS
    suffix = "_u4_24" if exclude_36 else ""
    scope = " (4–24 users)" if exclude_36 else ""

    fig, ax = plt.subplots(2, 2, figsize=(11.4, 7.9))
    fig.subplots_adjust(left=.09, right=.98, top=.80, bottom=.18, hspace=.54, wspace=.31)
    fig.suptitle("Handover wait under same-target bursts" + scope, fontsize=15, y=.98)
    fig.text(.5, .93, "8,192 model-MB migration budget | 2 prior recoveries | 50 paired seeds",
             ha="center", fontsize=10)
    for p in POLICIES:
        whiskers(ax[0, 0], p, [stats_from_seeds(new, n, p, "cohort_mean_s") for n in shown], shown)
    axes_style(ax[0, 0], "(a) Main users: all policies", "Mean wait (s)", shown)
    paired_whiskers(ax[0, 1], [paired_stats(new, n, "cohort_mean_s") for n in shown], shown)
    axes_style(ax[0, 1], "(b) Main users: focused comparison", "Q-MAC − Pallas (s)", shown)
    for p in POLICIES:
        whiskers(ax[1, 0], p, [stats_from_seeds(new, n, p, "background_mean_s") for n in shown], shown)
    axes_style(ax[1, 0], "(c) Two prior recoveries: all policies", "Mean wait (s)", shown)
    paired_whiskers(ax[1, 1], [paired_stats(new, n, "background_mean_s") for n in shown], shown)
    axes_style(ax[1, 1], "(d) Prior recoveries: focused comparison", "Q-MAC − Pallas (s)", shown)
    handles, labels = ax[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .885),
               ncol=3, frameon=False)
    fig.text(.09, .045, "Points: means of 50 seeds; whiskers: pointwise 95% t intervals."
             " In (b,d), negative favors Q-MAC.\n"
             f"Each seed has one burst; all {11_100 if exclude_36 else 16_800:,} shown moves complete."
             " Intervals are not adjusted for multiple comparisons.",
             fontsize=8.5, color="#444444")
    save(fig, output, "qmac_final_wait" + suffix)
    plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(11.4, 7.9))
    fig.subplots_adjust(left=.09, right=.98, top=.80, bottom=.18, hspace=.54, wspace=.31)
    fig.suptitle("Longest observed wait within each seed" + scope, fontsize=15, y=.98)
    fig.text(.5, .93, "8,192 model-MB migration budget | 2 prior recoveries | 50 paired seeds",
             ha="center", fontsize=10)
    for p in POLICIES:
        whiskers(ax[0, 0], p, [stats_from_seeds(new, n, p, "cohort_max_s") for n in shown], shown)
    axes_style(ax[0, 0], "(a) Main users: all policies", "Seed maximum wait (s)", shown)
    paired_whiskers(ax[0, 1], [paired_stats(new, n, "cohort_max_s") for n in shown], shown)
    axes_style(ax[0, 1], "(b) Main users: focused comparison", "Q-MAC − Pallas (s)", shown)
    for p in POLICIES:
        whiskers(ax[1, 0], p, [stats_from_seeds(new, n, p, "background_max_s") for n in shown], shown)
    axes_style(ax[1, 0], "(c) Prior recoveries: all policies", "Seed maximum wait (s)", shown)
    paired_whiskers(ax[1, 1], [paired_stats(new, n, "background_max_s") for n in shown], shown)
    axes_style(ax[1, 1], "(d) Prior recoveries: focused comparison", "Q-MAC − Pallas (s)", shown)
    handles, labels = ax[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .885),
               ncol=3, frameon=False)
    fig.text(.09, .045, "Each point averages the maximum observed wait within each of 50 seeds; it is not p99 or a worst-case bound.\n"
             "Whiskers: pointwise 95% t intervals across seeds. Negative in (b,d) favors Q-MAC.",
             fontsize=8.5, color="#444444")
    save(fig, output, "qmac_final_maximum" + suffix)
    plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(11.4, 7.9))
    fig.subplots_adjust(left=.09, right=.98, top=.80, bottom=.18, hspace=.54, wspace=.31)
    fig.suptitle("Communication and memory admission" + scope, fontsize=15, y=.98)
    fig.text(.5, .93, f"{len(shown) * len(SEEDS) * len(POLICIES)} shown runs | network transfer counts modelled KV bytes | 8,192 model-MB budget",
             ha="center", fontsize=10)
    for p in POLICIES:
        whiskers(ax[0, 0], p, [stats_from_seeds(new, n, p, "transfer_mb") for n in shown], shown)
    axes_style(ax[0, 0], "(a) Backhaul traffic", "Transferred KV (model MB)", shown)
    paired_whiskers(ax[0, 1], [paired_stats(new, n, "transfer_mb") for n in shown], shown)
    axes_style(ax[0, 1], "(b) Q-MAC − Pallas traffic", "Q-MAC − Pallas (model MB)", shown)
    for p in POLICIES:
        whiskers(ax[1, 0], p, [stats_from_seeds(new, n, p, "memory_defer_attempts")
                            for n in shown], shown)
    axes_style(ax[1, 0], "(c) Admission deferrals", "Deferral attempts per run", shown)
    ax[1, 0].set_yscale("symlog", linthresh=2)
    ax[1, 0].set_yticks([0, 1, 10, 100, 1000, 5000], ["0", "1", "10", "100", "1,000", "5,000"])
    memory_diff = [float(keyed[n, "full"]["memory_peak_actual_target_mb_seed_mean"]) -
                   float(keyed[n, "pallas"]["memory_peak_actual_target_mb_seed_mean"])
                   for n in shown]
    ax[1, 1].axhline(0, color="#666666", linewidth=1, linestyle="--")
    ax[1, 1].plot(shown, memory_diff, color=COLORS["full"], marker="D", markersize=5,
                  linewidth=1.7)
    axes_style(ax[1, 1], "(d) Peak target memory: Q-MAC − Pallas", "Q-MAC − Pallas (model MB)", shown)
    handles, labels = ax[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .885),
               ncol=3, frameon=False)
    fig.text(.09, .045, "Whiskers (a-c): pointwise seed-level 95% t intervals; (b) is paired."
             " (c) uses a symmetric log scale.\n"
             "(d) subtracts seed-mean peaks, with no interval shown; lower backhaul traffic does not imply smaller final KV."
             " Negative in (b,d) favors Q-MAC.", fontsize=8.3, color="#444444")
    save(fig, output, "qmac_final_resources" + suffix)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.5))
    fig.subplots_adjust(left=.09, right=.98, top=.70, bottom=.22, wspace=.30)
    fig.suptitle("Simulator CPU cost after the Q-MAC optimization" + scope, fontsize=15, y=.98)
    fig.text(.5, .88, "Same policies and 50 seeds; measured on one host; CPU time is not added to user wait",
             ha="center", fontsize=10)
    for p in POLICIES:
        whiskers(ax[0], p, [stats_from_seeds(new, n, p, "simulator_cpu_s") for n in shown], shown)
    axes_style(ax[0], "(a) CPU time by policy", "CPU time per run (s)", shown)
    # The old and current runs reuse the same input seed. Timing is measured
    # independently, so the paired interval describes host-side variation.
    old_new = [mean_ci([float(old[n, s, "full"]["simulator_cpu_s"]) -
                        float(new[n, s, "full"]["simulator_cpu_s"]) for s in SEEDS])
               for n in shown]
    paired_whiskers(ax[1], old_new, shown)
    axes_style(ax[1], "(b) CPU saved by optimization", "Prior − optimized CPU (s)", shown)
    ax[1].set_ylim(bottom=0)
    for n, (saved, _, _) in zip(shown, old_new):
        earlier = statistics.mean(float(old[n, s, "full"]["simulator_cpu_s"]) for s in SEEDS)
        now = statistics.mean(float(new[n, s, "full"]["simulator_cpu_s"]) for s in SEEDS)
        ax[1].annotate(f"{100 * (1 - now / earlier):.1f}%", (n, saved),
                       xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5)
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .82),
               ncol=3, frameon=False)
    fig.text(.09, .075, "Points: 50-seed means; whiskers: pointwise 95% t intervals."
             " CPU times are simulator process times, not controller latency or energy.\n"
             "Panel (b) pairs the same seeds across separate measurements; labels are reductions in group means.",
             fontsize=8.3, color="#444444")
    save(fig, output, "qmac_final_cpu" + suffix)
    plt.close(fig)
    if not exclude_36:
        for n in (16, 24):
            render_cohort_snapshot(plt, new, n, output)
    return matplotlib.__version__


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/figures")
    parser.add_argument("--exclude-36", action="store_true",
                        help="write four additional 4–24-user overview figures without the 36-user points")
    args = parser.parse_args(argv)
    current, prior = RESULT_ROOT / CURRENT_ID, RESULT_ROOT / PRIOR_ID
    keyed, new, old, diff = prepare(current, prior)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    version = render(keyed, new, old, diff, output, exclude_36=args.exclude_36)
    inputs = [current / "manifest.json", current / "reports/users_all.json",
              current / "reports/users_all.csv", current / "reports/users_all_seeds.csv",
              current / "reports/users_all_paired.csv", prior / "manifest.json",
              prior / "reports/users_all_seeds.csv"]
    stems = (["qmac_final_wait_u4_24", "qmac_final_maximum_u4_24",
              "qmac_final_resources_u4_24", "qmac_final_cpu_u4_24"] if args.exclude_36 else
             ["qmac_final_wait", "qmac_final_maximum", "qmac_final_resources",
              "qmac_final_cpu", "qmac_final_16_users", "qmac_final_24_users"])
    audit = {"figure_set": stems,
             "new_experiment": CURRENT_ID, "prior_experiment": PRIOR_ID,
             "inputs_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in inputs},
             "plot_source_sha256": sha256(Path(__file__)), "matplotlib": version,
             "rows_checked": len(new), "seeds": len(SEEDS),
             "users_in_experiment": list(COHORTS),
             "users_shown": list(COHORTS[:-1] if args.exclude_36 else COHORTS),
             "statistics": "pointwise 95% t interval over 50 seeds; paired Q-MAC minus Pallas",
             "completion": "16800/16800 moves, no cancellations, pending moves, or memory violation"}
    name = "qmac_final_plot_u4_24_manifest.json" if args.exclude_36 else "qmac_final_plot_manifest.json"
    (output / name).write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Validated {len(new)} seed-policy-condition rows; created {len(stems)} figures as PNG/PDF/SVG in {output}")


if __name__ == "__main__":
    main()
