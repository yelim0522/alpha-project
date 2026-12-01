"""Re-render the two manuscript figures with larger type; no simulations."""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plot_final_qmac_evaluation as final
import plot_qmac_ablation as ablation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/figures/readable"
USERS = (4, 8, 12, 16, 24)


def render(rows, policies, styles, stem, is_ablation):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none",
    })
    # Keep the manuscript's one-row, three-panel layout and original aspect ratios.
    fig, axes = plt.subplots(1, 3, figsize=(8, 3.05 if is_ablation else 2.8))
    fig.subplots_adjust(left=.075, right=.99, bottom=.255,
                        top=.715 if is_ablation else .755, wspace=.48)
    lookup = {(r["cohort_users"], r["policy"], r["metric"]): r for r in rows}
    for ax, (metric, title, ylabel) in zip(axes, ablation.METRICS):
        for policy, (label, color, marker, line) in zip(policies, styles):
            points = [lookup[n, policy, metric] for n in USERS]
            means = [r["mean"] for r in points]
            errors = [[r["mean"] - r["ci95_low"] for r in points],
                      [r["ci95_high"] - r["mean"] for r in points]]
            ax.errorbar(
                USERS, means, yerr=errors, label=label, color=color,
                marker=marker, linestyle=line, markerfacecolor="white",
                markersize=4.4, markeredgewidth=1,
                linewidth=1.6 if policy == "full" else 1.15,
                elinewidth=.65, capsize=1.7,
                zorder=5 if policy == "full" else 3,
            )
        ax.set(ylabel=ylabel, xticks=USERS, xlim=(3, 25))
        ax.set_ylim(bottom=0)
        # Preserve the tick values shown in the submitted manuscript.
        ticks = ([0, 200, 400, 600] if metric == "transfer_mb" else
                 [0, 2, 4] if is_ablation and metric == "cohort_mean_s" else
                 [0, 2, 4, 6, 8] if is_ablation or metric == "cohort_mean_s" else
                 [0, 2, 4, 6])
        ax.set_yticks(ticks)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=6)
        ax.tick_params(labelsize=11.5, length=3, pad=2)
        ax.grid(axis="y", color="#E5E5E5", linewidth=.6)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    order = (0, 3, 1, 4, 2) if is_ablation else (0, 1, 2)
    legend = fig.legend(
        [handles[i] for i in order], [labels[i] for i in order],
        loc="upper center", bbox_to_anchor=(.52, 1.005), ncol=3,
        frameon=False, fontsize=11.5, handlelength=1.7,
        handletextpad=.5, columnspacing=1, labelspacing=.45,
    )
    xlabel = fig.supxlabel("Same-target burst users", y=.13, fontsize=12)
    footer = fig.text(
        .5, .025,
        "50 paired seeds | 8,192 model MB | 2 prior recoveries | Bars: 95% t CI",
        ha="center", fontsize=10.2,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [legend, xlabel, footer]
    for ax in axes:
        texts.extend([ax._left_title, ax.yaxis.label, *ax.get_xticklabels(),
                      *ax.get_yticklabels()])
    frame = fig.bbox
    for artist in texts:
        bounds = artist.get_window_extent(renderer)
        if not (frame.x0 <= bounds.x0 and bounds.x1 <= frame.x1
                and frame.y0 <= bounds.y0 and bounds.y1 <= frame.y1):
            raise AssertionError(f"Clipped label: {artist}")
    # Vector master plus 600-dpi PNG for direct insertion into HWP.
    fig.savefig(OUT / f"{stem}.png", dpi=600, facecolor="white")
    fig.savefig(OUT / f"{stem}.svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)
    with (OUT / f"{stem}_data.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, indexed, _, _ = final.prepare(final.RESULT_ROOT / final.CURRENT_ID,
                                     final.RESULT_ROOT / final.PRIOR_ID)
    policy_rows = []
    for n in USERS:
        for p in final.POLICIES:
            for metric, _, _ in ablation.METRICS:
                mean, low, high = final.stats_from_seeds(indexed, n, p, metric)
                policy_rows.append(dict(cohort_users=n, policy=p, metric=metric,
                                        seeds=50, mean=mean, ci95_low=low,
                                        ci95_high=high))
    ablation_rows = ablation.prepare()
    # Permit floating-point rounding across Python versions, not data changes.
    original = ablation.read_csv(ROOT / "paper/figures/qmac_ablation_compact_data.csv")
    assert len(original) == len(ablation_rows)
    for old, new in zip(original, ablation_rows):
        assert all(math.isclose(float(old[k]), new[k], rel_tol=1e-12, abs_tol=1e-12)
                   for k in ("mean", "ci95_low", "ci95_high"))
    styles = [(final.LABELS[p], final.COLORS[p], final.MARKERS[p], "-")
              for p in final.POLICIES]
    render(policy_rows, final.POLICIES, styles, "figure1_policy_readable", False)
    render(ablation_rows, ablation.POLICIES, ablation.STYLES,
           "figure2_ablation_readable", True)
    (OUT / "manifest.json").write_text(json.dumps({
        "policy_source": final.CURRENT_ID,
        "ablation_source": ablation.IDENTITY,
        "cohorts": USERS,
        "statistics": "unchanged seed means and pointwise 95% t intervals (df=49)",
        "policy_estimates": len(policy_rows),
        "ablation_estimates": len(ablation_rows),
        "style_only": True,
        "png_dpi": 600,
        "original_files_preserved": True,
    }, indent=2) + "\n")
    print(f"Verified 45 policy and 75 ablation estimates; saved to {OUT}")


if __name__ == "__main__":
    main()
