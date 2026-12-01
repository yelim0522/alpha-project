"""Separate preparation timing, queue discipline, and handover GPU accounting.

Dry-run/list only by default. Users explicitly start simulation with --execute.
  python3 sim/edf_diagnosis.py
  python3 sim/edf_diagnosis.py --execute
  python3 sim/edf_diagnosis.py --stage full --execute --resume

core: 4 timing policies x 2 preparation orders x 2 recovery modes x 3 seeds = 48.
full: 2 planner models x 2 preparation orders x 2 recovery modes + 2 legacy
references, each with 3 seeds = 30. All use the same 192-user default scenario.
"""

import argparse

import coordination_experiment as experiment
from coordination_policies import make_policy as original_policy, policy_spec as original_spec
from environment import edf_key, fcfs_key


def recipes():
    controls = {}
    for base in ("p1", "early", "sticky", "timing"):
        for gpu in ("fcfs", "edf"):
            for recovery in ("shared", "priority"):
                key = f"{base}_{gpu}_{recovery}"
                controls[key] = dict(stage="core", base=base, gpu=gpu, recovery=recovery,
                                     planner=None, counting="all-recovery-v2")
    for planner in ("fcfs", "edf"):
        for gpu in ("fcfs", "edf"):
            for recovery in ("shared", "priority"):
                key = f"full_plan-{planner}_gpu-{gpu}_{recovery}"
                controls[key] = dict(stage="full", base="full", gpu=gpu, recovery=recovery,
                                     planner=planner, counting="all-recovery-v2")
    controls["legacy-p1"] = dict(stage="full", base="p1", gpu="fcfs", recovery="shared",
                                  planner=None, counting="legacy-v1")
    controls["legacy-full"] = dict(stage="full", base="full", gpu="edf", recovery="priority",
                                    planner="edf", counting="legacy-v1")
    return controls


RECIPES = recipes()


def make_policy(key, early_seconds=1.0, timing_gap=0.5):
    if key not in RECIPES:
        raise ValueError("unknown EDF diagnostic policy: " + key)
    recipe = RECIPES[key]
    policy = original_policy(recipe["base"], early_seconds, timing_gap)
    policy.order_key = edf_key if recipe["gpu"] == "edf" else fcfs_key
    if recipe["planner"] is not None:
        policy.planning_order_key = edf_key if recipe["planner"] == "edf" else fcfs_key
    policy.recovery_gpu_mode = recipe["recovery"]
    policy.recovery_counting = recipe["counting"]
    policy.name = "edfdiag-" + key
    return policy


def policy_spec(key, early_seconds=1.0, timing_gap=0.5):
    recipe = RECIPES[key]
    spec = original_spec(recipe["base"], early_seconds, timing_gap)
    spec.update(key=key, name="edfdiag-" + key, base_policy=recipe["base"],
                gpu_order=recipe["gpu"].upper(), planning_gpu_order=recipe["planner"],
                recovery_gpu_mode=recipe["recovery"], recovery_counting=recipe["counting"],
                diagnostic_version="edf-diagnosis-v2")
    return spec


def parser():
    ap = experiment.parser()
    ap.description = __doc__
    ap.formatter_class = argparse.RawDescriptionHelpFormatter
    ap.set_defaults(output_dir=experiment.ROOT / "results/edf_diagnosis_v2")
    ap.add_argument("--stage", choices=("core", "full", "all"), default="core")
    return ap


def prepare(args):
    if args.suite != "ablation":
        raise ValueError("EDF diagnostic uses --stage core/full/all at --users; do not use --suite users")
    templates, common, _ = experiment.prepare(args)
    specs = {key: policy_spec(key, args.early_seconds, args.timing_gap) for key in RECIPES}
    cases = {}
    for task in templates:
        cfg = task["config"]
        cases[(cfg["users"], cfg["seed"])] = cfg
    keys = [key for key, recipe in RECIPES.items()
            if args.stage == "all" or recipe["stage"] == args.stage]
    tasks = [dict(id=f"u{users}_s{seed}_{key}", config=dict(cfg), policy=specs[key])
             for (users, seed), cfg in cases.items() for key in keys]
    return tasks, common, specs


def contrasts():
    """Each contrast changes one explicit factor; package comparisons are labelled."""
    out = []
    for base in ("p1", "early", "sticky", "timing"):
        for recovery in ("shared", "priority"):
            out.append(("prep-order", f"{base}_edf_{recovery}", f"{base}_fcfs_{recovery}"))
        for gpu in ("fcfs", "edf"):
            out.append(("recovery-priority", f"{base}_{gpu}_priority", f"{base}_{gpu}_shared"))
    for gpu in ("fcfs", "edf"):
        for recovery in ("shared", "priority"):
            for factor, left, right in (("timing-spacing", "timing", "sticky"),
                                        ("fixed-early", "early", "p1"),
                                        ("plan-retention", "sticky", "p1"),
                                        ("spacing-vs-early-package", "timing", "early")):
                out.append((factor, f"{left}_{gpu}_{recovery}", f"{right}_{gpu}_{recovery}"))
    for planner in ("fcfs", "edf"):
        for recovery in ("shared", "priority"):
            out.append(("prep-order", f"full_plan-{planner}_gpu-edf_{recovery}",
                        f"full_plan-{planner}_gpu-fcfs_{recovery}"))
        for gpu in ("fcfs", "edf"):
            out.append(("recovery-priority", f"full_plan-{planner}_gpu-{gpu}_priority",
                        f"full_plan-{planner}_gpu-{gpu}_shared"))
    for gpu in ("fcfs", "edf"):
        for recovery in ("shared", "priority"):
            out.append(("planner-model", f"full_plan-edf_gpu-{gpu}_{recovery}",
                        f"full_plan-fcfs_gpu-{gpu}_{recovery}"))
            out.append(("full-package", f"full_plan-{gpu}_gpu-{gpu}_{recovery}",
                        f"p1_{gpu}_{recovery}"))
    out += [("counting-correction", "p1_fcfs_shared", "legacy-p1"),
            ("counting-correction", "full_plan-edf_gpu-edf_priority", "legacy-full")]
    return out


METRICS = ("sit_mean_s", "sit_p99_s", "prep_streams_peak", "memory_defer_attempts",
           "memory_unused_reserved_mb_s", "recovery_gpu_peak_demand_rate_ratio")


def report_rows(records):
    rows, summaries, _ = experiment.report_rows(records)
    indexed = {(r["users"], r["seed"], r["policy"]): r for r in rows}
    cases = sorted({(r["users"], r["seed"]) for r in rows})
    for row in rows + summaries:
        recipe = RECIPES[row["policy"]]
        row.update(base_policy=recipe["base"], prep_order=recipe["gpu"],
                   recovery_mode=recipe["recovery"], recovery_counting=recipe["counting"],
                   planner_order=recipe["planner"])
    paired = []
    for users, seed in cases:
        for factor, left, right in contrasts():
            a, b = indexed.get((users, seed, left)), indexed.get((users, seed, right))
            if a is None or b is None:
                continue
            row = dict(users=users, seed=seed, factor=factor, policy=left, reference=right)
            for metric in METRICS:
                row[metric + "_delta"] = a[metric] - b[metric]
                row[metric + "_ratio"] = a[metric] / b[metric] if b[metric] != 0 else None
            paired.append(row)
        # Does the timing-spacing effect change when preparation order changes?
        for recovery in ("shared", "priority"):
            keys = [f"{base}_{gpu}_{recovery}" for gpu in ("edf", "fcfs")
                    for base in ("timing", "sticky")]
            operands = [indexed.get((users, seed, key)) for key in keys]
            if any(r is None for r in operands):
                continue
            a, b, c, d = operands
            row = dict(users=users, seed=seed, factor="timing-by-prep-order-interaction",
                       policy="timing-minus-sticky", reference="EDF-minus-FCFS",
                       recovery_mode=recovery)
            for metric in METRICS:
                row[metric + "_delta"] = (a[metric] - b[metric]) - (c[metric] - d[metric])
                row[metric + "_ratio"] = None
            paired.append(row)
    return rows, summaries, paired


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    try:
        tasks, common, specs = prepare(args)
        print(f"EDF diagnostic stage={args.stage}: {len(tasks)} runs, "
              f"users={args.users}, seeds={args.seeds}, memory=reserved")
        print("New policies: all-recovery-v2 counting; legacy-* are reproduction references only.")
        for key in dict.fromkeys(task["policy"]["key"] for task in tasks):
            print("  " + key)
        if not args.execute:
            print("DRY RUN: no trace, simulation, or result files created. Add --execute to run.")
            return 0
        args.suite = "edf-" + args.stage
        # Include completed core records in a full-stage report (and vice versa),
        # so package/counting contrasts are available without rerunning policies.
        selected = {task["id"] for task in tasks}
        templates = {(task["config"]["users"], task["config"]["seed"]): task["config"]
                     for task in tasks}
        if args.resume:
            for (users, seed), cfg in templates.items():
                for key in RECIPES:
                    run_id = f"u{users}_s{seed}_{key}"
                    if run_id not in selected and (args.output_dir / "runs" / (run_id + ".json")).exists():
                        tasks.append(dict(id=run_id, config=dict(cfg), policy=specs[key]))
        experiment.execute(args, tasks, common, specs,
                           policy_factory=make_policy, report_builder=report_rows)
    except (ValueError, OSError, KeyError) as exc:
        ap.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
