"""Day-4 diagnostic interventions, not a tuned replacement algorithm.

All policies use EDF preparation, priority snapshot recovery, all-recovery-v2,
and the same reserved memory rule. Base: 5 policies x 3 seeds. Capacity:
early/full x 3 seeds with 12000 MB instead of 6000 MB. Default is list-only.
Kept outside sim/ so the completed EDF experiment's source identity is intact.
"""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))

import coordination_experiment as experiment
from coordination_policies import make_policy as original_policy, policy_spec as original_spec
from environment import edf_key

KEYS = ("early", "full", "no-occupancy", "no-social", "no-suffix")


def make_policy(key, early_seconds=1.0, timing_gap=0.5):
    policy = original_policy(key, early_seconds, timing_gap)
    policy.order_key = edf_key
    policy.planning_order_key = edf_key
    policy.recovery_gpu_mode = "priority"
    policy.recovery_counting = "all-recovery-v2"
    policy.name = "day4-" + key
    return policy


def policy_spec(key, early_seconds=1.0, timing_gap=0.5):
    spec = original_spec(key, early_seconds, timing_gap)
    spec.update(name="day4-" + key, gpu_order="EDF", planning_gpu_order="edf",
                recovery_gpu_mode="priority", recovery_counting="all-recovery-v2",
                diagnosis="day4-cause-v1")
    return spec


def prepare(args):
    templates, common, _ = experiment.prepare(args)
    cases = {(t["config"]["users"], t["config"]["seed"]): t["config"] for t in templates}
    specs = {k: policy_spec(k, args.early_seconds, args.timing_gap) for k in KEYS}
    keys = KEYS if args.part == "base" else ("early", "full")
    tasks = [dict(id=f"u{users}_s{seed}_{key}", config=dict(cfg), policy=specs[key])
             for (users, seed), cfg in cases.items() for key in keys]
    common["day4_driver_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return tasks, common, specs


def main(argv=None):
    parser = experiment.parser()
    parser.description = __doc__
    parser.set_defaults(output_dir=ROOT / "sim/results/day4_cause_v1")
    parser.add_argument("--part", choices=("base", "capacity"), default="base")
    args = parser.parse_args(argv)
    if args.suite != "ablation":
        parser.error("use the fixed ablation suite for this diagnostic")
    # Two separate calls/output directories ensure capacity-specific Server
    # objects are rebuilt; a cached user/seed trace must not cache old VRAM.
    args.vram_mb = 6000.0 if args.part == "base" else 12000.0
    args.output_dir = args.output_dir / args.part
    tasks, common, specs = prepare(args)
    print(f"Day4 {args.part}: {len(tasks)} runs, VRAM={args.vram_mb:g} MB; "
          "EDF + priority + all-recovery-v2")
    print("Policies: " + ", ".join(dict.fromkeys(t["policy"]["key"] for t in tasks)))
    if not args.execute:
        print("DRY RUN: no simulation or result files created. Add --execute.")
        return 0
    args.suite = "day4-" + args.part
    experiment.execute(args, tasks, common, specs, policy_factory=make_policy)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
