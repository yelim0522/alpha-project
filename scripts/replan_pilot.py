"""Small, prespecified replan-after-memory-deferral pilot (15 runs).

No production policy replacement. Full vs replan and streaming vs replan-stream
is a 2x2 control, plus early start. Same 192 users, 600 seconds, 6000 MB, seeds
0/1/2, EDF, priority snapshot recovery and all-recovery-v2 as Day 4.
"""
import hashlib
from pathlib import Path

from day4_followup import ROOT, make_policy as control_policy, policy_spec as control_spec
import coordination_experiment as experiment
from environment import edf_key
from policies import Coordinated


class ReplanAfterDeferral(Coordinated):
    """Invalidate a still-unstarted plan after observed prior-cycle rejection.

    Recompute using the unchanged planner at current time/resources. No future
    information, memory priority change, reservation bypass, or task preemption.
    Replanning may postpone a retry; it is not assumed to improve performance.
    """
    def reset(self):
        super().reset()
        self.replan_count = 0
        self.replan_earlier = 0
        self.replan_later = 0

    def on_step(self, t, dt, users, servers, params, predictions, loads, metrics):
        memory = getattr(self, "memory", None)
        rejected = memory.deferred if memory is not None else set()
        removed = {}
        for u in users:
            pred, plan = predictions.get(u.id), self.plans.get(u.id)
            if (u.prep is None and pred is not None and pred.t_ho > t and plan is not None
                    and pred.target != u.anchor and plan["target"] == pred.target
                    and (u.id, u.session, pred.target, False) in rejected):
                removed[u.id] = self.plans.pop(u.id)
                self.replan_count += 1
        super().on_step(t, dt, users, servers, params, predictions, loads, metrics)
        for uid, old in removed.items():
            new = self.plans.get(uid)
            if new is not None:
                self.replan_earlier += new["start"] < old["start"] - 1e-9
                self.replan_later += new["start"] > old["start"] + 1e-9


KEYS = ("early", "full", "no-suffix", "replan-full", "replan-stream")


def make_policy(key, early_seconds=1.0, timing_gap=0.5):
    if key in ("replan-full", "replan-stream"):
        p = ReplanAfterDeferral(suffix_mode=key == "replan-full", detour=False)
        p.order_key = p.planning_order_key = edf_key
        p.recovery_gpu_mode = "priority"
        p.recovery_counting = "all-recovery-v2"
    else:
        p = control_policy(key, early_seconds, timing_gap)
    p.name = "replan-pilot-" + key
    return p


def policy_spec(key, early_seconds=1.0, timing_gap=0.5):
    base = {"replan-full": "full", "replan-stream": "no-suffix"}.get(key, key)
    spec = control_spec(base, early_seconds, timing_gap)
    spec.update(key=key, name="replan-pilot-" + key, diagnosis="replan-pilot-v1",
                replan_after_deferral=key.startswith("replan-"))
    return spec


def report_rows(records):
    rows, summaries, _ = experiment.report_rows(records)
    by_case = {(r["users"], r["seed"], r["policy"]): r for r in rows}
    paired = []
    for users, seed in sorted({(r["users"], r["seed"]) for r in rows}):
        for left, right in (("replan-full", "full"), ("replan-stream", "no-suffix"),
                            ("no-suffix", "full"), ("replan-stream", "replan-full"),
                            ("full", "early"), ("replan-full", "early"),
                            ("replan-stream", "early")):
            a, b = by_case[users, seed, left], by_case[users, seed, right]
            row = dict(users=users, seed=seed, policy=left, reference=right)
            for field in ("sit_mean_s", "sit_p99_s", "prep_rate_pct", "memory_defer_attempts"):
                row[field + "_delta"] = a[field] - b[field]
                row[field + "_ratio"] = a[field] / b[field] if b[field] else None
            paired.append(row)
    return rows, summaries, paired


def instrument(run):
    """Add policy counters without changing simulation/observer decisions."""
    def wrapped(policy, *args, **kwargs):
        result = run(policy, *args, **kwargs)
        for field in ("replan_count", "replan_earlier", "replan_later"):
            result[field] = getattr(policy, field, 0)
        return result
    return wrapped


def main(argv=None):
    parser = experiment.parser()
    parser.description = __doc__
    parser.set_defaults(output_dir=ROOT / "sim/results/replan_pilot_v1")
    args = parser.parse_args(argv)
    if args.suite != "ablation":
        parser.error("pilot uses the fixed ablation suite")
    templates, common, _ = experiment.prepare(args)
    configs = {(t["config"]["users"], t["config"]["seed"]): t["config"] for t in templates}
    specs = {k: policy_spec(k, args.early_seconds, args.timing_gap) for k in KEYS}
    tasks = [dict(id=f"u{u}_s{s}_{key}", config=dict(cfg), policy=specs[key])
             for (u, s), cfg in configs.items() for key in KEYS]
    common["replan_pilot_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    common["day4_driver_sha256"] = hashlib.sha256((ROOT / "scripts/day4_followup.py").read_bytes()).hexdigest()
    print(f"Replan pilot: {len(tasks)} runs, users={args.users}, seeds={args.seeds}, "
          f"memory={args.vram_mb:g} MB; fixed EDF/priority/all-recovery-v2")
    if not args.execute:
        print("DRY RUN: no simulation or result files created. Add --execute.")
        return 0
    args.suite = "replan-pilot"
    original_run = experiment.run_policy
    try:
        # execute's engine binding is restored even on failure. Only add counters
        # to the returned metrics; original run_policy remains unchanged.
        experiment.run_policy = instrument(original_run)
        experiment.execute(args, tasks, common, specs, policy_factory=make_policy,
                           report_builder=report_rows)
    finally:
        experiment.run_policy = original_run
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
