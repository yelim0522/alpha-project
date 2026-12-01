"""Tiny resource-accounting reproductions, NOT policy performance experiments.

Checks the current simulator's snapshot recovery vs persistent boundary path.
Expected defects are recorded as blockers: successful reproduction is not a
claim that the resource model is correct. Never changes old code/results.
"""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))

from coordination_experiment import digest, publish
from environment import CostParams, LinkLoad, Prep, Server, User, advance_preparations
from memory import configure_memory
from metrics import Metrics
from policies import AlwaysTransfer, BoundaryJob, ReactiveHybrid, TurnBoundary
from recovery import handover_gpu_allocation
from run import build_parser, finalize_cfg, run_policy


def server(budget=6000, bandwidth=10):
    return Server(1, 100, 0, 200, 1000, bandwidth, budget, 1)


def user(uid=0, tokens=10000, target=0):
    return User(uid, 0, 0, tokens=tokens, server=target, anchor=0)


def recovery_policy(mode="priority"):
    p = ReactiveHybrid()
    p.recovery_counting = "all-recovery-v2"
    p.recovery_gpu_mode = mode
    return p


def snapshot_control():
    srv, params = server(), CostParams(kv_mb_per_token=1)
    users = [user(i) for i in range(7)]
    for u in users:
        u.prep = Prep(1, 1, 0, 1, 1000, 1000)
    a = handover_gpu_allocation(recovery_policy(), users, users, srv, params, 7)
    assert a.counted_recovery_users == 7
    assert a.v_share * 7 <= 1000 + 1e-8
    return dict(code="snapshot_counting", status="local_invariant_passed",
                users_counted=7, cohort_rate=a.v_share * 7, capacity=1000)


def overlapping_recoveries():
    srv, params, policy = server(bandwidth=1), CostParams(kv_mb_per_token=1), recovery_policy()
    a, b = user(0, 1000), user(1, 1000)
    first = handover_gpu_allocation(policy, [a, b], [a], srv, params, 0)
    decision = policy.plan_handover(a, srv, params, first.v_share, 1, False, None, 0)
    # Match run_policy: move anchor immediately and retain only a clock gate.
    a.anchor = a.server = 1
    a.recovery_until_s = decision.sit
    second_t = .25
    second = handover_gpu_allocation(policy, [a, b], [b], srv, params, 1)
    assert decision.recompute_tokens / first.v_share > second_t
    assert second.counted_recovery_users == 1
    assert first.v_share + second.v_share > 1000
    return dict(code="ongoing_recovery_not_counted", status="blocker_reproduced",
                first_gpu_work_tokens=decision.recompute_tokens,
                first_compute_duration_s=decision.recompute_tokens / first.v_share,
                second_arrival_s=second_t, second_snapshot_count=second.counted_recovery_users,
                overlapping_assigned_rates=first.v_share + second.v_share, capacity=1000)


def simultaneous_preparation(mode):
    srv, params, policy = server(), CostParams(kv_mb_per_token=1), recovery_policy(mode)
    arriving, background = user(0), user(1)
    background.prep = Prep(1, 1, 0, 10, 10000, 10000)
    allocation = handover_gpu_allocation(policy, [arriving, background], [arriving], srv, params, 1)
    decision = policy.plan_handover(arriving, srv, params, allocation.v_share, 10, False, None, 0)
    dt = .5
    assert decision.recompute_tokens / allocation.v_share > dt
    before = background.prep.prefix_remaining
    advance_preparations([arriving, background], {1: srv}, params, 0, dt)
    prep_done = before - background.prep.prefix_remaining
    implied_recovery = allocation.v_share * dt
    assert prep_done + implied_recovery > 1000 * dt
    return dict(code="recovery_prep_double_budget_" + mode, status="blocker_reproduced",
                step_s=dt, actual_preparation_tokens=prep_done,
                recovery_tokens_implied_by_rate=implied_recovery,
                combined_tokens=prep_done + implied_recovery, step_capacity_tokens=1000 * dt)


class TransferProbe(AlwaysTransfer):
    def reset(self):
        self.booked = []

    def on_step(self, t, dt, users, servers, params, predictions, loads, metrics):
        self.booked.append(dict(t=t, sent_mb=loads[1].sent_mb))


def instantaneous_transfer_booking():
    cfg = finalize_cfg(build_parser().parse_args(["--users", "1", "--servers", "2"]))
    cfg.dt, cfg.steps, cfg.kv_mb_per_token = .5, 2, 1
    cfg.seed = 0
    left = Server(0, 0, 0, 200, 1000, 1, 6000, 1)
    right = server(bandwidth=1)

    def snap(x):
        return (x, 0, 0, 0, 10, False, 0, 0, 0, 0, False, 0, 0)
    policy = TransferProbe()
    result = run_policy(policy, cfg, [left, right], [([snap(0)], {}), ([snap(100)], {})])
    charged = policy.booked[1]["sent_mb"]
    assert charged == 10 and charged > right.backhaul_bw * cfg.dt
    assert result["sit_mean_s"] > 10
    return dict(code="analytic_transfer_booked_immediately", status="blocker_reproduced",
                charged_in_step_mb=charged, step_capacity_mb=.5, analytic_sit_s=result["sit_mean_s"],
                note="This is analytic transfer volume, not measured bytes served in that step.")


def boundary_memory_gap():
    srv, params, policy, metrics = server(budget=0), CostParams(kv_mb_per_token=1), TurnBoundary(), Metrics()
    u = user(target=1)
    u.hops, u.think_remaining_s = 1, 4
    policy.on_step(0, .5, [u], {1: srv}, params, {}, {1: LinkLoad()}, metrics)
    job = policy.jobs[u.id]
    built = (job.prefix_total - job.prefix_remaining) + job.sent_mb
    assert built > srv.vram_budget_mb
    try:
        configure_memory(policy, "reserved", {1: srv}, params, metrics)
    except ValueError as exc:
        error = str(exc)
    else:
        raise AssertionError("Boundary reserved-mode support changed; review this audit")
    return dict(code="boundary_memory_not_admitted", status="blocker_reproduced",
                budget_mb=0, built_destination_kv_mb=built, reserved_mode_error=error)


def boundary_resource_control():
    srv, params, policy = server(), CostParams(kv_mb_per_token=1), TurnBoundary()
    users = [user(i, target=1) for i in range(7)]
    for u in users:
        u.hops, u.think_remaining_s = 1, 4
        policy.jobs[u.id] = BoundaryJob(u.id, 1, 0, 4, 10000, 10000, 100, .075)
    loads = {1: LinkLoad()}
    policy.on_step(0, .5, users, {1: srv}, params, {}, loads, Metrics())
    gpu_done = sum(10000 - j.prefix_remaining for j in policy.jobs.values())
    link_done = sum(j.sent_mb for j in policy.jobs.values())
    assert gpu_done <= 500 + 1e-8 and link_done <= 5 + 1e-8
    assert len(policy.jobs) == 7
    return dict(code="boundary_persistent_service", status="local_invariant_passed",
                gpu_done_tokens=gpu_done, gpu_capacity_tokens=500,
                sent_mb=link_done, link_capacity_mb=5, jobs_remaining=7)


def activation_difference():
    srv, params, policy = server(), CostParams(kv_mb_per_token=1), TurnBoundary()
    users = [user(i, target=1) for i in range(2)]
    for u in users:
        u.hops = 1
        # Same activation duration injected to isolate parallel vs serial logic.
        policy.jobs[u.id] = BoundaryJob(u.id, 1, 0, 0, 0, 0, 0, .32)
    policy.on_step(0, .5, users, {1: srv}, params, {}, {1: LinkLoad()}, Metrics())
    assert not policy.jobs
    assert all(abs(u.boundary_ready_t - .32) < 1e-8 for u in users)
    return dict(code="activation_semantics_differ", status="contract_decision_required",
                boundary_completion_s=[u.boundary_ready_t for u in users],
                prepared_same_step_cost_s=[.32, .32 + params.activation_serial],
                note="Duration/serialization may be intentional, but must be explicit and controlled.")


def source_hashes():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "sim").glob("*.py"))}


def collect():
    checks = [snapshot_control(), overlapping_recoveries(), simultaneous_preparation("priority"),
              simultaneous_preparation("shared"), instantaneous_transfer_booking(),
              boundary_memory_gap(), boundary_resource_control(), activation_difference()]
    blockers = [c["code"] for c in checks if c["status"] != "local_invariant_passed"]
    return dict(schema="common-resource-audit-v1", date="2026-10-07", checks=checks,
                ready_for_fair_figure_revalidation=not blockers, blocking_issues=blockers,
                source_sha256=source_hashes(),
                audit_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                limitations=["Tiny deterministic probes, not scientific performance results.",
                             "Decode and resident KV remain separate from migration budgets.",
                             "Passing reproduction assertions does not repair a reproduced defect."])


def require_ready(report):
    """Gate for a future comparison runner; not wired into historical runners."""
    if report["source_sha256"] != source_hashes():
        raise ValueError("stale resource audit; rerun after source changes")
    if report["blocking_issues"] or not report["ready_for_fair_figure_revalidation"]:
        raise ValueError("fair figure revalidation is not ready: " + ", ".join(report["blocking_issues"]))


def main():
    report = collect()
    out = ROOT / "sim/results/common_resource_audit_v1" / digest(report)[:12]
    path = out / "audit.json"
    content = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text() != content:
            raise ValueError("existing audit differs")
    else:
        publish(path, content)
    print(json.dumps(report["checks"], indent=2))
    print("FAIR COMPARISON READY:", report["ready_for_fair_figure_revalidation"])
    print("Report:", path)


if __name__ == "__main__":
    main()
