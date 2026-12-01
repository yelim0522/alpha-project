"""Explicit GPU accounting at handover for the EDF diagnostic.

legacy-v1 preserves the original formula. all-recovery-v2 counts every arriving
aligned/hybrid request that needs recomputation, including unfinished prepared
requests, and separates background preparations from the arriving cohort.
This remains a snapshot rate model, not a persistent recovery-job simulator.
"""

from dataclasses import dataclass

from environment import edf_key


@dataclass(frozen=True)
class RecoveryGPU:
    counting: str
    mode: str
    gpu_demand_users: int
    counted_recovery_users: int
    background_prefills: int
    counted_background_prefills: int
    v_share: float
    capacity_tokens_s: float


def needs_recovery_gpu(user, target, params, allow_split=True):
    """Demand for the aligned residual/hybrid fallback used by the diagnostic."""
    if user.anchor == target:
        return False
    p = user.prep
    if p is None or p.target != target:
        return user.tokens > 0
    return p.prefix_remaining > 0 or (allow_split and p.unsent_suffix_tokens(params.kv_mb_per_token) > 0)


def handover_gpu_allocation(policy, users, arriving, server, params, prior_prefills):
    mode = getattr(policy, "recovery_gpu_mode", "coupled")
    if mode == "coupled":
        mode = "priority" if policy.order_key is edf_key else "shared"
    if mode not in ("shared", "priority"):
        raise ValueError("unknown recovery GPU mode: " + mode)
    counting = getattr(policy, "recovery_counting", "legacy-v1")
    demand = sum(needs_recovery_gpu(u, server.id, params,
                                   getattr(policy, "recovery_residual_split", False)) for u in arriving)
    if counting == "legacy-v1":
        # Exact original arithmetic, including its prepared-request omission.
        n_recovery = sum(u.prep is None or u.prep.target != server.id for u in arriving)
        background = prior_prefills
    elif counting == "all-recovery-v2":
        n_recovery = demand
        arrivals = {u.id for u in arriving}
        background = sum(
            p.target == server.id and p.prefix_remaining > 0
            for u in users if u.id not in arrivals
            for p in ([u.prep] if u.prep is not None else []) + list(u.hedge_preps.values()))
    else:
        raise ValueError("unknown recovery counting: " + counting)
    counted_background = background if mode == "shared" else 0
    rate = server.prefill_share(n_recovery + counted_background)
    capacity = server.prefill_parallel * server.prefill_speed
    if counting == "all-recovery-v2" and demand * rate > capacity + 1e-8:
        raise AssertionError("recovery cohort was assigned more than GPU capacity")
    return RecoveryGPU(counting, mode, demand, n_recovery, background,
                       counted_background, rate, capacity)
