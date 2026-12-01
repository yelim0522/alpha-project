"""Day-3 controls. These are simulator approximations, not the original systems.

Keep legacy factories untouched. All variants here use FCFS/streaming unless
the registry explicitly enables another component; all except P0 share the
same residual split and reactive fallback. Reserved-v1 is enforced by the runner.
"""

import math

from environment import fcfs_key
from policies import Coordinated, PallasApprox


class PallasAligned(PallasApprox):
    name = "pallas-aligned-v1"
    recovery_residual_split = True

    def plan_handover(self, user, dst, params, v_share, bw_share, is_pingpong, predicted, t):
        if user.prep is not None and user.prep.target == dst.id:
            return self._residual(user, dst, params, v_share, bw_share, allow_split=True)
        return self._reactive(user, dst, params, v_share, bw_share, "hybrid")


class EarlyStart(PallasAligned):
    name = "pallas-early-v1"

    def __init__(self, early_seconds=1.0, **kwargs):
        if not math.isfinite(early_seconds) or early_seconds < 0:
            raise ValueError("early_seconds must be finite and non-negative")
        self.early_seconds = early_seconds
        super().__init__(**kwargs)

    def _select_window(self, t_remain, K, rp, bw, params):
        base = super()._select_window(t_remain, K, rp, bw, params)
        return min(base + self.early_seconds, self.t_max, t_remain)


def trigger_cycle(start, t, dt):
    """Same early-by-<dt execution convention as Pallas._fire_now.

    Compare executable control cycles, not sub-cycle timestamps which would
    collapse into the same trigger when dt exceeds the window grid.
    """
    return t + max(0, math.floor((start - t + 1e-9) / dt)) * dt


class TimingOnly(Coordinated):
    """Sticky, deadline-ordered start spacing, without resource occupancy.

    Choose the latest independent Pallas window whose execution cycle is at
    least gap seconds from starts at the same target. Only move starts earlier,
    within the common maximum window. If no slot fits, keep the independent
    start (allow overlap); never deny a user just to enforce spacing.

    Active starts and kept plans provide timestamps only. Prefix duration,
    current GPU queues, bandwidth occupancy and other users' deadlines do not
    enter the spacing decision. EWMA rates still select the independent window.
    The shared lifecycle is inherited from Coordinated with every feature off.
    """

    name = "timing-only-v1"

    def __init__(self, gap=0.5, **kwargs):
        if not math.isfinite(gap) or gap < 0:
            raise ValueError("gap must be finite and non-negative")
        self.gap = gap
        super().__init__(planned_k=False, social=False, suffix_mode=False,
                         edf=False, detour=False, **kwargs)

    def reset(self):
        super().reset()
        self.spacing_fallbacks = 0
        self.spacing_shifts = 0

    def _plan_target(self, srv, cands, active, kept, t, dt, params):
        starts = [p.trigger_t for p in active]
        starts += [trigger_cycle(pl["start"], t, dt) for pl in kept]
        plans, triggers = {}, []
        for u, pred in sorted(cands, key=lambda up: (up[1].t_ho, up[0].id)):
            remaining = pred.t_ho - t
            if remaining <= 0:
                continue
            base = PallasApprox._select_window(
                self, remaining, u.tokens, self.obs_rp[srv.id],
                self.obs_bw[srv.id], params)
            chosen = base
            candidates = [w for w in self._windows(min(self.t_max, remaining))
                          if w >= base - 1e-9]
            for w in candidates:
                cycle = trigger_cycle(pred.t_ho - w, t, dt)
                if all(abs(cycle - other) >= self.gap - 1e-9 for other in starts):
                    chosen = w
                    break
            else:
                self.spacing_fallbacks += 1
            self.spacing_shifts += int(chosen > base + 1e-9)
            start = pred.t_ho - chosen
            starts.append(trigger_cycle(start, t, dt))
            # dur is diagnostic only: this planner never uses occupied intervals.
            dur = (u.tokens + params.decode_rate * (remaining - chosen)) / self.obs_rp[srv.id]
            plans[u.id] = dict(target=srv.id, t_ho=pred.t_ho, start=start,
                               tw=chosen, dur=dur, stream=True)
            if self._fire_now(remaining, chosen, dt):
                triggers.append((u, True))
        return plans, triggers


MAIN = ("p1", "early", "timing", "full")
# suffix == Full minus EDF, so do not run the same policy under another label.
DETAIL = ("p0", "p1", "early", "timing", "sticky", "occupancy", "social",
          "suffix", "full", "no-occupancy", "no-social", "no-suffix")
COORD_FLAGS = {
    "sticky": (False, False, False, False),
    "occupancy": (True, False, False, False),
    "social": (True, True, False, False),
    "suffix": (True, True, True, False),
    "full": (True, True, True, True),
    "no-occupancy": (False, True, True, True),
    "no-social": (True, False, True, True),
    "no-suffix": (True, True, False, True),
}


def make_policy(key, early_seconds=1.0, timing_gap=0.5):
    if key == "p0":
        return PallasApprox(label="pallas-original-reserved-v1")
    if key == "p1":
        return PallasAligned()
    if key == "early":
        return EarlyStart(early_seconds=early_seconds)
    if key == "timing":
        return TimingOnly(gap=timing_gap)
    if key not in COORD_FLAGS:
        raise ValueError("unknown coordination policy: " + key)
    planned, social, suffix, edf = COORD_FLAGS[key]
    return Coordinated(planned_k=planned, social=social, suffix_mode=suffix,
                       edf=edf, detour=False, label="coord-" + key + "-v1")


def policy_spec(key, early_seconds=1.0, timing_gap=0.5):
    """Serializable settings used in manifests and resume identity checks."""
    p = make_policy(key, early_seconds, timing_gap)
    return dict(key=key, name=p.name, residual_split=key != "p0",
                fallback="reactive-hybrid", detour=False, memory_mode="reserved",
                sticky_plans=hasattr(p, "plans"),
                planned_gpu=getattr(p, "planned_k", False),
                externality=getattr(p, "social", False),
                suffix_choice=getattr(p, "suffix_mode", False),
                gpu_order="FCFS" if p.order_key is fcfs_key else "EDF",
                early_seconds=getattr(p, "early_seconds", 0.0),
                timing_gap=getattr(p, "gap", 0.0), alpha=p.alpha,
                beta=getattr(p, "beta", 0.0), t_max=p.t_max,
                window_grid=p.grid, ewma=p.ewma,
                stream_util=getattr(p, "stream_util", None))
