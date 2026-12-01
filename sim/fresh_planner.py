"""Opt-in planner probes; frozen Full and shared executor are unchanged.

Fresh-window: do not commit to a plan before its existing maximum preparation
window is actionable. This limits stale forecasts, not the execution window.
Observed floor: prefix duration cannot be shorter than the inherited EWMA
throughput estimate. This is a load proxy, NOT an exact FCFS/memory forecast.
All candidates stream suffixes to isolate the two planner changes.
"""
from policies import Coordinated


class FreshPlanner(Coordinated):
    def __init__(self, fresh_window=False, observed_floor=False):
        self.fresh_window = fresh_window
        self.observed_floor = observed_floor
        super().__init__(suffix_mode=False, detour=False,
                         label=f'fresh-planner-{int(fresh_window)}-{int(observed_floor)}-v1')

    def on_step(self, t, dt, users, servers, params, predictions, loads, metrics):
        if self.fresh_window:
            # Preserve predictions for active preparations (lifecycle/cancellation).
            # Include the immediately executable control cycle: the parent may
            # fire up to <dt before the continuous start time.
            predictions = {u.id: predictions[u.id] for u in users
                           if u.id in predictions and
                           (u.prep is not None or
                            predictions[u.id].t_ho - t < self.t_max + dt - 1e-9)}
        return super().on_step(t, dt, users, servers, params, predictions, loads, metrics)

    def _fluid_prefill(self, n_early, n_late, s_bin, L, srv, contended):
        duration, externality, peak = super()._fluid_prefill(
            n_early, n_late, s_bin, L, srv, contended)
        if self.observed_floor:
            # Do not add the two estimates (would double count shared load).
            duration = max(duration, L / self.obs_rp.get(srv.id, srv.prefill_speed))
        return duration, externality, peak
