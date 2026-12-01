"""Candidate suffix rule; preserve the frozen Coordinated implementation.

Deferral is allowed only if it strictly lowers the planner's predicted total
handover interruption. A utilization threshold alone cannot force deferral.
The inherited prefix/link estimates remain approximations (not a queue replay).
"""
from environment import handover_delay
from policies import Coordinated, _split_suffix


def defer_improves_interruption(prefix_overrun, stream_residual, defer_residual):
    """Prefer streaming on ties, including when prefix work dominates both."""
    return max(prefix_overrun, defer_residual) + 1e-9 < max(prefix_overrun, stream_residual)


class CostGuardedCoordinated(Coordinated):
    def __init__(self, **kwargs):
        kwargs.setdefault('detour', False)
        kwargs.setdefault('label', 'coord-suffix-cost-guard-v1')
        super().__init__(**kwargs)

    def _cost_k(self, tw, t_remain, K, srv, occ, s_bin, params, contended):
        # Keep the original prefix forecast, bandwidth proxy, objective and
        # externality unchanged. Only the suffix decision differs. Mirroring
        # this small calculation avoids changing the frozen baseline source.
        c, rd, T0 = params.kv_mb_per_token, params.decode_rate, params.activation_latency_proactive
        L_hist = K + rd * (t_remain - tw)
        if self.planned_k:
            T_hist, T_ext, k = self._fluid_prefill(occ[0], occ[1], s_bin, L_hist, srv, contended)
            rp = L_hist / T_hist
        else:
            rp, k = self.obs_rp[srv.id], 1
            T_hist, T_ext = L_hist / rp, 0.0
        bw = srv.backhaul_bw / k if self.planned_k else self.obs_bw[srv.id]
        T_res_stream = max(0.0, rd * tw * c / bw - tw)
        T_res, stream = T_res_stream, True
        if self.suffix_mode and contended:
            T_res_defer = handover_delay(*_split_suffix(rd * tw, c, rp, bw), c, rp, bw)
            if defer_improves_interruption(max(0.0, T_hist-tw), T_res_stream, T_res_defer):
                T_res, stream = T_res_defer, False
        T_sit = T0 + max(0.0, T_hist-tw, T_res)
        T_early = max(0.0, tw-T_hist)
        J = self.alpha*T_sit + (1-self.alpha)*T_early
        if self.social:
            J += self.beta*T_ext
        return J, stream, T_hist
