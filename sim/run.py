"""Entry point: builds a scenario, precomputes one shared mobility/token/prediction
trace, then replays it under every policy for a paired comparison.

Run:  python3 run.py
      python3 run.py --mobility rwp                 # independent users
      python3 run.py --users 128 --group 16         # denser platoons (herding up)
      python3 run.py --sweep-users 32,64,128,192    # density sweep
      python3 run.py --controlled                   # Pallas re-tuning variants
      python3 run.py --ablation                     # coordinated mechanism ladder
      python3 run.py --model qwen14b --seeds 5      # other model preset, seed average
Model presets (c, prefill rate, decode rate, T0) are calibrated to the numbers
published for Pallas; see environment.MODEL_PRESETS and reproduce_pallas.py.
"""

import argparse
import random
import math
from typing import Dict, List

from environment import (
    Server, User, CostParams, LinkLoad, MODEL_PRESETS, nearest_server, advance_preparations,
)
from mobility import RandomWaypoint, GroupFlow
from metrics import Metrics
from policies import (all_policies, ablation_ladder, PallasApprox, Coordinated,
                      HedgedPallas, TurnBoundary, Decision)
from prediction import predict_all
from memory import configure_memory
from recovery import handover_gpu_allocation


def make_params(cfg) -> CostParams:
    return CostParams(kv_mb_per_token=cfg.kv_mb_per_token, decode_rate=cfg.decode_rate,
                      activation_latency=cfg.t0_reactive,
                      activation_latency_proactive=cfg.t0_proactive,
                      activation_serial=cfg.activation_serial, itl_base_ms=cfg.itl_ms)


def build_servers(cfg, rng) -> List[Server]:
    m = cfg.servers
    cols = int(m ** 0.5 + 0.999) or 1
    rows = (m + cols - 1) // cols
    servers, idx = [], 0
    for r in range(rows):
        for c in range(cols):
            if idx >= m:
                break
            servers.append(Server(idx, (c + 0.5) * cfg.width / cols, (r + 0.5) * cfg.height / rows,
                                  cfg.coverage, cfg.prefill_speed, cfg.backhaul_bw, cfg.vram_mb,
                                  cfg.prefill_parallel))
            idx += 1
    return servers


def precompute_trace(cfg, servers):
    """Identical per-step positions, token counts and predictions for all policies."""
    rng = random.Random(cfg.seed)
    if cfg.mobility == "flow":
        mob = GroupFlow(cfg.width, cfg.height, cfg.speed, rng, group_size=cfg.group)
    else:
        mob = RandomWaypoint(cfg.width, cfg.height, cfg.speed, rng)
    users = [User(id=i, x=rng.uniform(0, cfg.width), y=rng.uniform(0, cfg.height),
                  tokens=rng.uniform(cfg.min_context, cfg.max_context * 0.7))
             for i in range(cfg.users)]
    if getattr(cfg, "turn_model", False):
        for u in users:
            _reset_conversation(u, cfg, rng, random_phase=True)
    pred_rng = random.Random(cfg.seed + 7)
    trace = []
    for t_idx in range(cfg.steps):
        t = t_idx * cfg.dt
        snapshot = []
        for u in users:
            mob.step(u, cfg.dt)
            if u.respawned:
                # New session for a user re-entering the area.
                u.tokens = rng.uniform(cfg.min_context, cfg.max_context * 0.7)
                if getattr(cfg, "turn_model", False):
                    _reset_conversation(u, cfg, rng, random_phase=True)
            before_tokens = u.tokens
            if getattr(cfg, "turn_model", False):
                _advance_conversation(u, cfg, cfg.dt)
                generated = max(0.0, u.tokens - before_tokens)
            else:
                u.tokens = min(cfg.max_context, u.tokens + cfg.decode_rate * cfg.dt)
                generated = -1.0
            u.server = nearest_server(u, servers).id
            snapshot.append((u.x, u.y, u.vx, u.vy, u.tokens, u.respawned,
                             u.turn_remaining_s, u.think_remaining_s, u.next_think_s,
                             generated, u.boundary_crossed_step, u.boundary_gap_s,
                             u.boundary_offset_s))
            u.respawned = False
        preds = predict_all(users, servers, t, cfg.pred_horizon, cfg.pred_step, pred_rng,
                            cfg.pred_speed_noise, cfg.pred_heading_noise,
                            getattr(cfg, "pred_candidates", 1),
                            getattr(cfg, "pred_samples", 1))
        trace.append((snapshot, preds))
    return trace


def _reset_conversation(user, cfg, rng, random_phase=False):
    """Initialise the optional fixed-length generation/think cycle."""
    gen_s = cfg.turn_output_tokens / cfg.decode_rate
    think_s = cfg.think_time
    phase = rng.uniform(0.0, gen_s + think_s) if random_phase else 0.0
    if phase < gen_s:
        user.turn_remaining_s = gen_s - phase
        user.think_remaining_s = 0.0
    else:
        user.turn_remaining_s = 0.0
        user.think_remaining_s = gen_s + think_s - phase
    user.next_think_s = think_s


def _advance_conversation(user, cfg, dt):
    """Advance one user's generation/think cycle without policy-dependent timing."""
    user.boundary_crossed_step = False
    user.boundary_gap_s = 0.0
    user.boundary_offset_s = 0.0
    remaining = dt
    while remaining > 1e-9:
        if user.turn_remaining_s > 1e-9:
            step = min(remaining, user.turn_remaining_s)
            user.tokens = min(cfg.max_context, user.tokens + cfg.decode_rate * step)
            user.turn_remaining_s -= step
            remaining -= step
            if user.turn_remaining_s <= 1e-9:
                user.turn_remaining_s = 0.0
                user.think_remaining_s = user.next_think_s
                user.boundary_crossed_step = True
                user.boundary_gap_s = user.next_think_s
                user.boundary_offset_s = dt - remaining
        else:
            step = min(remaining, user.think_remaining_s)
            user.think_remaining_s -= step
            remaining -= step
            if user.think_remaining_s <= 1e-9:
                user.think_remaining_s = 0.0
                user.turn_remaining_s = cfg.turn_output_tokens / cfg.decode_rate


def run_policy(policy, cfg, server_list, trace, observer=None) -> dict:
    if getattr(cfg, 'resource_engine', 'snapshot') == 'unified-v3':
        if observer is not None:
            raise ValueError('legacy observer is not compatible with unified-v3; use its audit output')
        from unified_run import run_unified_policy
        return run_unified_policy(policy, cfg, server_list, trace)
    policy.reset()
    policy.unified_memory_admission = False
    servers: Dict[int, Server] = {s.id: s for s in server_list}
    params = make_params(cfg)
    users = [User(id=i, x=0.0, y=0.0) for i in range(cfg.users)]
    metrics = Metrics()
    memory = configure_memory(policy, getattr(cfg, 'memory_mode', 'legacy'),
                              servers, params, metrics)
    clock = None
    if getattr(cfg, "conversation_clock", "trace") == "closed-loop":
        from conversation import ConversationClock
        clock = ConversationClock(cfg, metrics)
    prev_loads = {sid: LinkLoad() for sid in servers}
    prev_preds: dict = {}
    c = params.kv_mb_per_token

    for t_idx, (snap, preds) in enumerate(trace):
        t = t_idx * cfg.dt
        pending: Dict[int, list] = {}
        for u, (x, y, vx, vy, tokens, respawned, turn_left, think_left, next_think,
                generated, boundary_crossed, boundary_gap, boundary_offset) in zip(users, snap):
            u.x, u.y, u.vx, u.vy = x, y, vx, vy
            if clock is None:
                u.tokens = tokens
                u.turn_remaining_s, u.think_remaining_s = turn_left, think_left
                u.next_think_s = next_think
                u.generated_tokens_step = generated
                u.boundary_crossed_step, u.boundary_gap_s = boundary_crossed, boundary_gap
                u.boundary_offset_s = boundary_offset
            elif u.server == -1 or respawned:
                u.tokens = tokens - max(0.0, generated)
                clock.reset_user(u)
            else:
                clock.sync(u)
            here = nearest_server(u, servers.values())
            if u.server == -1 or respawned:
                # Fresh session: state is born at the serving server, nothing to migrate.
                if memory is not None:
                    for prep in ([u.prep] if u.prep is not None else []) + list(u.hedge_preps.values()):
                        metrics.record_cancel(prep, c)
                    u.session += 1
                    if hasattr(policy, 'plans'):
                        policy.plans.pop(u.id, None)
                if u.prep is not None:
                    u.prep, u.epoch = None, u.epoch + 1
                u.hedge_preps.clear()
                u.server = u.anchor = here.id
                u.hops = 0
                u.history = [(here.id, t)]
            elif here.id != u.server:
                pending.setdefault(here.id, []).append((u, here))

        # 1) Resolve handovers detected at this step. The decision uses the prediction
        #    issued *before* the crossing (prev_preds) and the resource state carried
        #    over from the previous cycle, i.e. what the target actually sees now.
        loads = {sid: LinkLoad() for sid in servers}
        for sid, lst in pending.items():
            srv, ld, bg = servers[sid], loads[sid], prev_loads[sid]
            for u, dst in lst:
                policy.prepare_handover(u, dst, params, metrics, t)
            n_rec = len(lst)
            # Default policies retain the original v1 arithmetic. Diagnostic
            # policies explicitly select counting and background sharing modes.
            allocation = handover_gpu_allocation(policy, users, [u for u, _ in lst],
                                                  srv, params, bg.prefills)
            v_share = allocation.v_share
            if observer is not None:
                observer.recovery_allocation(t, srv.id, allocation)
            bw_share = srv.backhaul_bw / max(1, n_rec + bg.streams)
            activations = 0
            for u, dst in lst:
                is_pingpong = any(s == dst.id and t - ts <= cfg.pingpong_window
                                  for s, ts in u.history[:-1])
                if dst.id == u.anchor:
                    dec = Decision(0.0, 0.0, 0.0, "return", False)
                else:
                    dec = policy.plan_handover(u, dst, params, v_share, bw_share,
                                               is_pingpong, prev_preds.get(u.id), t)
                if dec.used_prep:
                    # Prepared requests are activated one after another at the target.
                    dec.sit += activations * params.activation_serial
                    activations += 1
                early = None
                if u.prep is not None and u.prep.target == dst.id and u.prep.prefix_done_t is not None:
                    early = t - u.prep.prefix_done_t
                metrics.record_handover(dec, is_pingpong, early, u.id)
                if observer is not None:
                    observer.handover(t, u, dst, dec)
                ld.demand_mb += dec.transfer_mb
                ld.sent_mb += dec.transfer_mb
                if dec.transfer_mb > 0:
                    ld.streams += 1
                if dec.recompute_tokens > 0:
                    ld.prefills += 1
                if dec.mode == "migrate":
                    u.anchor, u.hops = dst.id, 0
                    if clock is not None:
                        u.recovery_until_s = max(t, u.recovery_until_s) + dec.sit
                elif dec.mode == "detour":
                    u.hops += 1
                else:
                    u.hops = 0
                if u.prep is not None:
                    if dec.used_prep:
                        u.prep = None
                    else:
                        policy._cancel(u, params, metrics, t)
                u.server = dst.id
                u.history.append((dst.id, t))
                if len(u.history) > 16:
                    u.history.pop(0)

        # 2) Policy control cycle with the fresh predictions, then resource progression.
        if clock is not None:
            clock.account_residence(users, cfg.dt, params)
        if memory is not None:
            memory.sync(users)
        if observer is not None:
            observer.before_policy()
        policy.on_step(t, cfg.dt, users, servers, params, preds, loads, metrics)
        if observer is not None:
            observer.after_policy(t, policy)
        if clock is not None:
            clock.advance(users, policy, t, cfg.dt, params)
        prep_loads = advance_preparations(users, servers, params, t, cfg.dt,
                                          policy.order_key, memory, observer=observer)
        for sid, ld in prep_loads.items():
            tot = loads[sid]
            tot.streams += ld.streams
            tot.prefills += ld.prefills
            tot.demand_mb += ld.demand_mb
            tot.sent_mb += ld.sent_mb

        # 3) Background "settle" migrations (state follows a detoured user) complete
        #    once the prefix is rebuilt; the short deferred suffix is prefilled then.
        for u in users:
            p = u.prep
            if p is not None and p.target == u.server and p.prefix_remaining <= 0:
                v_share = servers[u.server].prefill_share(loads[u.server].prefills + 1)
                sit = params.activation_latency_proactive + p.unsent_suffix_tokens(c) / v_share
                metrics.record_settle(sit, u.id)
                if clock is not None:
                    u.recovery_until_s = max(t + cfg.dt, u.recovery_until_s) + sit
                loads[u.server].prefills += 1
                u.anchor, u.hops, u.prep = u.server, 0, None

        if memory is not None:
            memory.sync(users)
        if clock is None:
            metrics.record_itl(users, params)
        metrics.record_step_load(loads, cfg.dt)
        prev_loads, prev_preds = loads, preds
    policy.finalize(metrics)
    summary = metrics.summary()
    if memory is not None:
        memory.finish(users)
        summary.update(memory.summary())
    if clock is not None:
        summary.update(clock.summary())
    if observer is not None:
        observer.finish(metrics, memory, clock)
    return summary


# (title, width, summary key, decimals; None decimals = integer)
COLUMNS = [
    ("HO", 5, "handovers", None),
    ("SITavg", 7, "sit_mean_s", 3),
    ("SITp99", 7, "sit_p99_s", 3),
    ("SITmax", 7, "sit_max_s", 3),
    ("prep%", 5, "prep_rate_pct", None),
    ("SITprep", 7, "sit_prep_s", 3),
    ("prp99", 6, "sit_prep_p99_s", 2),
    ("SITnoprp", 8, "sit_noprep_s", 3),
    ("ITLms", 6, "itl_ms", 1),
    ("pkStrm", 6, "peak_streams", None),
    ("CoV", 5, "load_cov", 2),
    ("Jain", 5, "jain", 2),
    ("early", 6, "early_s", 2),
    ("wasteMB", 8, "wasted_mb", 0),
    ("detour", 6, "detours", None),
]


def average(summaries: List[dict]) -> dict:
    return {k: sum(s[k] for s in summaries) / len(summaries) for k in summaries[0]}


def print_table(rows):
    header = f"{'policy':<16} " + " ".join(f"{t:>{w}}" for t, w, _, _ in COLUMNS)
    print(header)
    print("-" * len(header))
    for name, s in rows:
        cells = []
        for _, w, key, dec in COLUMNS:
            v = s[key]
            cells.append(f"{int(round(v)):>{w}}" if dec is None else f"{v:>{w}.{dec}f}")
        print(f"{name:<16} " + " ".join(cells))


def policies_for(cfg):
    pols = all_policies()
    if getattr(cfg, 'memory_mode', 'legacy') == 'reserved':
        pols[-1] = Coordinated(detour=False, label='coordinated-core-v1')
    if cfg.controlled:
        pols += [PallasApprox(t_max=15.0, label="pallas-tmax15"),
                 PallasApprox(alpha=0.5, label="pallas-a0.5"),
                 PallasApprox(ewma=0.95, t_max=15.0, label="pallas-fastobs"),
                 PallasApprox(edf=True, label="pallas-edf"),
                 Coordinated(social=False, label="coord-nosocial"),
                 Coordinated(beta=0.5, label="coord-b0.5"),
                 Coordinated(beta=2.0, label="coord-b2"),
                 Coordinated(beta=4.0, label="coord-b4"),
                 Coordinated(t_max=15.0, label="coord-tmax15"),
                 Coordinated(stream_util=9.0, label="coord-stream")]
    if cfg.ablation:
        pols += ablation_ladder()
    if getattr(cfg, "alternatives", False):
        pols += [TurnBoundary(), HedgedPallas(max_candidates=cfg.pred_candidates)]
    return pols


def run_scenario(cfg):
    pols = policies_for(cfg)
    per_policy = {p.name: [] for p in pols}
    for k in range(cfg.seeds):
        cfg.seed = cfg.base_seed + k
        servers = build_servers(cfg, random.Random(cfg.seed + 999))
        trace = precompute_trace(cfg, servers)
        for p in pols:
            per_policy[p.name].append(run_policy(p, cfg, servers, trace))
    return [(name, average(v)) for name, v in per_policy.items()]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=64)
    ap.add_argument("--servers", type=int, default=6)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--seed", dest="base_seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--speed", type=float, default=25.0)
    ap.add_argument("--mobility", choices=["flow", "rwp"], default="flow")
    ap.add_argument("--group", type=int, default=8, help="platoon size for --mobility flow")
    ap.add_argument("--backhaul-mbps", type=float, default=300.0)
    ap.add_argument("--model", choices=sorted(MODEL_PRESETS), default="qwen32b",
                    help="model preset (KV size, prefill/decode rate, T0); individual flags override")
    ap.add_argument("--prefill-speed", type=float, default=None, help="per-request prefill tok/s")
    ap.add_argument("--prefill-parallel", type=float, default=4.0,
                    help="aggregate GPU prefill capacity as a multiple of --prefill-speed")
    ap.add_argument("--decode-rate", type=float, default=None)
    ap.add_argument("--kv-kib", type=float, default=None, help="KV bytes per token (KiB)")
    ap.add_argument("--activation-serial", type=float, default=0.04)
    ap.add_argument("--vram-mb", type=float, default=6000.0)
    ap.add_argument("--memory-mode", choices=['legacy', 'reserved', 'migration-reserved'], default='legacy',
                    help="reserved: shared preparation-KV reservations; default coordinated is detour-off")
    ap.add_argument('--resource-engine', choices=['snapshot', 'unified-v3'], default='snapshot',
                    help='unified-v3: persistent common migration GPU/link service (experimental)')
    ap.add_argument('--unified-gpu-order', choices=['fcfs', 'edf'], default='fcfs')
    ap.add_argument('--unified-recovery-priority', action='store_true',
                    help='serve blocking migration GPU jobs before preparations, within one budget')
    ap.add_argument('--unified-activation', choices=['common', 'policy'], default='common',
                    help='common: reactive fixed delay for every move; policy: retain prepared T0')
    ap.add_argument("--pred-speed-noise", type=float, default=0.0)
    ap.add_argument("--pred-heading-noise", type=float, default=0.0)
    ap.add_argument("--pred-candidates", type=int, default=1,
                    help="top next-cell hypotheses retained by ensemble prediction")
    ap.add_argument("--pred-samples", type=int, default=1,
                    help="trajectory samples used to estimate candidate probabilities")
    ap.add_argument("--turn-model", action="store_true",
                    help="alternate generation and think intervals for turn-boundary experiments")
    ap.add_argument("--turn-output-tokens", type=float, default=128.0)
    ap.add_argument("--think-time", type=float, default=4.0)
    ap.add_argument("--conversation-clock", choices=["trace", "closed-loop"], default="trace",
                    help="closed-loop gates generation by recovery and forwarding delay")
    ap.add_argument("--turn-distribution", choices=["fixed", "lognormal"], default="fixed")
    ap.add_argument("--think-distribution", choices=["fixed", "lognormal", "mixture"], default="fixed")
    ap.add_argument("--turn-workload", default="",
                    help="empirical output histogram JSON or paired output_tokens,think_s CSV")
    ap.add_argument("--decode-capacity", type=float, default=0.0,
                    help="optional aggregate decode tokens/s per anchor; 0 is unbounded")
    ap.add_argument("--kv-compression-ratio", type=float, default=1.0,
                    help="ideal compressed/raw KV byte ratio (codec overhead omitted)")
    ap.add_argument("--alternatives", action="store_true",
                    help="add turn-boundary and multi-candidate hedging baselines")
    ap.add_argument("--controlled", action="store_true", help="add Pallas/coordinated re-tuning variants")
    ap.add_argument("--ablation", action="store_true", help="add the coordinated mechanism ladder")
    ap.add_argument("--sweep-users", type=str, default="", help="comma list, e.g. 32,64,128")
    return ap


def finalize_cfg(cfg):
    """Fill derived fields (model preset, geometry, context band) on a parsed namespace."""
    if (getattr(cfg, 'memory_mode', 'legacy') == 'migration-reserved'
            and getattr(cfg, 'resource_engine', 'snapshot') != 'unified-v3'):
        raise ValueError('migration-reserved memory requires --resource-engine unified-v3')
    if getattr(cfg, 'memory_mode', 'legacy') == 'reserved':
        if getattr(cfg, 'alternatives', False):
            raise ValueError('--alternatives includes unsupported TurnBoundary in reserved mode')
        if not math.isfinite(cfg.dt) or cfg.dt <= 0:
            raise ValueError('reserved mode requires finite positive --dt')
        if not math.isfinite(cfg.vram_mb) or cfg.vram_mb < 0:
            raise ValueError('reserved mode requires finite non-negative --vram-mb')
    preset = MODEL_PRESETS[cfg.model]
    cfg.kv_kib = cfg.kv_kib if cfg.kv_kib is not None else preset["kv_kib"]
    cfg.prefill_speed = cfg.prefill_speed if cfg.prefill_speed is not None else preset["prefill_speed"]
    cfg.decode_rate = cfg.decode_rate if cfg.decode_rate is not None else preset["decode_rate"]
    cfg.itl_ms = preset["itl_ms"]
    cfg.t0_reactive = preset["t0_reactive"]
    cfg.t0_proactive = preset["t0_proactive"]

    cfg.width = cfg.height = 1000.0
    cfg.coverage = 320.0
    if getattr(cfg, "min_context", None) is None:
        cfg.min_context = 500.0
    if getattr(cfg, "max_context", None) is None:
        cfg.max_context = 4500.0
    if cfg.conversation_clock == "closed-loop":
        cfg.turn_model = True
    if cfg.conversation_clock == "trace" and (cfg.turn_workload or cfg.turn_distribution != "fixed"
                                              or cfg.think_distribution != "fixed" or cfg.decode_capacity):
        raise ValueError("workload distributions and decode capacity require --conversation-clock closed-loop")
    if not math.isfinite(cfg.decode_capacity) or cfg.decode_capacity < 0:
        raise ValueError("decode capacity must be finite and non-negative")
    if not 0 < cfg.kv_compression_ratio <= 1:
        raise ValueError("--kv-compression-ratio must be in (0, 1]")
    if cfg.pred_candidates < 1 or cfg.pred_samples < 1:
        raise ValueError("--pred-candidates and --pred-samples must be positive")
    if cfg.turn_model and (cfg.turn_output_tokens <= 0 or cfg.think_time < 0):
        raise ValueError("turn output must be positive and think time non-negative")
    cfg.raw_kv_mb_per_token = cfg.kv_kib / 1024.0
    cfg.kv_mb_per_token = cfg.raw_kv_mb_per_token * cfg.kv_compression_ratio
    cfg.backhaul_bw = cfg.backhaul_mbps / 8.0     # MB/s
    cfg.pingpong_window = 20.0
    cfg.pred_horizon = 20.0
    cfg.pred_step = cfg.dt
    if getattr(cfg, 'resource_engine', 'snapshot') == 'unified-v3':
        from unified_run import validate_config
        validate_config(cfg)
    return cfg


def main():
    cfg = finalize_cfg(build_parser().parse_args())
    if cfg.resource_engine == 'unified-v3':
        print('EXPERIMENTAL unified-v3: common GPU/link, grid-rounded completion; '
              f'memory={cfg.memory_mode} (migration workspace only, NOT total VRAM). '
              f'GPU={cfg.unified_gpu_order}, recovery-priority={cfg.unified_recovery_priority}, '
              f'activation={cfg.unified_activation}')

    sweep = [int(x) for x in cfg.sweep_users.split(",") if x] or [cfg.users]
    for n in sweep:
        cfg.users = n
        print(f"scenario: {cfg.users} users ({cfg.mobility}, group={cfg.group}), {cfg.servers} servers, "
              f"{cfg.steps}x{cfg.dt}s, speed={cfg.speed} m/s, link={cfg.backhaul_mbps} Mbps, "
              f"model={cfg.model} (c={cfg.kv_kib:.0f} KiB, v1={cfg.prefill_speed:.0f} tok/s, "
              f"x{cfg.prefill_parallel:.0f} batched), seeds={cfg.seeds}, memory={cfg.memory_mode}\n")
        results = run_scenario(cfg)
        if cfg.resource_engine == 'unified-v3':
            print('SIT columns cover COMPLETED moves only; zero with zero samples means NO '
                  'completed sample, not zero latency. Always inspect pending/cancelled counts below.')
        print_table(results)
        if cfg.resource_engine == 'unified-v3':
            for name, result in results:
                print(f"  {name}: SIT-samples={result['unified_sit_samples']:.1f}, "
                      f"completed={result['unified_completed_moves']:.1f}, "
                      f"pending={result['unified_pending_moves']:.1f}, "
                      f"cancelled={result['unified_cancelled_moves']:.1f}, "
                      f"observed-wait={result['observed_wait_s']:.3f}s")
        if cfg.memory_mode == 'reserved':
            for name, result in results:
                print(f"  {name}: admissions={result['memory_admissions']:.1f}, "
                      f"defers={result['memory_defer_attempts']:.1f}, "
                      f"memory-cancels={result['memory_cancels']:.1f}, "
                      f"peak-reserved={result['memory_peak_reserved_target_mb']:.1f} MB/target, "
                      f"violations={result['memory_violations']:.0f}")
        if cfg.memory_mode == 'migration-reserved':
            for name, result in results:
                print(f"  {name}: memory-admissions={result['memory_admissions']:.1f}, "
                      f"defers={result['memory_defer_attempts']:.1f}, "
                      f"peak-reserved={result['memory_peak_reserved_target_mb']:.2f} MB, "
                      f"violations={result['memory_violations']:.0f}, "
                      f"after-cleanup={result['memory_after_cleanup_reserved_mb']:.1f} MB")
        print()


if __name__ == "__main__":
    main()
