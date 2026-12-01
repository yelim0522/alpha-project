"""Opt-in closed-loop replay using the shared persistent resource engine.

Explicit model contract:
* mobility/control/decoding use the control grid; resource service is event-driven;
* generated suffix arrives at END of the interval, never before it is generated;
* completion changes anchor / resumes generation at the next grid boundary;
* cancelled and horizon-unfinished recoveries are censored, not zero-SIT samples;
* optional migration-reserved memory covers all destination migration KV;
  resident KV / weights remain outside this workspace budget.
"""

import math

from conversation import ConversationClock
from environment import User, LinkLoad, nearest_server, optimal_prefill_length
from metrics import Metrics
from policies import Decision, TurnBoundary
from unified_resources import Job, ResourceEngine, EPS


def validate_config(cfg):
    if getattr(cfg, "conversation_clock", "trace") != "closed-loop":
        raise ValueError("unified-v3 requires --conversation-clock closed-loop")
    if getattr(cfg, "memory_mode", "legacy") not in ('legacy', 'migration-reserved'):
        raise ValueError("unified-v3 memory: use legacy or migration-reserved, not preparation-only reserved")
    if getattr(cfg, 'memory_mode', 'legacy') == 'migration-reserved':
        if not math.isfinite(cfg.vram_mb) or cfg.vram_mb < 0:
            raise ValueError('finite nonnegative migration memory budget required')
    if not math.isfinite(cfg.dt) or cfg.dt <= 0:
        raise ValueError("finite positive dt required")
    if getattr(cfg, 'unified_activation', 'common') not in ('common', 'policy'):
        raise ValueError('unknown unified activation contract')


def run_unified_policy(policy, cfg, server_list, trace, audit=None):
    from run import make_params
    validate_config(cfg)
    policy.reset()
    policy.memory = None
    params = make_params(cfg)
    servers = {s.id: s for s in server_list}
    memory = None
    if getattr(cfg, 'memory_mode', 'legacy') == 'migration-reserved':
        from migration_memory import MigrationMemory
        memory = MigrationMemory(servers, params.kv_mb_per_token)
        if not math.isfinite(params.decode_rate) or params.decode_rate < 0:
            raise ValueError('invalid memory growth rate')
        if not math.isfinite(cfg.max_context) or cfg.max_context < 0:
            raise ValueError('invalid context limit')
    policy.unified_memory_admission = memory is not None
    engine = ResourceEngine(servers, getattr(cfg, "unified_gpu_order", "fcfs"),
                            getattr(cfg, "unified_recovery_priority", False), memory=memory)
    if hasattr(policy, 'bind_execution'):
        policy.bind_execution(engine, cfg, params)
    metrics = Metrics()
    clock = ConversationClock(cfg, metrics)
    users = [User(i, 0, 0) for i in range(cfg.users)]
    boundary = isinstance(policy, TurnBoundary)
    # ConversationClock's old adapter keys boundary semantics by name. Pass a
    # dedicated gate policy, so renamed TurnBoundary instances work too.
    gate_policy = TurnBoundary() if boundary else policy
    previous = {sid: LinkLoad() for sid in servers}
    previous_preds = {}
    main_jobs, metadata, prep_refs = {}, {}, {}
    events = []
    sequence = 0
    cancelled_moves = 0
    cancelled_age = 0.0
    rounding_total = 0.0
    c = params.kv_mb_per_token

    def cancel_move(u, t, reason):
        nonlocal cancelled_moves, cancelled_age
        key = main_jobs.pop(u.id, None)
        if key is None:
            return
        j = engine.cancel(key)
        meta = metadata.pop(key)
        metrics.wasted_mb += (j.work.actual_mb() if j.work is not None else
                              meta["already_mb"] + j.gpu_done * c + j.link_done)
        cancelled_moves += 1
        cancelled_age += t-meta['start']
        if j.kind == "boundary":
            metrics.boundary_cancels += 1
        events.append(dict(event="cancel", t=t, uid=u.id, kind=j.kind, reason=reason,
                           elapsed=t-meta["start"], gpu_done=j.gpu_done, sent_mb=j.link_done))
        u.recovery_until_s = t

    def drop_preps(u):
        for p in ([u.prep] if u.prep else []) + list(u.hedge_preps.values()):
            metrics.record_cancel(p, c)
        u.prep = None
        u.hedge_preps.clear()
        u.epoch += 1

    def submit(u, dec, t, kind="recovery", next_turn=None):
        nonlocal sequence
        sequence += 1
        key = ("move", u.id, u.session, sequence)
        prepared = u.prep if dec.used_prep and dec.work is None else None
        already = dec.work.actual_mb() if dec.work is not None else (prepared.vram_mb(c) if prepared else 0.)
        if dec.used_prep:
            # Remaining work is taken from the policy's residual split, NOT
            # from the original full context. Completed preparation is retained.
            u.prep = None
        drop_preps(u)
        if hasattr(policy, "plans"):
            policy.plans.pop(u.id, None)
        activation = params.activation_latency
        if getattr(cfg, "unified_activation", "common") == "policy" and dec.used_prep:
            activation = params.activation_latency_proactive
        deadline = next_turn if next_turn is not None else t
        j = Job(key, u.id, u.session, u.server, kind, t, deadline,
                dec.recompute_tokens, dec.transfer_mb, activation, work=dec.work)
        if dec.work is not None:
            dec.work.sync(j)
        if memory is not None:
            if prepared is not None:
                old = ('prep', u.id, u.session, prepared.epoch, prepared.target)
                memory.promote(old, key, j.target, already)
            j.resident_mb = already
            j.memory_required_mb = (dec.work.memory_floor() if dec.work is not None else
                                    already + dec.recompute_tokens*c + dec.transfer_mb)
            if dec.preparation_key is not None:
                memory.promote(dec.preparation_key, key, j.target, already)
        if dec.preparation_key is not None:
            engine.cancel(dec.preparation_key)
        engine.add(j)
        main_jobs[u.id] = key
        metadata[key] = dict(start=t, used_prep=dec.used_prep, already_mb=already,
                             next_turn=next_turn)
        u.recovery_until_s = float("inf")
        events.append(dict(event="submit", t=t, uid=u.id, kind=kind, target=u.server,
                           gpu_tokens=j.gpu_remaining, transfer_mb=j.link_remaining,
                           retained_mb=already))

    def synchronize_preps(t):
        current = {}
        for u in users:
            for p in ([u.prep] if u.prep else []) + list(u.hedge_preps.values()):
                key = ("prep", u.id, u.session, p.epoch, p.target)
                current[key] = (u, p)
                if key not in engine.jobs:
                    engine.add(Job(key, u.id, u.session, p.target, "prep", p.trigger_t,
                                   p.deadline_t, p.prefix_remaining,
                                   p.suffix_backlog_mb if p.stream_suffix else 0))
                j = engine.jobs[key]
                j.deadline = p.deadline_t
                j.link_remaining = p.suffix_backlog_mb if p.stream_suffix else 0
                if memory is not None:
                    # Reserve whole current context plus predicted growth until
                    # handover and one control interval. Actual bytes are included.
                    forecast = params.decode_rate*(max(0, p.deadline_t-t)+cfg.dt)
                    tokens = p.prefix_total + p.suffix_tokens
                    predicted = max(tokens, min(cfg.max_context, tokens+forecast))
                    j.memory_required_mb = max(predicted*c, j.resident_mb +
                                               j.gpu_remaining*c + j.link_remaining)
        for key in list(engine.jobs):
            if engine.jobs[key].background and not engine.jobs[key].managed and key not in current:
                engine.cancel(key)
        prep_refs.clear()
        prep_refs.update(current)

    for index, (snapshot, predictions) in enumerate(trace):
        t, end = index * cfg.dt, (index + 1) * cfg.dt
        if len(snapshot) != len(users):
            raise ValueError("trace user count mismatch")
        crossings = []
        for u, row in zip(users, snapshot):
            x, y, vx, vy, tokens, respawned = row[:6]
            u.x, u.y, u.vx, u.vy = x, y, vx, vy
            dst = nearest_server(u, server_list)
            if u.server == -1 or respawned:
                cancel_move(u, t, "session-reset")
                drop_preps(u)
                if hasattr(policy, "plans"):
                    policy.plans.pop(u.id, None)
                u.session += 1
                u.tokens = max(0.0, tokens - max(0.0, row[9]))
                u.server = u.anchor = dst.id
                u.hops = 0
                u.history = [(dst.id, t)]
                clock.reset_user(u)
            else:
                clock.sync(u)
                if dst.id != u.server:
                    crossings.append((u, dst))
        if hasattr(policy, 'before_step'):
            policy.before_step(users, predictions, t, cfg.dt, metrics)
        # Remove stale preparation jobs before estimating splits or serving.
        synchronize_preps(t)
        # Use one snapshot for the whole arrival cohort; otherwise loop order
        # would change the hybrid split as earlier arrivals enter the queue.
        arriving_ids = {u.id for u, _ in crossings}
        split_rates = {}
        for _, dst in crossings:
            background = [j for j in engine.jobs.values()
                          if j.target == dst.id and j.user_id not in arriving_ids]
            cohort = sum(d.id == dst.id and u.anchor != dst.id for u, d in crossings)
            ng = cohort + sum(j.gpu_remaining > EPS for j in background)
            nl = cohort + sum(j.link_remaining > EPS for j in background)
            split_rates[dst.id] = dst.prefill_share(max(1, ng)), dst.backhaul_bw/max(1, nl)
        for u, dst in crossings:
            cancel_move(u, t, "new-handover")
            if memory is not None:
                # A logical start that never obtained any reservation is not a
                # usable preparation. Do not charge proactive activation or a
                # hedge hit merely because the waiting request object exists.
                for p in ([u.prep] if u.prep else []) + list(u.hedge_preps.values()):
                    owner = ('prep', u.id, u.session, p.epoch, p.target)
                    if owner not in memory.entries:
                        if p.vram_mb(c) > 1e-7:
                            raise AssertionError('unapproved preparation contains KV')
                        metrics.record_cancel(p, c)
                        if u.prep is p:
                            u.prep = None
                        else:
                            u.hedge_preps.pop(p.target)
            policy.prepare_handover(u, dst, params, metrics, t)
            pingpong = any(s == dst.id and t-ts <= cfg.pingpong_window for s, ts in u.history[:-1])
            # Split is a one-shot heuristic; actual service never uses these
            # predicted rates/delays. Every submitted byte/token enters the queue.
            dec = (Decision(0, 0, 0, "return", False) if dst.id == u.anchor else
                   policy.plan_handover(u, dst, params, *split_rates[dst.id], pingpong,
                                        previous_preds.get(u.id), t))
            u.server = dst.id
            u.history.append((dst.id, t))
            u.history = u.history[-16:]
            if dec.mode == "migrate":
                metrics.handover_count += 1
                metrics.migrations += 1
                metrics.pingpong_count += int(pingpong)
                metrics.prep_used += int(dec.used_prep)
                if dec.used_prep and u.prep is not None and u.prep.prefix_done_t is not None:
                    metrics.early_s.append(max(0, t-u.prep.prefix_done_t))
                submit(u, dec, t)
            else:
                metrics.record_handover(Decision(0, 0, 0, dec.mode, False), pingpong, None, u.id)
                drop_preps(u)
                u.hops = u.hops + 1 if dec.mode == "detour" else 0
                u.recovery_until_s = t

        if boundary:
            due = [u for u in users if u.id not in main_jobs and u.anchor != u.server
                   and clock.states[u.id].phase != 'generate']
            boundary_rates = {}
            for u in due:
                srv = servers[u.server]
                cohort = sum(v.server == u.server for v in due)
                n = cohort + sum(j.target == srv.id and j.gpu_remaining > EPS for j in engine.jobs.values())
                nl = cohort + sum(j.target == srv.id and j.link_remaining > EPS for j in engine.jobs.values())
                boundary_rates[u.server] = srv.prefill_share(max(1, n)), srv.backhaul_bw/max(1, nl)
            for u in due:
                state = clock.states[u.id]
                srv = servers[u.server]
                p = optimal_prefill_length(u.tokens, c, *boundary_rates[u.server])
                next_turn = t + (state.think_left if state.phase == "think" else 0)
                submit(u, Decision(0, p, (u.tokens-p)*c, "migrate", False), t,
                       "boundary", next_turn)
        else:
            # Busy users may not start another copy while their state is frozen.
            eligible = [u for u in users if u.id not in main_jobs]
            # Opt-in, current-state-only forecast hook. Legacy policies take the
            # identical path; no future trace or conversation RNG is exposed.
            if hasattr(policy, 'observe_execution'):
                policy.observe_execution(engine, users, t, cfg.dt, params, cfg.max_context)
            policy.on_step(t, cfg.dt, eligible, servers, params, predictions, previous, metrics)
            for u in eligible:
                if u.prep and u.prep.target == u.server and u.prep.prefix_remaining <= EPS:
                    srv = servers[u.server]
                    dec = policy._residual(u, srv, params, srv.prefill_speed, srv.backhaul_bw,
                                           allow_split=True)
                    submit(u, dec, t, "settle")
        synchronize_preps(t)
        if hasattr(policy, 'prepare_resources'):
            policy.prepare_resources(t)

        # Decode with OLD anchors and gates for this interval; newly generated
        # suffix bytes become eligible only on the next resource interval.
        clock.account_residence(users, cfg.dt, params)
        before_tokens = {u.id: u.tokens for u in users}
        clock.advance(users, gate_policy, t, cfg.dt, params)
        loads, completed = engine.advance(t, cfg.dt)
        metrics.transferred_mb += sum(ld.sent_mb for ld in loads.values())
        for key, (u, p) in prep_refs.items():
            j = engine.jobs[key]
            sent = max(0.0, p.suffix_backlog_mb-j.link_remaining) if p.stream_suffix else 0.0
            p.prefix_remaining = j.gpu_remaining
            p.prefix_done_t = j.prefix_done_t
            p.suffix_sent_mb += sent
            generated = max(0, u.tokens-before_tokens[u.id])
            p.suffix_tokens += generated
            if p.stream_suffix:
                p.suffix_backlog_mb = j.link_remaining + generated*c
        for j in completed:
            u = users[j.user_id]
            if u.session != j.session or u.server != j.target:
                raise AssertionError("stale resource completion")
            meta = metadata.pop(j.key)
            main_jobs.pop(u.id)
            rounding_total += max(0, end-j.finished_t)
            u.anchor, u.hops, u.recovery_until_s = j.target, 0, end
            u.boundary_ready_t = end
            if memory is not None:
                memory.release(j.key, 'completed-to-resident-pool')
            wait = max(0, end-(meta["next_turn"] if j.kind == "boundary" else meta["start"]))
            if j.kind in ("boundary", "settle"):
                metrics.record_settle(wait, u.id)
                if j.kind == "boundary":
                    metrics.record_boundary_move(wait)
            else:
                metrics.sits.append(wait)
                metrics.per_user_sit.setdefault(u.id, []).append(wait)
                (metrics.sits_prepared if meta["used_prep"] else metrics.sits_unprepared).append(wait)
            events.append(dict(event="complete", t=end, resource_finish=j.finished_t,
                               uid=u.id, kind=j.kind, wait_s=wait,
                               gpu_done=j.gpu_done, sent_mb=j.link_done))
        metrics.record_step_load(loads, cfg.dt)
        previous, previous_preds = loads, predictions

    metrics.boundary_pending = sum(j.kind == "boundary" for j in engine.jobs.values())
    metrics.boundary_unsettled = sum(u.anchor != u.server for u in users) if boundary else 0
    # Do not call TurnBoundary.finalize: its legacy private executor was bypassed.
    if not boundary:
        policy.finalize(metrics)
    summary = metrics.summary()
    summary.update(clock.summary())
    if hasattr(policy, 'execution_summary'):
        summary.update(policy.execution_summary())
    # Preparation use is known for arrivals even if completion is censored.
    summary['prep_rate_pct'] = 100 * metrics.prep_used / metrics.migrations if metrics.migrations else 0.0
    summary.update(resource_engine_version=3, unified_memory_validated=int(memory is not None),
                   unified_memory_version=int(memory is not None),
                   unified_sit_samples=len(metrics.sits),
                   unified_completed_moves=sum(x['event'] == 'complete' for x in events),
                   unified_pending_moves=len(main_jobs), unified_cancelled_moves=cancelled_moves,
                   unified_pending_preps=sum(j.background for j in engine.jobs.values()),
                   unified_gpu_tokens=sum(x["gpu_tokens"] for x in engine.ledger),
                   unified_sent_mb=sum(x["sent_mb"] for x in engine.ledger),
                   unified_completion_rounding_s=rounding_total,
                   unified_cancelled_move_age_s=cancelled_age,
                   unified_censored_move_age_s=sum(len(trace)*cfg.dt-m["start"] for m in metadata.values()))
    if memory is not None:
        memory.finish(engine.jobs)
        summary.update(memory.summary())
    if audit is not None:
        audit.update(ledger=engine.ledger, events=events, users=users,
                     pending=list(engine.jobs.values()), clock=clock, memory=memory)
        if hasattr(policy, 'execution_events'):
            audit['external_events'] = policy.execution_events()
    return summary
