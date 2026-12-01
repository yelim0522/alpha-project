"""Read-only observations for the prepared coordination experiments.

No decisions or random draws occur here. Resource observations concern actual
preparation work, excluding the analytically charged handover recovery streams.
"""

from collections import Counter
from dataclasses import asdict
from time import perf_counter

from memory import PreparationMemory


class CoordinationAudit:
    def __init__(self):
        self.handovers = []
        self.prefix_completions = []
        self.plan_changes = []
        self.resource_steps = []
        self.policy_times = []
        self.stream_histogram = Counter()
        self.gpu_wait_equivalent_s = 0.0
        self.preparation_transfer_mb = 0.0
        self.deferred_admission_waits = []
        self._deferred_since = {}
        self._memory_cursor = 0
        self._plans = {}
        self._prefix_before = {}
        self.sit_events = []
        self.memory_events = []
        self.recovery_gpu_allocations = []
        self.conversation_summary = None

    def before_policy(self):
        self._policy_start = perf_counter()

    def after_policy(self, t, policy):
        self.policy_times.append(perf_counter() - self._policy_start)
        current = {uid: dict(plan) for uid, plan in getattr(policy, "plans", {}).items()}
        for uid, plan in current.items():
            if self._plans.get(uid) != plan:
                self.plan_changes.append(dict(t=t, user=uid, **plan))
        self._plans = current

    def handover(self, t, user, dst, decision):
        prep = user.prep if user.prep is not None and user.prep.target == dst.id else None
        self.handovers.append(dict(t=t, user=user.id, session=user.session,
                                   target=dst.id, mode=decision.mode,
                                   used_prep=decision.used_prep, sit_s=decision.sit,
                                   recompute_tokens=decision.recompute_tokens,
                                   transfer_mb=decision.transfer_mb,
                                   prefix_remaining=prep.prefix_remaining if prep else None,
                                   suffix_tokens=prep.suffix_tokens if prep else None,
                                   suffix_sent_mb=prep.suffix_sent_mb if prep else None,
                                   suffix_backlog_mb=prep.suffix_backlog_mb if prep else None))

    def recovery_allocation(self, t, target, allocation):
        self.recovery_gpu_allocations.append(dict(t=t, target=target, **asdict(allocation)))

    def _observe_memory(self, memory):
        if memory is None:
            return
        for event in memory.events[self._memory_cursor:]:
            if event["event"] == "defer":
                key = (event["user"], event["session"], event["target"], False)
                self._deferred_since.setdefault(key, event["t"])
            elif event["event"] == "admit":
                uid, session, _, target = event["owner"]
                key = (uid, session, target, False)
                since = self._deferred_since.pop(key, None)
                if since is not None:
                    self.deferred_admission_waits.append(event["actual_t"] - since)
        self._memory_cursor = len(memory.events)
        # Withdrawn requests end the episode; a later retry starts a new one.
        self._deferred_since = {k: v for k, v in self._deferred_since.items()
                                if k in memory.deferred}

    def before_resources(self, users, servers, params, t, dt, memory):
        self._observe_memory(memory)
        self._prefix_before = {
            PreparationMemory.owner(u, p): (p.prefix_remaining, p.trigger_t)
            for u, p in PreparationMemory.preps(users)
        }

    def after_resources(self, users, servers, params, t, dt, loads):
        for u, p in PreparationMemory.preps(users):
            owner = PreparationMemory.owner(u, p)
            before, start = self._prefix_before[owner]
            if before > 0:
                rate = servers[p.target].prefill_speed
                eligible = min(before, rate * dt)
                progress = before - p.prefix_remaining
                self.gpu_wait_equivalent_s += max(0.0, eligible - progress) / rate
                if p.prefix_remaining == 0:
                    self.prefix_completions.append(dict(owner=owner, trigger_t=start,
                                                       prefix_done_t=p.prefix_done_t))
        for target, load in loads.items():
            self.stream_histogram[load.streams] += dt
            self.preparation_transfer_mb += load.sent_mb
            self.resource_steps.append(dict(t=t, target=target, streams=load.streams,
                                            prefills=load.prefills,
                                            sent_mb=load.sent_mb))

    def finish(self, metrics, memory, clock):
        self.sit_events = list(metrics.sits)
        self.memory_events = list(memory.events) if memory else []
        self.conversation_summary = clock.summary() if clock is not None else None

    def summary(self):
        waits = self.deferred_admission_waits
        allocations = self.recovery_gpu_allocations
        return dict(
            sit_event_count=len(self.sit_events),
            prep_streams_peak=max(self.stream_histogram, default=0),
            prep_gpu_wait_equivalent_s=self.gpu_wait_equivalent_s,
            prep_transfer_mb=self.preparation_transfer_mb,
            deferred_then_admitted_count=len(waits),
            deferred_then_admitted_wait_mean_s=sum(waits) / len(waits) if waits else None,
            policy_control_mean_ms=1000 * sum(self.policy_times) / len(self.policy_times)
                                   if self.policy_times else None,
            policy_control_max_ms=1000 * max(self.policy_times) if self.policy_times else None,
            recovery_gpu_undercounted_cohorts=sum(
                a["counted_recovery_users"] < a["gpu_demand_users"] for a in allocations),
            recovery_gpu_peak_demand_rate_ratio=max(
                (a["gpu_demand_users"] * a["v_share"] / a["capacity_tokens_s"]
                 for a in allocations), default=0.0),
        )

    def export(self):
        return dict(summary=self.summary(), handovers=self.handovers,
                    sit_events_s=self.sit_events, prefix_completions=self.prefix_completions,
                    plan_changes=self.plan_changes, resource_steps=self.resource_steps,
                    memory_events=self.memory_events,
                    recovery_gpu_allocations=self.recovery_gpu_allocations,
                    deferred_admission_waits_s=self.deferred_admission_waits,
                    prep_stream_histogram_target_seconds=dict(self.stream_histogram),
                    policy_control_times_s=self.policy_times,
                    conversation_summary=self.conversation_summary)
