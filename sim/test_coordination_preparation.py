"""Preparation-only checks: no mobility trace or simulation engine is executed.

Use only this module for the user's no-experiment preparation request. Existing
test_memory/test_conversation suites include mini simulations and are separate.
"""

import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import coordination_experiment as experiment
from coordination_audit import CoordinationAudit
from coordination_policies import (
    DETAIL, MAIN, EarlyStart, PallasAligned, TimingOnly, make_policy, policy_spec,
    trigger_cycle,
)
from environment import CostParams, LinkLoad, Prep, Server, User, fcfs_key
from memory import configure_memory
from metrics import Metrics
from policies import Coordinated, PallasApprox
from prediction import Prediction


class NoSimulationTest(unittest.TestCase):
    def setUp(self):
        # Turn accidental integration tests into failures, including aliases.
        for target in ("run.precompute_trace", "run.run_policy", "minisim.mini_sim",
                       "environment.advance_preparations", "run.advance_preparations",
                       "coordination_experiment.precompute_trace",
                       "coordination_experiment.run_policy"):
            guard = patch(target, side_effect=AssertionError("simulation forbidden in preparation tests"))
            guard.start()
            self.addCleanup(guard.stop)
        self.srv = Server(1, 0, 0, 100, 1000, 40, 6000, 4)
        self.params = CostParams(kv_mb_per_token=1, decode_rate=10)

    def user(self, uid=0, tokens=1000):
        return User(uid, 0, 0, tokens=tokens, server=0, anchor=0)

    def timing_plan(self, policy, users, active=(), kept=(), deadline=5):
        policy.obs_rp[1], policy.obs_bw[1] = 1000, 40
        return policy._plan_target(self.srv, [(u, Prediction(1, deadline, 1)) for u in users],
                                   active, kept, 0, .5, self.params)[0]


class PolicyPreparationTests(NoSimulationTest):
    def test_registry_has_four_main_and_twelve_distinct_detail_policies(self):
        self.assertEqual(len(MAIN), 4)
        self.assertEqual(len(DETAIL), 12)
        self.assertEqual(len({make_policy(k).name for k in DETAIL}), len(DETAIL))
        for key in DETAIL:
            p = make_policy(key)
            self.assertEqual(getattr(p, "detour_hops", 0), 0)
            self.assertEqual(policy_spec(key)["residual_split"], key != "p0")

    def test_aligned_changes_only_recovery_not_window_or_control(self):
        original, aligned = PallasApprox(), PallasAligned()
        self.assertIs(aligned.on_step.__func__, original.on_step.__func__)
        self.assertIs(aligned.order_key, original.order_key)
        self.assertEqual(vars(original), vars(aligned))
        for tokens in (100, 1000, 8000):
            for remain in (.2, 2, 8):
                self.assertEqual(original._select_window(remain, tokens, 1000, 40, self.params),
                                 aligned._select_window(remain, tokens, 1000, 40, self.params))

    def test_every_aligned_policy_has_identical_residual_recovery(self):
        for remaining, backlog, stream in ((0, 100, True), (500, 100, True), (500, 0, False)):
            user = self.user()
            user.prep = Prep(1, 1, 0, 1, 1000, remaining, stream_suffix=stream,
                             suffix_backlog_mb=backlog, suffix_tokens=100)
            decisions = [make_policy(k).plan_handover(user, self.srv, self.params,
                         100, 1, False, None, 1) for k in DETAIL if k != "p0"]
            self.assertTrue(all(d == decisions[0] for d in decisions))
        user.prep = Prep(1, 1, 0, 1, 1000, 0, suffix_backlog_mb=100)
        p0, p1 = (make_policy(k).plan_handover(user, self.srv, self.params,
                  100, 1, False, None, 1) for k in ("p0", "p1"))
        self.assertGreater(p0.sit, p1.sit)

    def test_missing_or_wrong_target_prep_uses_common_fallback_even_pingpong(self):
        user = self.user()
        for prep in (None, Prep(2, 1, 0, 1, 1000, 500)):
            user.prep = prep
            decisions = [make_policy(k).plan_handover(user, self.srv, self.params,
                         100, 1, True, None, 1) for k in DETAIL]
            self.assertTrue(all(d == decisions[0] for d in decisions))
            self.assertEqual(decisions[0].mode, "migrate")

    def test_early_zero_matches_aligned_and_shift_is_bounded(self):
        p, zero, early = PallasAligned(), EarlyStart(0), EarlyStart(1)
        for remain in (.1, 1, 4, 20):
            base = p._select_window(remain, 1000, 1000, 40, self.params)
            self.assertEqual(zero._select_window(remain, 1000, 1000, 40, self.params), base)
            self.assertEqual(early._select_window(remain, 1000, 1000, 40, self.params),
                             min(base + 1, 5, remain))

    def test_invalid_control_parameters_rejected(self):
        for value in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                EarlyStart(value)
            with self.assertRaises(ValueError):
                TimingOnly(value)

    def test_timing_single_user_keeps_independent_window(self):
        p, user = TimingOnly(), self.user()
        plan = self.timing_plan(p, [user])[0]
        expected = PallasAligned()._select_window(5, 1000, 1000, 40, self.params)
        self.assertEqual(plan["tw"], expected)
        self.assertTrue(plan["stream"])
        self.assertIs(p.order_key, fcfs_key)

    def test_timing_spreads_executable_cycles_not_only_subcycle_times(self):
        p = TimingOnly(gap=.5)
        plans = self.timing_plan(p, [self.user(i) for i in range(4)])
        cycles = sorted(trigger_cycle(pl["start"], 0, .5) for pl in plans.values())
        self.assertTrue(all(b - a >= .5 - 1e-9 for a, b in zip(cycles, cycles[1:])))
        self.assertGreater(p.spacing_shifts, 0)

    def test_trigger_cycle_matches_fire_now_at_grid_boundaries(self):
        for start in (0, .2, .5, .6, 1, 1.4, 3):
            expected = next(t / 2 for t in range(8)
                            if PallasApprox._fire_now(start - t / 2, 0, .5))
            self.assertAlmostEqual(trigger_cycle(start, 0, .5), expected)

    def test_timing_deadline_ties_are_ordered_by_user_id(self):
        users = [self.user(i) for i in range(4)]
        self.assertEqual(self.timing_plan(TimingOnly(), users),
                         self.timing_plan(TimingOnly(), list(reversed(users))))

    def test_timing_uses_start_timestamps_not_gpu_occupancy(self):
        a, b = TimingOnly(), TimingOnly()
        first = Prep(1, 1, .5, 3, 1000, 0)
        second = Prep(1, 1, .5, 30, 1000000, 1000000)
        user = self.user()
        with patch.object(a, "_fluid_prefill", side_effect=AssertionError("GPU model used")), \
             patch.object(b, "_fluid_prefill", side_effect=AssertionError("GPU model used")):
            plans_a = self.timing_plan(a, [user], active=[first])
            self.srv.prefill_parallel = 1
            plans_b = self.timing_plan(b, [user], active=[second])
        self.assertEqual(plans_a, plans_b)

    def test_timing_considers_kept_starts(self):
        p = TimingOnly()
        base = self.timing_plan(p, [self.user()])[0]
        shifted = self.timing_plan(TimingOnly(), [self.user(1)], kept=[base])[1]
        self.assertLess(shifted["start"], base["start"])

    def test_zero_spacing_matches_sticky_independent_control(self):
        users = [self.user(0, 500), self.user(1, 2000), self.user(2, 8000)]
        timing = self.timing_plan(TimingOnly(gap=0), users)
        sticky = self.timing_plan(make_policy("sticky"), users)
        self.assertEqual(timing, sticky)

    def test_timing_overflow_keeps_base_instead_of_dropping_request(self):
        p = TimingOnly(gap=10)
        plans = self.timing_plan(p, [self.user(0), self.user(1)])
        self.assertEqual(plans[0]["start"], plans[1]["start"])
        self.assertEqual(p.spacing_fallbacks, 1)
        self.assertEqual(len(plans), 2)

    def test_timing_sticky_lifecycle_and_prediction_loss(self):
        p, user = TimingOnly(), self.user()
        metrics = Metrics()
        p.on_step(0, .5, [user], {1: self.srv}, self.params,
                  {0: Prediction(1, 10, 1)}, {}, metrics)
        old = p.plans[0].copy()
        p.on_step(.5, .5, [user], {1: self.srv}, self.params,
                  {0: Prediction(1, 10.1, 1)}, {}, metrics)
        self.assertEqual(old, p.plans[0])
        p.on_step(1, .5, [user], {1: self.srv}, self.params, {}, {}, metrics)
        self.assertFalse(p.plans)

    def test_same_requests_same_admission_and_reservations_all_policies(self):
        observed = []
        for key in DETAIL:
            policy = make_policy(key)
            self.srv.vram_budget_mb = 115
            memory = configure_memory(policy, "reserved", {1: self.srv}, self.params, Metrics())
            users = [self.user(1, 100), self.user(0, 100)]
            for u in users:
                policy._trigger(u, 1, 0, 1)
            # Admission bookkeeping only: no GPU/link resource advancement.
            memory.before_advance(users, 0, .5)
            observed.append(([u.id for u in users if u.prep], memory.total(1)))
        self.assertEqual(observed, [([0], 115)] * len(DETAIL))

    def test_timing_plan_survives_memory_deferral(self):
        p, user = TimingOnly(), self.user()
        self.srv.vram_budget_mb = 0
        memory = configure_memory(p, "reserved", {1: self.srv}, self.params, Metrics())
        p.on_step(0, .5, [user], {1: self.srv}, self.params,
                  {0: Prediction(1, .2, 1)}, {}, Metrics())
        plan = dict(p.plans[0])
        memory.before_advance([user], 0, .5)
        self.assertIsNone(user.prep)
        self.assertEqual(p.plans[0], plan)


class RunnerPreparationTests(NoSimulationTest):
    def test_default_and_explicit_dry_run_do_not_create_output_or_execute(self):
        for flags in ([], ["--dry-run"], ["--suite", "users", "--resume"]):
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                out = Path(tmp) / "unused"
                with patch.object(experiment, "execute", side_effect=AssertionError("execute called")):
                    self.assertEqual(experiment.main(flags + ["--output-dir", str(out)]), 0)
                self.assertFalse(out.exists())

    def test_plan_sizes_and_matching_tasks_across_suites(self):
        ablation, _, _ = experiment.prepare(experiment.parser().parse_args([]))
        users, _, _ = experiment.prepare(experiment.parser().parse_args(["--suite", "users"]))
        self.assertEqual(len(ablation), 36)
        self.assertEqual(len(users), 48)
        left = {task["id"]: task for task in ablation}
        matches = [task for task in users if task["id"] in left]
        self.assertEqual(len(matches), 12)
        self.assertTrue(all(left[t["id"]] == t for t in matches))

    def test_invalid_comparison_settings_are_rejected(self):
        for flags in (["--memory-mode", "legacy"], ["--seeds", "0"], ["--dt", "0"],
                      ["--ablation"], ["--pred-candidates", "2"], ["--timing-gap", "-1"],
                      ["--context-min", "8000"], ["--suite", "users", "--user-counts", "32,32"],
                      ["--backhaul-mbps", "nan"], ["--prefill-speed", "0"]):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                experiment.prepare(experiment.parser().parse_args(flags))

    def test_publish_is_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.json"
            experiment.publish_json(path, {"fixture": True})
            with self.assertRaises(FileExistsError):
                experiment.publish_json(path, {"fixture": False})
            self.assertEqual(json.loads(path.read_text()), {"fixture": True})
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_memory_failure_and_detour_are_rejected(self):
        good = dict(memory_violations=0, memory_peak_budget_fraction=1,
                    memory_admissions=2, memory_releases=2, detours=0)
        experiment.validate_metrics(good)
        for key, value in (("memory_violations", 1), ("memory_peak_budget_fraction", 1.1),
                           ("memory_releases", 1), ("detours", 1)):
            with self.assertRaises(ValueError):
                experiment.validate_metrics(dict(good, **{key: value}))

    def test_summary_averages_seed_p99_and_keeps_paired_differences(self):
        records = []
        for seed, p99 in enumerate((1, 3, 8)):
            for key, extra in (("p1", 0), ("full", 1)):
                records.append(dict(task=dict(config=dict(users=192, seed=seed), policy=dict(key=key)),
                                    metrics=dict(sit_mean_s=2 + extra, sit_p99_s=p99 + extra,
                                                 memory_defer_attempts=0,
                                                 memory_unused_reserved_mb_s=0),
                                    audit=dict(summary=dict(prep_streams_peak=2))))
        rows, summaries, paired = experiment.report_rows(records)
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(summaries), 2)
        p1 = next(r for r in summaries if r["policy"] == "p1")
        self.assertEqual(p1["sit_p99_s_seed_mean"], 4)
        self.assertTrue(all(r["sit_p99_s_delta"] == 1 for r in paired))
        self.assertTrue(all(r["memory_defer_attempts_ratio"] is None for r in paired))

    def test_execution_and_resume_with_mocked_engine_only(self):
        """Exercise persistence wiring with fixtures; the simulator stays blocked."""
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args = experiment.parser().parse_args(["--execute", "--seeds", "1", "--output-dir", tmp])
            tasks, common, specs = experiment.prepare(args)
            tasks = tasks[:2]
            fixture = dict(memory_violations=0, memory_peak_budget_fraction=0,
                           memory_admissions=0, memory_releases=0, detours=0,
                           sit_mean_s=0, sit_p99_s=0, memory_defer_attempts=0,
                           memory_unused_reserved_mb_s=0)
            with patch.object(experiment, "precompute_trace", return_value=[]) as trace, \
                 patch.object(experiment, "run_policy", side_effect=lambda *a, **kw: dict(fixture)) as run:
                experiment.execute(args, tasks, common, specs)
                self.assertEqual(trace.call_count, 1)
                self.assertEqual(run.call_count, 2)
            args.resume = True
            # Default guards now require resume not to execute any simulation.
            experiment.execute(args, tasks, common, specs)
            self.assertEqual(len(list((Path(tmp) / "runs").glob("*.json"))), 2)
            changed = dict(common, dt=.25)
            with self.assertRaisesRegex(ValueError, "resume refused"):
                experiment.execute(args, tasks, changed, specs)


class AuditPreparationTests(NoSimulationTest):
    def test_observer_does_not_mutate_resource_state(self):
        u = self.user()
        u.prep = Prep(1, 1, 0, 1, 1000, 1000)
        audit = CoordinationAudit()
        before = copy.deepcopy(u)
        audit.before_resources([u], {1: self.srv}, self.params, 0, .5, None)
        audit.after_resources([u], {1: self.srv}, self.params, 0, .5, {1: LinkLoad()})
        self.assertEqual(u, before)
        self.assertEqual(audit.summary()["prep_gpu_wait_equivalent_s"], .5)
        self.assertIsNone(audit.export()["conversation_summary"])

    def test_prefix_completion_and_transfer_observation_from_fixed_snapshots(self):
        u = self.user()
        u.prep = Prep(1, 1, 0, 1, 100, 100)
        audit = CoordinationAudit()
        audit.before_resources([u], {1: self.srv}, self.params, 0, .5, None)
        u.prep.prefix_remaining, u.prep.prefix_done_t = 0, .5
        audit.after_resources([u], {1: self.srv}, self.params, 0, .5,
                              {1: LinkLoad(streams=2, sent_mb=5)})
        self.assertEqual(audit.prefix_completions[0]["prefix_done_t"], .5)
        self.assertEqual(audit.summary()["prep_transfer_mb"], 5)
        self.assertEqual(audit.summary()["prep_streams_peak"], 2)
        self.assertEqual(audit.stream_histogram[2], .5)

    def test_defer_wait_is_not_planned_start_lag(self):
        class MemoryFixture:
            events = []
            deferred = set()
        m, audit = MemoryFixture(), CoordinationAudit()
        m.events = [dict(event="defer", user=0, session=0, target=1, t=1, planned_t=-5)]
        m.deferred = {(0, 0, 1, False)}
        audit._observe_memory(m)
        m.events.append(dict(event="admit", owner=(0, 0, 1, 1), actual_t=2, planned_t=1.5))
        m.deferred = set()
        audit._observe_memory(m)
        self.assertEqual(audit.deferred_admission_waits, [1])


if __name__ == "__main__":
    unittest.main()
