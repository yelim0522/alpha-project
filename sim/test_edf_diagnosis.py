"""Pure-state EDF diagnostic tests. Actual simulation entrypoints are blocked."""

import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import coordination_experiment as experiment
import edf_diagnosis as diagnosis
from coordination_audit import CoordinationAudit
from coordination_policies import make_policy as v1_policy
from environment import CostParams, Prep, Server, User, edf_key, fcfs_key
from recovery import handover_gpu_allocation, needs_recovery_gpu


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        for target in ("run.precompute_trace", "run.run_policy", "minisim.mini_sim",
                       "environment.advance_preparations", "run.advance_preparations",
                       "coordination_experiment.precompute_trace", "coordination_experiment.run_policy"):
            guard = patch(target, side_effect=AssertionError("simulation forbidden"))
            guard.start()
            self.addCleanup(guard.stop)
        self.server = Server(1, 0, 0, 100, 1000, 40, 6000, 4)
        self.params = CostParams(kv_mb_per_token=1, decode_rate=10)

    def user(self, uid, remaining=100, suffix=0, target=1, anchor=0):
        u = User(uid, 0, 0, tokens=1000, server=0, anchor=anchor)
        u.prep = Prep(target, 1, 0, 1, 1000, remaining, suffix_backlog_mb=suffix)
        return u

    def allocate(self, key, users, arriving=None, prior=99):
        policy = diagnosis.make_policy(key)
        return handover_gpu_allocation(policy, users, users if arriving is None else arriving,
                                       self.server, self.params, prior)

    def test_seven_prepared_recoveries_are_counted_in_priority_mode(self):
        users = [self.user(i) for i in range(7)]
        allocation = self.allocate("p1_edf_priority", users)
        self.assertEqual(allocation.gpu_demand_users, 7)
        self.assertEqual(allocation.counted_recovery_users, 7)
        self.assertAlmostEqual(allocation.v_share, 4000 / 7)
        self.assertLessEqual(allocation.v_share * 7, 4000 + 1e-8)

    def test_legacy_reference_reproduces_prepared_request_omission(self):
        users = [self.user(i) for i in range(7)]
        legacy = self.allocate("legacy-full", users, prior=7)
        self.assertEqual(legacy.counted_recovery_users, 0)
        self.assertEqual(legacy.counted_background_prefills, 0)
        self.assertEqual(legacy.v_share, 1000)
        self.assertGreater(legacy.gpu_demand_users * legacy.v_share, legacy.capacity_tokens_s)

    def test_shared_counts_arrivals_and_only_other_live_prefixes(self):
        arriving = [self.user(i) for i in range(7)]
        other = [self.user(7), self.user(8), self.user(9, remaining=0), self.user(10, target=2)]
        allocation = self.allocate("p1_edf_shared", arriving + other, arriving)
        self.assertEqual(allocation.counted_recovery_users, 7)
        self.assertEqual(allocation.background_prefills, 2)
        self.assertEqual(allocation.counted_background_prefills, 2)
        self.assertAlmostEqual(allocation.v_share, 4000 / 9)

    def test_priority_excludes_background_but_never_arriving_work(self):
        arriving = [self.user(0), self.user(1)]
        users = arriving + [self.user(i) for i in range(2, 12)]
        allocation = self.allocate("p1_fcfs_priority", users, arriving)
        self.assertEqual(allocation.counted_recovery_users, 2)
        self.assertEqual(allocation.background_prefills, 10)
        self.assertEqual(allocation.counted_background_prefills, 0)
        self.assertEqual(allocation.v_share, 1000)

    def test_suffix_only_recovery_is_included_but_ready_cache_and_returns_are_not(self):
        users = [self.user(0, remaining=0, suffix=100), self.user(1, remaining=0),
                 self.user(2, anchor=1)]
        self.assertTrue(needs_recovery_gpu(users[0], 1, self.params))
        self.assertFalse(needs_recovery_gpu(users[0], 1, self.params, allow_split=False))
        allocation = self.allocate("p1_fcfs_shared", users)
        self.assertEqual(allocation.counted_recovery_users, 1)

    def test_unprepared_and_wrong_target_use_hybrid_recovery(self):
        a, b = self.user(0), self.user(1, target=2)
        a.prep = None
        self.assertEqual(self.allocate("p1_fcfs_shared", [a, b]).counted_recovery_users, 2)

    def test_deferred_unsent_suffix_also_counts(self):
        u = self.user(0, remaining=0)
        u.prep.stream_suffix = False
        u.prep.suffix_tokens = 25
        self.assertEqual(self.allocate("p1_edf_priority", [u]).counted_recovery_users, 1)

    def test_v2_recovery_is_independent_of_preparation_order(self):
        users = [self.user(i) for i in range(7)] + [self.user(7, remaining=0)]
        for mode in ("shared", "priority"):
            self.assertEqual(self.allocate("p1_fcfs_" + mode, users),
                             self.allocate("p1_edf_" + mode, users))

    def test_legacy_defaults_match_original_formula(self):
        users = [self.user(i) for i in range(7)]
        users[0].prep = None
        for key in ("p1", "full"):
            p = v1_policy(key)
            allocation = handover_gpu_allocation(p, users, users, self.server, self.params, 6)
            bg = 0 if p.order_key is edf_key else 6
            self.assertEqual(allocation.v_share, self.server.prefill_share(1 + bg))
            self.assertEqual(allocation.counting, "legacy-v1")

    def test_invalid_accounting_switches_fail(self):
        p = diagnosis.make_policy("p1_fcfs_shared")
        for attr in ("recovery_gpu_mode", "recovery_counting"):
            old = getattr(p, attr)
            setattr(p, attr, "typo")
            with self.assertRaises(ValueError):
                handover_gpu_allocation(p, [], [], self.server, self.params, 0)
            setattr(p, attr, old)

    def test_planner_model_is_fixed_when_only_execution_order_changes(self):
        for planner in ("fcfs", "edf"):
            a = diagnosis.make_policy(f"full_plan-{planner}_gpu-fcfs_shared")
            b = diagnosis.make_policy(f"full_plan-{planner}_gpu-edf_shared")
            self.server.prefill_parallel = 1
            args = ([1] * 5, [0] * 5, 0, 1000, self.server, True)
            self.assertEqual(a._fluid_prefill(*args), b._fluid_prefill(*args))

    def test_planner_model_switch_has_effect_without_changing_execution_order(self):
        a = diagnosis.make_policy("full_plan-fcfs_gpu-fcfs_shared")
        b = diagnosis.make_policy("full_plan-edf_gpu-fcfs_shared")
        self.assertIs(a.order_key, b.order_key)
        self.server.prefill_parallel = 1
        args = ([1] * 5, [0] * 5, 0, 1000, self.server, True)
        self.assertNotEqual(a._fluid_prefill(*args), b._fluid_prefill(*args))

    def test_pallas_window_is_unchanged_at_identical_observations(self):
        for mode in ("shared", "priority"):
            a = diagnosis.make_policy("p1_fcfs_" + mode)
            b = diagnosis.make_policy("p1_edf_" + mode)
            for tokens in (100, 1000, 8000):
                self.assertEqual(a._select_window(5, tokens, 1000, 40, self.params),
                                 b._select_window(5, tokens, 1000, 40, self.params))

    def test_diagnostic_keeps_common_residual_recovery(self):
        user = self.user(0, remaining=300, suffix=50)
        decisions = [diagnosis.make_policy(key).plan_handover(
            user, self.server, self.params, 100, 10, True, None, 1) for key in diagnosis.RECIPES]
        self.assertTrue(all(decision == decisions[0] for decision in decisions))

    def test_stages_have_48_and_30_runs_without_overlap(self):
        def prepare(stage):
            return diagnosis.prepare(diagnosis.parser().parse_args(["--stage", stage]))
        core, common, specs = prepare("core")
        full, full_common, full_specs = prepare("full")
        all_tasks, _, _ = prepare("all")
        self.assertEqual((len(core), len(full), len(all_tasks)), (48, 30, 78))
        self.assertEqual(common, full_common)
        self.assertEqual(specs, full_specs)
        self.assertFalse({t["id"] for t in core} & {t["id"] for t in full})
        self.assertTrue(all(not s["detour"] and s["residual_split"] for s in specs.values()))

    def test_core_has_no_suffix_or_resource_occupancy_choices(self):
        for key, recipe in diagnosis.RECIPES.items():
            if recipe["stage"] != "core":
                continue
            spec = diagnosis.policy_spec(key)
            self.assertFalse(spec["planned_gpu"])
            self.assertFalse(spec["externality"])
            self.assertFalse(spec["suffix_choice"])
            self.assertEqual(spec["recovery_counting"], "all-recovery-v2")

    def test_direct_factor_contrasts_change_only_one_explicit_axis(self):
        mapping = {"prep-order": "gpu", "recovery-priority": "recovery", "planner-model": "planner"}
        for factor, left, right in diagnosis.contrasts():
            if factor not in mapping:
                continue
            a, b = diagnosis.RECIPES[left], diagnosis.RECIPES[right]
            differences = [key for key in a if a[key] != b[key]]
            self.assertEqual(differences, [mapping[factor]])

    def test_dry_run_does_not_enter_execute_or_create_files(self):
        for stage in ("core", "full", "all"):
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                path = Path(tmp) / "not-created"
                with patch.object(experiment, "execute", side_effect=AssertionError("execute called")):
                    self.assertEqual(diagnosis.main(["--stage", stage, "--output-dir", str(path)]), 0)
                self.assertFalse(path.exists())

    def test_audit_records_rates_without_mutating_inputs(self):
        users = [self.user(i) for i in range(7)]
        before = copy.deepcopy(users)
        allocation = self.allocate("p1_edf_priority", users)
        audit = CoordinationAudit()
        audit.recovery_allocation(1, 1, allocation)
        self.assertEqual(users, before)
        self.assertEqual(audit.summary()["recovery_gpu_undercounted_cohorts"], 0)
        self.assertAlmostEqual(audit.summary()["recovery_gpu_peak_demand_rate_ratio"], 1)
        self.assertEqual(audit.export()["recovery_gpu_allocations"][0]["counted_recovery_users"], 7)

    def test_diagnostic_execution_and_resume_with_mocked_engine_only(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args = diagnosis.parser().parse_args(["--seeds", "1", "--output-dir", tmp])
            tasks, common, specs = diagnosis.prepare(args)
            tasks = [t for t in tasks if t["policy"]["key"] in
                     ("sticky_fcfs_shared", "timing_fcfs_shared")]
            fixture = dict(memory_violations=0, memory_peak_budget_fraction=0,
                           memory_admissions=0, memory_releases=0, detours=0,
                           sit_mean_s=0, sit_p99_s=0, memory_defer_attempts=0,
                           memory_unused_reserved_mb_s=0)
            with patch.object(experiment, "precompute_trace", return_value=[]) as trace, \
                 patch.object(experiment, "run_policy", side_effect=lambda *a, **kw: dict(fixture)) as run:
                experiment.execute(args, tasks, common, specs,
                                   policy_factory=diagnosis.make_policy,
                                   report_builder=diagnosis.report_rows)
                self.assertEqual(trace.call_count, 1)
                self.assertEqual(run.call_count, 2)
                self.assertTrue(all(call.args[0].recovery_counting == "all-recovery-v2"
                                    for call in run.call_args_list))
            args.resume = True
            experiment.execute(args, tasks, common, specs,
                               policy_factory=diagnosis.make_policy,
                               report_builder=diagnosis.report_rows)
            report = next((Path(tmp) / "reports").glob("*/paired.csv"))
            self.assertIn("timing-spacing", report.read_text())

    def test_full_resume_includes_existing_core_record_without_running_engine(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            runs = Path(tmp) / "runs"
            runs.mkdir()
            (runs / "u192_s0_p1_fcfs_shared.json").touch()
            with patch.object(experiment, "execute") as execute:
                diagnosis.main(["--stage", "full", "--seeds", "1", "--execute",
                                "--resume", "--output-dir", tmp])
            args, tasks, _, _ = execute.call_args.args
            self.assertEqual(args.suite, "edf-full")
            self.assertEqual(len(tasks), 11)
            self.assertEqual(tasks[-1]["policy"]["key"], "p1_fcfs_shared")
            self.assertIs(execute.call_args.kwargs["policy_factory"], diagnosis.make_policy)
            self.assertIs(execute.call_args.kwargs["report_builder"], diagnosis.report_rows)

    def test_factor_reports_and_interaction_use_paired_seed_values(self):
        records = []
        for key, recipe in diagnosis.RECIPES.items():
            if recipe["stage"] != "core":
                continue
            # A synthetic metric: spacing effect -1 under FCFS, -2 under EDF.
            value = 10 - 2 * (recipe["gpu"] == "edf")
            if recipe["base"] == "timing":
                value -= 2 if recipe["gpu"] == "edf" else 1
            records.append(dict(task=dict(config=dict(users=192, seed=0), policy=diagnosis.policy_spec(key)),
                                metrics={name: value for name in diagnosis.METRICS}, audit=dict(summary={})))
        _, _, pairs = diagnosis.report_rows(records)
        interactions = [p for p in pairs if p["factor"] == "timing-by-prep-order-interaction"]
        self.assertEqual(len(interactions), 2)
        self.assertTrue(all(p["sit_mean_s_delta"] == -1 for p in interactions))
        self.assertTrue(all(p["sit_mean_s_ratio"] is None for p in interactions))

    def test_invalid_cohort_checkpoint_is_rejected(self):
        tasks, _, _ = diagnosis.prepare(diagnosis.parser().parse_args([]))
        task = tasks[0]
        allocation = dict(counting="all-recovery-v2", mode=task["policy"]["recovery_gpu_mode"],
                          counted_recovery_users=0, gpu_demand_users=7,
                          v_share=1000, capacity_tokens_s=4000)
        record = dict(status="complete", task=task, fingerprint="fixture",
                      metrics=dict(memory_violations=0, memory_peak_budget_fraction=0,
                                   memory_admissions=0, memory_releases=0, detours=0),
                      audit=dict(sit_events_s=[], summary=dict(sit_event_count=0),
                                 recovery_gpu_allocations=[allocation]))
        with self.assertRaisesRegex(ValueError, "recovery allocation"):
            experiment.validate_record(record, task, "fixture")


if __name__ == "__main__":
    unittest.main()
