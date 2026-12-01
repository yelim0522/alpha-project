import copy
import unittest
from unittest.mock import patch

import audit_common_resources as audit


class ResourceAuditTests(unittest.TestCase):
    def test_local_snapshot_control_passes_but_not_global_budget(self):
        self.assertEqual(audit.snapshot_control()["status"], "local_invariant_passed")
        self.assertEqual(audit.overlapping_recoveries()["overlapping_assigned_rates"], 2000)

    def test_both_snapshot_modes_can_double_spend_gpu(self):
        for mode in ("shared", "priority"):
            r = audit.simultaneous_preparation(mode)
            self.assertGreater(r["combined_tokens"], r["step_capacity_tokens"])

    def test_transfer_counter_is_not_a_physical_step_ledger(self):
        r = audit.instantaneous_transfer_booking()
        self.assertEqual(r["charged_in_step_mb"], 10)
        self.assertEqual(r["step_capacity_mb"], .5)

    def test_boundary_memory_is_unsupported_and_not_silently_safe(self):
        r = audit.boundary_memory_gap()
        self.assertGreater(r["built_destination_kv_mb"], 0)
        self.assertIn("not supported", r["reserved_mode_error"])

    def test_boundary_service_is_persistent_and_budgeted(self):
        self.assertEqual(audit.boundary_resource_control()["jobs_remaining"], 7)

    def test_activation_contract_is_explicit(self):
        r = audit.activation_difference()
        self.assertLess(r["boundary_completion_s"][1], r["prepared_same_step_cost_s"][1])

    def test_readiness_gate_rejects_current_and_stale_reports(self):
        report = audit.collect()
        self.assertEqual(len(report["checks"]), 8)
        self.assertFalse(report["ready_for_fair_figure_revalidation"])
        with self.assertRaisesRegex(ValueError, "not ready"):
            audit.require_ready(report)
        stale = copy.deepcopy(report)
        stale["source_sha256"] = {}
        with self.assertRaisesRegex(ValueError, "stale"):
            audit.require_ready(stale)


if __name__ == "__main__":
    unittest.main()
