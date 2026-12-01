"""Tiny mathematical checks only; never executes the unified performance suite."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import validate_ctho_joint as audit


class ValidationTests(unittest.TestCase):
    def test_oracle_handles_release_idle_and_zero_work(self):
        r = audit.Request
        self.assertEqual(audit.exhaustive_link_oracle([r(0,0,1),r(1,2,3)],0),3)
        self.assertEqual(audit.exhaustive_link_oracle([r(0,0,1),r(1,2,3)],1),2)
        self.assertEqual(audit.exhaustive_link_oracle([r(0,0,1),r(1,2,3)],3),0)

    def test_exhaustive_report_records_failures_not_false_pass(self):
        r = audit.check_tiny()
        self.assertEqual(r['integer_joint_cases'],618)
        self.assertEqual(r['fixed_prefix_link_oracle_checks'],1123)
        self.assertEqual(r['paper_eq18_mismatches'],211)
        self.assertEqual(r['paper_selected_grid_prefix_suboptimal_cases'],39)
        self.assertTrue(r['causal_reference_all_matched'])

    def test_seeded_checks_do_not_touch_final_evaluation_seeds(self):
        rs = audit.paper_shaped_checks()
        self.assertEqual({r['seed'] for r in rs},set(range(8601,8641)))
        self.assertFalse(set(range(9101,9151)) & {r['seed'] for r in rs})
        self.assertEqual(len(rs),40)

    def test_fairness_gate_is_not_approved(self):
        r = audit.integration_audit()
        self.assertFalse(r['adoption_approved'])
        self.assertTrue(r['final_900_runs_on_hold'])
        eight = next(x for x in r['capacity_examples'] if x['users']==8)
        self.assertEqual(eight['naive_gpu_overload_factor'],2)
        self.assertEqual(eight['cohort_full_context_reservation_model_mb'],8192)

    def test_dry_run_does_not_evaluate_or_write(self):
        # make source paths relative to real ROOT; inspect only evaluate/publish.
        with patch.object(audit,'build_report',side_effect=AssertionError('not dry')), \
             patch.object(audit,'publish',side_effect=AssertionError('write forbidden')), \
             redirect_stdout(io.StringIO()) as out:
            audit.main([])
        self.assertIn('DRY RUN',out.getvalue())


if __name__ == '__main__': unittest.main()
