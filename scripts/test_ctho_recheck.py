"""Regression checks for the isolated second audit, not the main benchmark."""
from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import patch

import recheck_ctho as audit


class RecheckTests(unittest.TestCase):
    def test_release_gap_survives_positive_work_filtering(self):
        rs = [audit.Request(0, 0, 1), audit.Request(1, 10, 100)]
        model = audit.Model(1, .5, 0, 1)
        self.assertEqual(audit.paper_transfer_bound(rs, model, 0), 91)
        self.assertEqual(audit.interval_transfer_bound(rs, model, 0), 100)
        self.assertEqual(audit.replay(rs, model, 0)['transfer_worst_s'], 100)

    def test_interpretations_report_successes_and_remaining_failures(self):
        c = audit.interpretation_checks()['counts']
        self.assertEqual(c['cases'], 1123)
        self.assertEqual(c['literal_mismatches'], 211)
        self.assertEqual(c['drop_zero_transfer_mismatches'], 74)
        self.assertEqual(c['interval_bound_mismatches'], 0)
        self.assertEqual(c['simultaneous_mismatches'], 0)
        self.assertEqual(c['continuously_busy_cases'], 532)
        self.assertEqual(c['continuously_busy_mismatches'], 0)

    def test_snapshot_checks_do_not_approve_original_or_main_suite(self):
        with patch.object(audit, 'interpretation_checks', return_value={}), \
             patch.object(audit, 'resource_checks', return_value=[]):
            r = audit.build_report()
        self.assertFalse(r['original_ctho_adoption'])
        self.assertFalse(r['main_evaluation_executed'])
        self.assertTrue(r['main_evaluation_hold'])

    def test_default_is_read_only_dry_run(self):
        with patch.object(audit, 'build_report', side_effect=AssertionError('execution')), \
             patch.object(audit, 'publish', side_effect=AssertionError('write')), \
             redirect_stdout(io.StringIO()) as output:
            audit.main([])
        self.assertIn('DRY RUN', output.getvalue())


if __name__ == '__main__':
    unittest.main()
