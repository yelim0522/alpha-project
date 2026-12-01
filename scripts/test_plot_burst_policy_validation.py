"""Audit figure statistics without importing matplotlib."""
import copy
import csv
import json
from pathlib import Path
import unittest

import plot_burst_policy_validation as plot


class PlotPolicyValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = plot.default_result_dir()
        cls.seed_path = cls.directory / "reports/users_all_seeds.csv"
        cls.rows = plot.read_rows(cls.seed_path)
        cls.manifest = json.loads((cls.directory / "manifest.json").read_text())
        cls.report = json.loads((cls.directory / "reports/users_all.json").read_text())

    def test_complete_real_design_and_known_means(self):
        indexed = plot.validate(self.rows, self.manifest, self.report)
        self.assertEqual(len(indexed), 720)
        rows = plot.main_plot_rows(indexed)
        self.assertEqual(len(rows), 72)
        full36 = next(r for r in rows if r["cohort_users"] == 36 and
                      r["policy"] == "queue-memory" and r["metric"] == "cohort_mean_seed_mean_s")
        self.assertAlmostEqual(full36["mean"], 8.556712962962964)
        self.assertNotIn("replan", {r["policy"] for r in rows})

    def test_replan_diagnostic_is_paired_and_inconclusive(self):
        indexed = plot.validate(self.rows, self.manifest, self.report)
        rows = plot.replan_plot_rows(indexed)
        self.assertEqual(len(rows), 6)
        for row in rows:
            self.assertLessEqual(row["wait_difference_ci95_low"], 0)
            self.assertGreaterEqual(row["wait_difference_ci95_high"], 0)
            self.assertGreaterEqual(row["runtime_overhead_pct"], 0)
            self.assertLessEqual(row["replan_accepted"], row["replan_batches"])

    def test_incomplete_duplicate_nonfinite_and_failure_rejected(self):
        for changed in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                plot.validate(changed, self.manifest, self.report)
        changed = copy.deepcopy(self.rows)
        changed[0]["cohort_mean_seed_mean_s"] = "nan"
        with self.assertRaises(ValueError):
            plot.validate(changed, self.manifest, self.report)
        changed = copy.deepcopy(self.rows)
        changed[0]["cohort_pending_total"] = "1"
        with self.assertRaises(ValueError):
            plot.validate(changed, self.manifest, self.report)

    def test_manifest_and_report_mismatch_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["tasks"] = manifest["tasks"][:-1]
        with self.assertRaises(ValueError):
            plot.validate(self.rows, manifest, self.report)
        report = copy.deepcopy(self.report)
        report["runs"] = 719
        with self.assertRaises(ValueError):
            plot.validate(self.rows, self.manifest, report)


if __name__ == "__main__":
    unittest.main()
