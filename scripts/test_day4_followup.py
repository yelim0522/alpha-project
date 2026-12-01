"""No simulations: inspect intervention definitions and output isolation."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import day4_followup as driver
import day4_users
from environment import edf_key


class InterventionTests(unittest.TestCase):
    def test_common_controls(self):
        for key in driver.KEYS:
            p = driver.make_policy(key)
            self.assertIs(p.order_key, edf_key)
            self.assertIs(p.planning_order_key, edf_key)
            self.assertEqual(p.recovery_counting, "all-recovery-v2")
            self.assertEqual(p.recovery_gpu_mode, "priority")
            self.assertTrue(p.recovery_residual_split)
            spec = driver.policy_spec(key)
            self.assertFalse(spec["detour"])
            self.assertEqual(spec["memory_mode"], "reserved")

    def test_removal_switches(self):
        self.assertFalse(driver.make_policy("no-suffix").suffix_mode)
        self.assertFalse(driver.make_policy("no-social").social)
        # Existing no-occupancy also eliminates the estimated externality.
        self.assertFalse(driver.make_policy("no-occupancy").planned_k)

    def test_parts_and_capacity_isolation(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            for part, count, memory in (("base", 15, 6000), ("capacity", 6, 12000)):
                with patch.object(driver.experiment, "execute") as execute:
                    driver.main(["--part", part, "--execute", "--output-dir", tmp])
                args, tasks, common, _ = execute.call_args.args
                self.assertEqual(len(tasks), count)
                self.assertEqual(args.output_dir, Path(tmp) / part)
                self.assertTrue(all(t["config"]["vram_mb"] == memory for t in tasks))
                self.assertEqual(common["vram_mb"], memory)
                self.assertIn("day4_driver_sha256", common)

    def test_default_is_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp) / "absent"
            with patch.object(driver.experiment, "execute", side_effect=AssertionError("simulation")):
                driver.main(["--output-dir", str(path)])
            self.assertFalse(path.exists())

    def test_users_run_count_and_common_conditions(self):
        with contextlib.redirect_stdout(io.StringIO()), patch.object(driver.experiment, "execute") as execute:
            day4_users.main(["--execute"])
        _, tasks, common, specs = execute.call_args.args
        self.assertEqual(len(tasks), 36)
        self.assertEqual({t["config"]["users"] for t in tasks}, {32, 64, 128})
        self.assertTrue(all(t["config"]["vram_mb"] == 6000 for t in tasks))
        self.assertTrue(all(s["gpu_order"] == "EDF" and s["recovery_gpu_mode"] == "priority"
                            and s["recovery_counting"] == "all-recovery-v2" for s in specs.values()))
        self.assertIn("day4_users_sha256", common)


if __name__ == "__main__":
    unittest.main()
