import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import suffix_guard_experiment as pilot


class PilotTests(unittest.TestCase):
    def test_same_resources_and_frozen_reference_eligibility(self):
        tasks = pilot.tasks()
        self.assertEqual(len(tasks), 36)
        self.assertEqual({(t['users'], t['memory_mb']) for t in tasks}, {(128, 12000), (192, 6000)})
        for task in tasks:
            cfg = pilot.exp.config(task)
            self.assertEqual(cfg.unified_gpu_order, 'fcfs')
            self.assertFalse(cfg.unified_recovery_priority)
            self.assertEqual(cfg.memory_mode, 'migration-reserved')
            self.assertEqual(pilot.make_policy(task['policy']).detour_hops if hasattr(
                pilot.make_policy(task['policy']), 'detour_hops') else 0, 0)

    def test_new_variants_run_through_shared_engine_and_restore_factory(self):
        tasks = [dict(pilot.tasks()[0], users=16, seconds=20, policy=p)
                 for p in ('full', 'guarded', 'no-suffix')]
        old_factory = pilot.exp.make_policy
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            paths = pilot.run_batch(tasks, Path(tmp), 'test')
            rows = [json.loads(Path(p).read_text()) for p in paths]
            pilot.exp.validate(rows, tasks)
            for row, task in zip(rows, tasks):
                pilot.validate_row(row, task, 'test')
            self.assertTrue(all(j.get('stream_suffix', True) for j in rows[-1]['job_records']))
        self.assertIs(pilot.exp.make_policy, old_factory)


if __name__ == '__main__':
    unittest.main()
