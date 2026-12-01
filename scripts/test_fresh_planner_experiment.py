import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import fresh_planner_experiment as pilot
from environment import Server
from policies import Coordinated
from unified_resources import ResourceEngine, Job


class PilotTests(unittest.TestCase):
    def test_frozen_edf_forecast_is_not_fcfs_prediction(self):
        srv = Server(1, 0, 0, 100, 1000, 40, 6000, 4)
        policy = Coordinated(suffix_mode=False, detour=False)
        predicted = policy._fluid_prefill([0]*100, [4]*100, 0, 1000, srv, True)[0]
        durations = {}
        for order in ('fcfs', 'edf'):
            engine = ResourceEngine({1: srv}, order)
            for i in range(4):
                engine.add(Job(('old', i), i, 0, 1, 'prep', 0, 20, 10000, 0))
            engine.advance(0, .25)
            candidate = Job(('new', 4), 4, 0, 1, 'prep', .25, 2, 1000, 0)
            engine.add(candidate)
            engine.advance(.25, 12)
            durations[order] = candidate.prefix_done_t - .25
        self.assertEqual(predicted, 1.)
        self.assertEqual(durations, {'fcfs': 10.75, 'edf': 1.})

    def test_frozen_matrix_and_common_executor(self):
        self.assertEqual(len(pilot.tasks()), 36)
        for t in pilot.tasks():
            cfg = pilot.exp.config(t)
            self.assertEqual(cfg.unified_gpu_order, 'fcfs')
            self.assertFalse(cfg.unified_recovery_priority)
            self.assertEqual(cfg.memory_mode, 'migration-reserved')
        for key in pilot.VARIANTS:
            self.assertFalse(pilot.make_policy(key).suffix_mode)

    def test_small_shared_engine_run(self):
        tasks = [dict(pilot.tasks()[0], users=16, seconds=20, policy=p) for p in pilot.VARIANTS]
        factory = pilot.exp.make_policy
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            paths = pilot.run_batch(tasks, Path(tmp), 'test')
            rows = [json.loads(Path(p).read_text()) for p in paths]
            pilot.exp.validate(rows, tasks)
            for row, task in zip(rows, tasks):
                pilot.validate_row(row, task, 'test')
                self.assertTrue(all(j.get('stream_suffix', True) for j in row['job_records']))
        self.assertIs(pilot.exp.make_policy, factory)


if __name__ == '__main__':
    unittest.main()
