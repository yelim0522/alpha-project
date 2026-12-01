import random
import unittest
from unittest.mock import patch

import coordination_diagnosis as exp


class DiagnosisTests(unittest.TestCase):
    def test_frozen_conditions(self):
        tasks = exp.tasks()
        self.assertEqual(len(tasks), 72)
        self.assertEqual(len({exp.name(t) for t in tasks}), 72)
        self.assertEqual({t['memory_mb'] for t in tasks if t['stage'] == 'users'}, {6000})
        for task in tasks:
            cfg = exp.config(task)
            self.assertEqual(cfg.vram_mb, task['memory_mb'])
            self.assertEqual(cfg.unified_gpu_order, 'fcfs')
            self.assertEqual((cfg.dt, cfg.steps), (.25, 2400))

    def test_observer_does_not_change_simulation(self):
        for key in exp.base.POLICIES:
            task = dict(exp.tasks()[0], users=16, seconds=30, policy=key)
            cfg = exp.config(task)
            servers = exp.base.build_servers(cfg, random.Random(999))
            trace = exp.base.precompute_trace(cfg, servers)
            plain = exp.unified_run.run_unified_policy(exp.make_policy(key), cfg, servers, trace)
            p = exp.make_policy(key)
            observer = exp.Observer(p)
            observer.install()
            audit = {}
            with patch.object(exp.unified_run, 'ResourceEngine', observer.engine_class()):
                measured = exp.unified_run.run_unified_policy(p, cfg, servers, trace, audit)
            self.assertEqual(plain, measured)
            self.assertGreater(len(observer.records), 0)
            exp.base.diagnostics(audit, measured, task)
            observer.summary(audit)

    def test_shared_input_validation(self):
        task = exp.tasks()[0]
        row = dict(task=task, config=vars(exp.config(task)), trace_sha256='a')
        exp.validate([row], [task])
        other = dict(task, memory_mb=12000, stage='memory')
        row2 = dict(task=other, config=vars(exp.config(other)), trace_sha256='b')
        with self.assertRaises(AssertionError):
            exp.validate([row, row2], [task, other])


if __name__ == '__main__':
    unittest.main()
