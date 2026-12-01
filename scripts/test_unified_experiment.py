import unittest
import unified_experiment as exp


class ExperimentTests(unittest.TestCase):
    def test_frozen_task_counts_and_common_execution(self):
        self.assertEqual(len(exp.tasks('settings')), 72)
        self.assertEqual(len(exp.tasks('representative')), 12)
        for task in exp.tasks('settings')+exp.tasks('representative'):
            cfg = exp.config(task)
            self.assertEqual(cfg.unified_gpu_order, 'fcfs')
            self.assertFalse(cfg.unified_recovery_priority)
            self.assertEqual(cfg.memory_mode, 'migration-reserved')
            self.assertEqual((cfg.min_context, cfg.max_context), (2000, 8000))

    def test_shared_sampling_carries_missed_session_reset(self):
        fine = []
        for i in range(8):
            row = (i, 0, 0, 0, 100, i == 2, 0, 0, 0, 0, False, 0, 0)
            fine.append(([row], {'sample': i}))
        coarse = exp.sample_trace(fine, .5)
        self.assertEqual([x[0][0][0] for x in coarse], [0, 4])
        self.assertFalse(coarse[0][0][0][5])
        self.assertTrue(coarse[1][0][0][5])
        self.assertEqual(coarse[1][1]['sample'], 4)
        self.assertFalse(fine[4][0][0][5])
        with self.assertRaises(ValueError):
            exp.sample_trace(fine, .3)


if __name__ == '__main__':
    unittest.main()
