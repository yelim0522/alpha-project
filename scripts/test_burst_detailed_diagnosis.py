import unittest

import burst_detailed_diagnosis as diag


class DetailedDiagnosisTests(unittest.TestCase):
    def test_frozen_matrix(self):
        ts=diag.tasks()
        self.assertEqual(len(ts),18)
        self.assertEqual({t['policy'] for t in ts},{'early','queue-memory'})
        self.assertEqual({t['seed'] for t in ts},{1001,1002,1003})

    def test_observation_does_not_change_both_policies(self):
        for policy in ('early','queue-memory'):
            t=dict(diag.tasks()[0],policy=policy,seconds=35,episodes=1)
            baseline=diag.exp.run_task(t)
            observed=diag.run_task(t)
            for key in ('summary','events','cohort','forecast_records','forecast_calls','trace_sha256'):
                self.assertEqual(observed['result'][key],baseline[key])
            details=observed['details']
            self.assertEqual(len(details['cases']),8)
            self.assertAlmostEqual(details['summary']['mean_sit'],baseline['cohort']['mean_s'])
            self.assertEqual(sum(j['memory_attempts'] for j in details['all_jobs']),
                             baseline['summary']['memory_defer_attempts'])
            if policy=='queue-memory':
                self.assertEqual(len(details['decisions']),8)
                for d in details['decisions']:
                    chosen=next(c for c in d['candidates'] if c['start']==d['plan']['start'])
                    self.assertAlmostEqual(chosen['cost'],min(c['cost'] for c in d['candidates']))

    def test_gpu_wait_and_memory_episodes_nonnegative(self):
        t=dict(diag.tasks()[0],policy='queue-memory',slots=4,seconds=35,episodes=1)
        r=diag.run_task(t)
        for j in r['details']['all_jobs']:
            self.assertGreaterEqual(j['gpu_wait_s'],0)
            self.assertGreaterEqual(j['memory_block_s'],0)
            self.assertLessEqual(j['memory_block_episodes'],j['memory_attempts'])
            self.assertAlmostEqual(j['memory_block_s'],j['memory_attempts']*t['dt'])
            self.assertGreaterEqual(j['reserved_mb_s']+1e-7,j['actual_mb_s'])


if __name__=='__main__':unittest.main()
