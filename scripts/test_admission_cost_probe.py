from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import patch

import admission_cost_probe as probe


class CostTests(unittest.TestCase):
    def test_matrix_and_fresh_development_seeds(self):
        ts=probe.tasks()
        self.assertEqual(len(ts),18)
        self.assertEqual({t['seed'] for t in ts},{9401,9402,9403})
        self.assertEqual({t['policy'] for t in ts},{'pallas','full'})
        self.assertTrue(all(t['seconds']==900 and t['dt']==.0625 for t in ts))

    def test_forecast_memory_not_double_counted(self):
        timer=probe.Timing();calls=[]
        def admit(*args):calls.append(args)
        timer.admission(admit,None,[1],0)
        timer.plan_depth=1
        timer.admission(admit,None,[1],0)
        self.assertEqual(len(calls),2)
        self.assertEqual(timer.totals['admit_active']['calls'],1)
        self.assertNotIn('admit_empty',timer.totals)

    def test_nested_plan_restores_scope_after_exception(self):
        class Policy:
            def _plan_target(self,*args):raise ValueError('stop')
        timer=probe.Timing();p=timer.attach(Policy())
        with self.assertRaises(ValueError):p._plan_target(type('S',(),{'id':1})(),[],[],[],0,.1,None)
        self.assertEqual(timer.plan_depth,0)
        self.assertEqual(timer.totals['plan_subset']['calls'],1)

    def test_semantic_digest_excludes_only_elapsed(self):
        self.assertEqual(probe.semantic_digest(dict(x=1,elapsed_s=1)),probe.semantic_digest(dict(x=1,elapsed_s=2)))
        self.assertNotEqual(probe.semantic_digest(dict(x=1)),probe.semantic_digest(dict(x=2)))

    def test_default_does_not_run_or_write(self):
        with patch.object(probe,'pair',side_effect=AssertionError('run')), \
             patch.object(probe.pilot.base,'publish',side_effect=AssertionError('write')), \
             redirect_stdout(io.StringIO()) as out:
            probe.main([])
        self.assertIn('DRY RUN',out.getvalue())

    def test_small_instrumented_pair_reproduces_raw_behavior(self):
        task=dict(probe.tasks()[0],cohort=2,seed=9399,seconds=60)
        for key in ('pallas','full'):
            task['policy']=key
            plain,_=probe.measure(task,False)
            measured,clock=probe.measure(task,True)
            self.assertEqual(probe.semantic_digest(plain),probe.semantic_digest(measured))
            self.assertIn('admit_active',clock['totals'])
            self.assertGreater(clock['totals']['simulator_total']['cpu_s'],0)
            self.assertEqual('plan_subset' in clock['totals'],key=='full')


if __name__=='__main__': unittest.main()
