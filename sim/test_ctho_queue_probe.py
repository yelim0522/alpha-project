import pickle
import unittest

from ctho_queue_probe import ArrivedRequest,SerialTransferEngine,simulate_snapshot,optimize_snapshot
from environment import Server
from migration_memory import MigrationMemory
from unified_resources import ResourceEngine,Job


def engine(budget=20, serial=True):
    s=Server(1,0,0,100,4,2,budget,2)
    cls=SerialTransferEngine if serial else ResourceEngine
    return cls({1:s},memory=MigrationMemory({1:s},1))


class QueueProbeTests(unittest.TestCase):
    def test_serial_link_uses_full_rate_and_reallocates_at_completion(self):
        e=engine()
        a=Job(('a',),0,0,1,'recovery',0,0,0,1)
        b=Job(('b',),1,0,1,'recovery',0,0,0,3)
        a.memory_required_mb,b.memory_required_mb=1,3
        e.add(a); e.add(b)
        _,done=e.advance(0,2)
        self.assertEqual([j.finished_t for j in done],[.5,2])
        self.assertEqual(sum(x['sent_mb'] for x in e.ledger),4)

    def test_production_default_still_shares_link(self):
        e=engine(serial=False)
        for uid,size in enumerate((1,3)):
            j=Job((uid,),uid,0,1,'recovery',0,0,0,size)
            j.memory_required_mb=size; e.add(j)
        _,done=e.advance(0,2)
        self.assertEqual([j.finished_t for j in done],[1,2])

    def test_optimizer_is_read_only_and_matches_explicit_candidate_minimum(self):
        e=engine(); rs=[ArrivedRequest(0,0,3),ArrivedRequest(1,0,4)]
        original=pickle.dumps(e)
        plan=optimize_snapshot(e,rs,range(5),0,dt=.125,horizon=20,activation=0)
        expected=min(simulate_snapshot(e,rs,p,0,.125,20,0)['all_worst_s'] for p in range(5))
        self.assertEqual(plan['best']['all_worst_s'],expected)
        self.assertEqual(pickle.dumps(e),original)
        self.assertFalse(plan['original_ctho_reproduction'])

    def test_memory_pressure_waits_and_releases(self):
        e=engine(budget=4)
        rs=[ArrivedRequest(0,0,4),ArrivedRequest(1,0,4)]
        r=simulate_snapshot(e,rs,4,0,.125,20,0)
        self.assertTrue(r['complete'])
        self.assertGreater(r['memory_defer_attempts'],0)
        self.assertLessEqual(r['memory_peak_reserved_mb'],4)
        self.assertEqual(r['memory_violations'],0)

    def test_unfinishable_job_not_counted_as_zero_wait_or_best(self):
        e=engine(budget=1); rs=[ArrivedRequest(0,0,2)]
        plan=optimize_snapshot(e,rs,[0,1,2],0,.125,1,0)
        self.assertIsNone(plan['best'])
        self.assertTrue(all(r['pending']==1 for r in plan['candidates']))

    def test_future_input_and_future_jobs_are_rejected(self):
        e=engine()
        with self.assertRaises(ValueError): simulate_snapshot(e,[ArrivedRequest(0,1,2)],1,0)
        e.add(Job(('future',),10,0,1,'recovery',2,2,2,0))
        with self.assertRaises(ValueError): simulate_snapshot(e,[ArrivedRequest(0,0,2)],1,0)

    def test_prior_work_is_charged_to_same_budget(self):
        e=engine()
        prior=Job(('prior',),10,0,1,'recovery',0,0,8,2)
        prior.memory_required_mb=10; e.add(prior)
        e.advance(0,.25)
        result=simulate_snapshot(e,[ArrivedRequest(0,.25,4)],2,.25,.125,20,0)
        self.assertEqual(result['completed'],2)
        self.assertIn(10,result['wait_s'])
        self.assertEqual((result['gpu_excess'],result['link_excess']),(0,0))
        self.assertTrue(all(event['gpu_tokens']<=event['gpu_capacity']+1e-8 for event in result['ledger']))


if __name__=='__main__': unittest.main()
