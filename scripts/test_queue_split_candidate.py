import copy
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import external_policy_pilot as pilot
from queue_split_candidate import QueueSplitFull, replace_transfer, safe_result
from unified_resources import Job
from test_compact_forecast import engine
from environment import CostParams


class SplitTests(unittest.TestCase):
    def test_actual_replacement_before_service_and_pending_fallback(self):
        for cap in (1000,1):
            e=engine(cap)
            e.add(Job(('move',1),1,0,1,'recovery',0,0,0,100,memory_required_mb=100))
            p=QueueSplitFull();p.reset()
            cfg=SimpleNamespace(dt=.0625,max_context=2000)
            p.bind_execution(e,cfg,CostParams(kv_mb_per_token=.25))
            p._current=(e,[],0,.0625,p.split_params,2000)
            p.prepare_resources(0)
            j=e.jobs[('move',1)]
            if cap==1000:
                self.assertEqual(len(p.split_records),1)
                self.assertEqual(j.link_remaining,50)
                self.assertEqual(j.gpu_remaining,200)
            else:
                self.assertEqual(p.split_records,[])
                self.assertEqual(j.link_remaining,100)
            self.assertEqual(j.gpu_done+j.link_done,0)
            count=p.split_forecasts;p.prepare_resources(0)
            self.assertEqual(count,p.split_forecasts)

    def test_conservation_and_reservation(self):
        j=Job(('move',1),1,0,1,'recovery',0,0,400,100,memory_required_mb=200)
        old=copy.deepcopy(j)
        self.assertEqual(replace_transfer(j,.25,.25),25)
        self.assertEqual((j.gpu_remaining,j.link_remaining),(500,75))
        self.assertEqual(j.minimum_memory(.25),old.minimum_memory(.25))
        self.assertEqual(j.memory_required_mb,old.memory_required_mb)
        j.gpu_done=1
        with self.assertRaises(ValueError):replace_transfer(j,.5,.25)

    def test_guard_all_known_users(self):
        base=dict(pending=[],finished={1:2.,2:3.},forecast_sent_mb=10.)
        good=dict(pending=[],finished={1:2.,2:3.},forecast_sent_mb=9.)
        self.assertTrue(safe_result(good,base))
        for changes in (dict(pending=[3]),dict(finished={1:2.}),
                        dict(finished={1:2.,2:3.0625}),dict(forecast_sent_mb=9.1)):
            self.assertFalse(safe_result(dict(good,**changes),base))

    def test_small_whole_execution(self):
        task=dict(stage='split-unit',cohort=4,spread=1.,background=2,slots=8,
                  seed=9500,policy='full',dt=.0625,episodes=1,seconds=60)
        with patch.object(pilot,'make_policy',lambda *args:QueueSplitFull()):
            raw=pilot.run_task(task)
        pilot.validate([pilot.seal(raw,'test')],[task],'test')
        self.assertTrue(pilot.gate(raw))
        for r in raw['external_events']:
            self.assertAlmostEqual(r['before_gpu_tokens']*.25+r['before_transfer_mb'],
                                   r['after_gpu_tokens']*.25+r['after_transfer_mb'])
            self.assertEqual(set(r['reference_finished']),set(r['chosen_finished']))
            self.assertTrue(all(r['chosen_finished'][u]<=v+1e-9
                                for u,v in r['reference_finished'].items()))


if __name__=='__main__':unittest.main()
