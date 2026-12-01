import copy
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import external_policy_pilot as pilot
from recovery_coordinated import QueueSplitFull, RecoveryFull
from test_compact_forecast import engine
from unified_resources import Job
from environment import CostParams
from admission_cost_probe import semantic_digest


class RecoveryCPUTests(unittest.TestCase):
    def test_random_boundaries_exact(self):
        rng = random.Random(9911)
        for case in range(32):
            e = engine(rng.choice((1,300,1000,2000)))
            for uid in range(rng.randint(1,5)):
                g,l = rng.randrange(0,1000),rng.uniform(0,150)
                e.add(Job(('move',uid),uid,0,rng.choice((1,2)),'recovery',0,0,g,l,
                    memory_required_mb=g*.25+l))
            outputs=[]
            for cls in (QueueSplitFull,RecoveryFull):
                private=copy.deepcopy(e)
                p=cls();p.reset()
                cfg=SimpleNamespace(dt=.0625,max_context=2000)
                p.bind_execution(private,cfg,CostParams(kv_mb_per_token=.25))
                p._current=(private,[],0,.0625,p.split_params,2000)
                p.prepare_resources(0)
                outputs.append((private.jobs,private.memory.entries,p.split_records,p.split_forecasts))
                count=p.split_forecasts;p.prepare_resources(0)
                self.assertEqual(count,p.split_forecasts)
            self.assertEqual(outputs[0],outputs[1],case)

    def test_small_whole_execution_exact(self):
        task=dict(stage='recovery-cpu-unit',cohort=8,spread=1.,background=2,slots=8,
            seed=9501,policy='full',dt=.0625,episodes=1,seconds=60)
        records=[]
        for cls in (QueueSplitFull,RecoveryFull):
            with patch.object(pilot,'make_policy',lambda *args:cls()):
                raw=pilot.run_task(task)
            pilot.validate([pilot.seal(raw,'unit')],[task],'unit')
            self.assertTrue(pilot.gate(raw));records.append(raw)
        self.assertEqual(semantic_digest(records[0]),semantic_digest(records[1]))


if __name__=='__main__':unittest.main()
