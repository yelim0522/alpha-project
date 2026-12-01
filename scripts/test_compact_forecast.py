import copy
import random
import unittest
from unittest.mock import patch

import external_policy_pilot as pilot
from admission_cost_probe import semantic_digest
from environment import Server, CostParams
from migration_memory import MigrationMemory
from unified_resources import ResourceEngine, Job
from queue_forecast import PreparationPlan
from optimized_coordinated import LeanForecast, OptimizedQueueCoordinated
from compact_forecast import CompactForecast, CompactFull, SharedGrowthFull, clone


def engine(cap=1000, memory=True):
    servers={s:Server(s,s*100,0,100,1000,100,cap,2) for s in (1,2)}
    return ResourceEngine(servers,memory=MigrationMemory(servers,.25) if memory else None)


class CompactTests(unittest.TestCase):
    def test_random_replays_exact(self):
        rng=random.Random(8041)
        for case in range(70):
            e=engine(rng.choice((1,300,1000,2000)),case%3 != 0)
            for uid in range(rng.randrange(4)):
                g,l=rng.randrange(100,1200),rng.randrange(0,100)
                e.add(Job(('move',uid),uid,0,rng.choice((1,2)),'recovery',0,0,g,l,
                          memory_required_mb=g*.25+l))
            params=CostParams(kv_mb_per_token=.25,decode_rate=rng.choice((0,15)))
            plans=[PreparationPlan(uid,0,1,rng.choice((1,2)),rng.randrange(200,1500),
                      rng.choice((0.,.5,1.5)),rng.choice((1.,2.,3.)))
                   for uid in range(10,10+rng.randrange(1,5))]
            before=copy.deepcopy((e.jobs,e.memory.entries if e.memory else None))
            args=(e,[],0.,.0625,params,2000)
            expected=LeanForecast(*args).run(plans,horizon=8)
            for enabled in (False,True):
                f=CompactForecast(*args,share_growth=enabled)
                self.assertEqual(expected,f.run(plans,horizon=8),(case,enabled))
                self.assertEqual(expected,f.run(plans,horizon=8))
                if enabled and f.growth_misses:
                    self.assertGreater(f.growth_hits,0)
            self.assertEqual(before,(e.jobs,e.memory.entries if e.memory else None))

    def test_engine_boundaries_and_order_changes(self):
        e=engine()
        for uid in range(5):
            e.add(Job(('move',uid),uid,0,1,'recovery',0,uid,200,50,
                      memory_required_mb=100))
        opt=clone(e)
        for step in range(60):
            if step==3:
                for x in (e,opt):
                    x.jobs[('move',4)].release=.1875
            if step==6:
                for x in (e,opt):
                    x.cancel(('move',4))
                    x.add(Job(('move',9),9,0,2,'recovery',.375,.375,100,20,
                              memory_required_mb=45))
            for x in (e,opt):
                _,done=x.advance(step*.0625,.0625)
                for j in done:x.memory.release(j.key)
            self.assertEqual(e.jobs,opt.jobs)
            self.assertEqual(e.memory.entries,opt.memory.entries)
            self.assertEqual(sum(x['sent_mb'] for x in e.ledger),opt.ledger.sent_mb)
        with self.assertRaises(ValueError):opt.advance(0,.0625)

    def test_snapshot_growth_cache_exact_keys(self):
        f=CompactForecast(engine(),[],1.,.0625,CostParams(),2000,share_growth=True)
        a=PreparationPlan(1,0,1,1,1800.,2.,3.)
        b=PreparationPlan(2,0,1,1,1800.1,2.,3.)
        self.assertNotEqual(f.cell(a,1),f.cell(b,1))
        self.assertEqual(len(f.growth_cache),2)
        fresh=CompactForecast(engine(),[],2.,.0625,CostParams(),2000,share_growth=True)
        self.assertEqual(fresh.growth_cache,{})

    def test_end_to_end_exact(self):
        task=dict(stage='compact-unit',cohort=4,spread=1.,background=2,slots=8,
                  seed=9600,policy='full',dt=.0625,episodes=1,seconds=60)
        signatures=[]
        for cls in (OptimizedQueueCoordinated,CompactFull,SharedGrowthFull):
            with patch.object(pilot,'make_policy',lambda *args:cls()):
                raw=pilot.run_task(task)
            pilot.validate([pilot.seal(raw,'test')],[task],'test')
            signatures.append(semantic_digest(raw))
        self.assertEqual(len(set(signatures)),1)


if __name__=='__main__':unittest.main()
