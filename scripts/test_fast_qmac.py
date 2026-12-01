import copy
import random
import unittest
from unittest.mock import patch

import external_policy_pilot as pilot
from compact_forecast import CompactForecast
from fast_qmac import FastForecast, ForecastMemory, PlanningMemo, FastRecoveryFull, fast_clone
from recovery_coordinated import RecoveryFull
from test_compact_forecast import engine
from unified_resources import Job
from environment import CostParams
from queue_forecast import PreparationPlan
from migration_memory import Reservation
from admission_cost_probe import semantic_digest


class FastQMACTests(unittest.TestCase):
    def test_random_forecasts_exact_and_snapshot_immutable(self):
        rng=random.Random(10121)
        for case in range(80):
            e=engine(rng.choice((1,300,1000,4000)),case%3!=0)
            for uid in range(rng.randrange(5)):
                g,l=rng.randrange(50,1600),rng.randrange(0,200)
                e.add(Job(('move',uid),uid,0,rng.choice((1,2)),'recovery',0,0,g,l,
                    memory_required_mb=g*.25+l))
            plans=[PreparationPlan(uid,0,1,rng.choice((1,2)),rng.randrange(200,1800),
                rng.choice((0.,.5,1.5)),rng.choice((1.,2.,3.)))
                for uid in range(10,10+rng.randrange(0,6))]
            args=(e,[],0.,.0625,CostParams(kv_mb_per_token=.25,decode_rate=rng.choice((0,15))),2000)
            before=copy.deepcopy((e.jobs,e.memory.entries if e.memory else None))
            expected=CompactForecast(*args,share_growth=True).run(plans,horizon=8)
            f=FastForecast(*args,share_growth=True)
            self.assertEqual(expected,f.run(plans,horizon=8),case)
            self.assertEqual(expected,f.run(plans,horizon=8),case)
            self.assertEqual(before,(e.jobs,e.memory.entries if e.memory else None))

    def test_memory_checks_not_disabled(self):
        e=engine(100)
        for entry in (Reservation(1,101,0),Reservation(1,10,11),
                      Reservation(1,10,float('nan')),Reservation(1,10,-1)):
            e.memory.entries={('a',):entry}
            with self.assertRaises(AssertionError):fast_clone(e)
        m=ForecastMemory(engine().servers,.25)
        m.entries={('a',):Reservation(1,.1,0),('b',):Reservation(1,.2,0)}
        m.audit();self.assertEqual(m.total(1),sum((.1,.2)))
        m.entries[('a',)].reserved=.4;m.audit()
        self.assertEqual(m.total(1),sum((.4,.2)))

    def test_exact_memo_keys_and_result_isolation(self):
        f=FastForecast(engine(),[],0.,.0625,CostParams(),2000,share_growth=True)
        memo=PlanningMemo(f,capacity=2)
        a=PreparationPlan(10,0,1,1,500.,0.,1.)
        b=PreparationPlan(11,0,1,1,500.,0.,1.)
        expected=memo.run([a],2.)
        cached=memo.run([a],2.);cached['finished'][10]=-1
        self.assertEqual(expected,memo.run([a],2.))
        self.assertEqual(memo.hits,2)
        memo.run([a,b],2.);memo.run([b,a],2.)
        self.assertEqual(memo.evaluations,3)
        memo.run([a],2.);self.assertEqual(memo.evaluations,4)
        memo.run([a],3.);self.assertEqual(memo.evaluations,5)

    def test_whole_execution_with_prediction_changes(self):
        scenario=pilot.base.scenario
        for mode in ('normal','dropout','deadline','target'):
            def changed(t,cfg):
                servers,trace,meta=scenario(t,cfg)
                for i,(_,preds) in enumerate(trace):
                    for uid,p in list(preds.items()):
                        if mode=='dropout' and i%5==0:preds.pop(uid)
                        elif mode=='deadline' and i%4<2:p.t_ho+=.5
                        elif mode=='target' and i%6==0:p.target=0
                return servers,trace,meta
            task=dict(stage='fast-qmac-unit',cohort=8,spread=1.,background=2,slots=8,
                seed=9501,policy='full',dt=.0625,episodes=1,seconds=60)
            signatures=[]
            with patch.object(pilot.base,'scenario',changed):
                for cls in (RecoveryFull,FastRecoveryFull):
                    with patch.object(pilot,'make_policy',lambda *args:cls()):raw=pilot.run_task(task)
                    pilot.validate([pilot.seal(raw,'unit')],[task],'unit')
                    self.assertTrue(pilot.gate(raw));signatures.append(semantic_digest(raw))
            self.assertEqual(*signatures,mode)


if __name__=='__main__':unittest.main()
