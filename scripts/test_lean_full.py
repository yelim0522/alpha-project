import copy
import random
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import lean_full as lean
import external_policy_pilot as pilot
from admission_cost_probe import semantic_digest
from environment import Server, CostParams, User
from migration_memory import MigrationMemory
from unified_resources import ResourceEngine, Job
from queue_forecast import QueueForecast, PreparationPlan
from queue_coordinated import QueueCoordinated


def engine(cap=2000):
    servers={1:Server(1,100,0,100,1000,100,cap,2)}
    return ResourceEngine(servers,memory=MigrationMemory(servers,.25))


class LeanTests(unittest.TestCase):
    def test_measurement_json_roundtrip_with_multidigit_user_ids(self):
        from lean_full_pilot import seal_measurement
        row=dict(traffic_records=[dict(reference_finished={2:1.,10:3.},
                                       chosen_finished={2:1.,10:3.})])
        saved=json.loads(json.dumps(seal_measurement(row,'test'),sort_keys=True))
        content={k:v for k,v in saved.items() if k!='record_sha256'}
        self.assertEqual(pilot.base.digest(content),saved['record_sha256'])

    def test_random_replay_exact_and_private(self):
        rng=random.Random(782)
        for case in range(40):
            e=engine(rng.choice((300,1000,2000)))
            for uid in range(rng.randrange(3)):
                gpu,link=rng.randrange(200,1200),rng.randrange(10,100)
                e.add(Job(('move',uid),uid,0,1,'recovery',0,0,gpu,link,
                          memory_required_mb=gpu*.25+link))
            e.advance(0,.0625)
            params=CostParams(kv_mb_per_token=.25,decode_rate=rng.choice((0,15)))
            plans=[PreparationPlan(uid,0,1,1,rng.randrange(500,1500),
                    rng.choice((.0625,.5,1.)),rng.choice((1.5,2.,3.)))
                    for uid in range(10,10+rng.randrange(1,4))]
            before=copy.deepcopy((e.jobs,e.memory.entries,e.ledger))
            args=(e,[],.0625,.0625,params,2000)
            expected=QueueForecast(*args).run(plans,horizon=8)
            got=lean.LeanForecast(*args).run(plans,horizon=8)
            self.assertGreaterEqual(got.pop('forecast_sent_mb'),0)
            self.assertEqual(expected,got,case)
            self.assertEqual(before,(e.jobs,e.memory.entries,e.ledger))

    def test_byte_ledger_matches_reference_execution(self):
        e=engine()
        for uid in range(3):
            e.add(Job(('move',uid),uid,0,1,'recovery',0,0,200,50,
                      memory_required_mb=100))
        opt=lean.clone(e)
        for step in range(40):
            for current in (e,opt):
                _,done=current.advance(step*.0625,.0625)
                for j in done:current.memory.release(j.key)
            self.assertEqual(e.jobs,opt.jobs)
            self.assertEqual(e.memory.entries,opt.memory.entries)
        self.assertEqual(sum(x['sent_mb'] for x in e.ledger),opt.ledger.sent_mb)

    def test_cache_invalidation_and_write_guard(self):
        e=engine(100)
        m=lean.LeanMemory(e.servers,.25)
        j=Job(('prep',1),1,0,1,'prep',0,2,100,0,memory_required_mb=60)
        m.admit([j],0);self.assertEqual(m.total(1),60)
        m.write(j,10)
        j.memory_required_mb=80;m.admit([j],1)
        self.assertEqual(m.total(1),80)
        m.promote(j.key,('move',1),1,10)
        self.assertEqual(m.total(1),80)
        j.key=('move',1)
        with self.assertRaises(AssertionError):m.write(j,71)
        m.release(j.key);self.assertEqual(m.total(1),0)
        self.assertEqual(m.events,[])

    def test_guard_rejects_pending_later_missing_and_no_saving(self):
        def item(mb=10,finished=None,pending=None,cost=1):
            return cost,None,dict(finished=finished or {1:2.,2:3.},
                pending=pending or [],forecast_sent_mb=mb)
        base=item()
        for bad in (item(mb=9,pending=[3]),item(mb=9,finished={1:2.1,2:3.}),
                    item(mb=9,finished={1:2.}),item(mb=10),item(mb=9,cost=1.1)):
            self.assertIs(lean.traffic_choice([bad],base,.0625),base)
        good=item(mb=9,cost=1.05)
        self.assertIs(lean.traffic_choice([good],base,.0625),good)
        self.assertEqual(lean.traffic_choice([good],item(pending=[3]),.0625)[2]['pending'],[3])

    def test_lazy_snapshot_precedes_mutation_and_tracks_changes(self):
        e=engine();u=User(1,0,0);u.anchor=0
        p=lean.LazyFull();p.reset();params=CostParams()
        def step(predictions):
            p.observe_execution(e,[u],0,.0625,params,2000)
            with patch.object(QueueCoordinated,'on_step',lambda *args:None):
                p.on_step(0,.0625,[u],e.servers,params,predictions,{},None)
        step({});self.assertIsNone(p.forecast)
        step({1:SimpleNamespace(target=1,t_ho=3)})
        self.assertIsNotNone(p.forecast)
        p.plans[1]=dict(target=1,t_ho=3,start=1)
        step({1:SimpleNamespace(target=1,t_ho=3)})
        self.assertIsNone(p.forecast)
        step({1:SimpleNamespace(target=1,t_ho=3.5)})
        self.assertIsNotNone(p.forecast)
        # Snapshot must not alias execution state.
        self.assertIsNot(p.forecast.engine,e)
        step({1:SimpleNamespace(target=0,t_ho=3)})
        self.assertIsNone(p.forecast)

    def test_oversize_not_treated_as_success_and_staged_rejected(self):
        e=engine(1);params=CostParams(kv_mb_per_token=.25,decode_rate=0)
        result=lean.LeanForecast(e,[],0,.0625,params,2000).run([
            PreparationPlan(1,0,1,1,1000,0,1)],horizon=2)
        self.assertEqual(result['finished'],{})
        self.assertEqual(result['pending'],[1])
        j=Job(('move',2),2,0,1,'recovery',0,0,100,0)
        e.add(j);j.work=object()
        with self.assertRaises(ValueError):lean.clone(e)

    def test_small_end_to_end_exact(self):
        task=dict(stage='lean-unit',cohort=4,spread=1.,background=2,slots=8,
                  seed=9500,policy='full',dt=.0625,episodes=1,seconds=60)
        records=[];policies=[]
        for cls in (QueueCoordinated,lean.LeanFull,lean.LazyFull):
            def factory(*args):
                p=cls();policies.append(p);return p
            with patch.object(pilot,'make_policy',factory):r=pilot.run_task(task)
            pilot.validate([pilot.seal(r,'test')],[task],'test')
            records.append(semantic_digest(r))
        self.assertEqual(len(set(records)),1)
        self.assertLess(policies[2].snapshot_count,policies[1].snapshot_count)


if __name__=='__main__':unittest.main()
