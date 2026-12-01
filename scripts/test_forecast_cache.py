import copy
from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import forecast_cache_pilot as exp
from forecast_cache_policy import ForecastMemo, CachedFull, CachedReplan, QueueCoordinated
from queue_forecast import PreparationPlan


class MemoTests(unittest.TestCase):
    def fixture(self,capacity=128,enabled=True):
        calls=[]
        def run(plans,horizon=60.):
            calls.append((plans,horizon))
            return dict(finished={p.uid:p.start+1 for p in plans},pending=[99],end=horizon)
        f=SimpleNamespace(run=run,engine=object())
        return ForecastMemo(f,enabled,capacity),calls

    def plan(self,uid=0):return PreparationPlan(uid,1,2,1,1000.,4.,5.)

    def test_duplicate_and_result_mutation_isolation(self):
        m,calls=self.fixture();p=self.plan()
        a=m.run([p]);a['finished'][0]=999;a['pending'].clear()
        b=m.run([p]);self.assertEqual(b['finished'][0],5.);self.assertEqual(b['pending'],[99])
        b['finished'].clear();self.assertEqual(m.run([p])['finished'],{0:5.})
        self.assertEqual((len(calls),m.hits,m.requests),(1,2,3))

    def test_exact_all_fields_order_and_horizon(self):
        m,calls=self.fixture();p=self.plan();q=self.plan(1)
        m.run([p,q]);m.run([q,p]);m.run([p,q],horizon=30.)
        for k,v in dict(uid=3,session=2,epoch=3,target=2,tokens=1000.00001,start=4.00001,deadline=5.00001).items():
            m.run([replace(p,**{k:v}),q])
        self.assertEqual(len(calls),10);self.assertEqual(m.hits,0)

    def test_lru_bound_and_disabled(self):
        m,calls=self.fixture(capacity=2)
        for i in (0,1,0,2,1):m.run([self.plan(i)])
        self.assertEqual((m.hits,m.evaluations,m.evictions,m.peak_entries),(1,4,2,2))
        m,calls=self.fixture(enabled=False)
        m.run([self.plan()]);m.run([self.plan()])
        self.assertEqual((len(calls),m.hits,m.peak_entries),(2,0,0))

    def test_failure_not_cached_and_capacity_validation(self):
        for c in (0,-1,1.5):
            with self.assertRaises(ValueError):ForecastMemo(None,capacity=c)
        m,_=self.fixture()
        with patch.object(m.forecast,'run',side_effect=ValueError('duplicate')):
            with self.assertRaises(ValueError):m.run([self.plan()])
        self.assertEqual(len(m.cache),0)

    def test_scope_discard_and_exception_restore(self):
        p=CachedFull();memo,calls=self.fixture();p.forecast=memo.forecast
        original=p.forecast
        def plan(self,*args):
            self.forecast.run([]);self.forecast.run([])
            return {},[]
        with patch.object(QueueCoordinated,'_plan_target',plan):
            for t in (0.,1.):p._plan_target(SimpleNamespace(id=1),[],[],[],t,.0625,None)
        self.assertEqual(len(calls),2);self.assertIs(p.forecast,original)
        self.assertEqual([d['hits'] for d in p.cache_records],[1,1])
        with patch.object(QueueCoordinated,'_plan_target',side_effect=ValueError('test')):
            with self.assertRaises(ValueError):p._plan_target(SimpleNamespace(id=1),[],[],[],2.,.0625,None)
        self.assertIs(p.forecast,original)
        p.reset();self.assertEqual(p.cache_records,[]);self.assertIsNone(p.forecast)

    def test_two_policies_exact_run_and_pair_validation(self):
        for policy in ('queue-memory','replan'):
            ts=[dict(t,cohort=4) for t in exp.tasks() if t['cohort']==8 and t['seed']==4001 and t['policy']==policy]
            rows=[exp.run_task(t) for t in ts]
            for r in rows:r['manifest_sha256']='test'
            exp.validate(rows,ts,'test')
            self.assertEqual(exp.semantic(rows[0]),exp.semantic(rows[1]))
            bad=copy.deepcopy(rows);bad[1]['plan_decisions'][0]['t']+=.01
            with self.assertRaisesRegex(ValueError,'cache changed behavior'):exp.validate(bad,ts,'test')

    def test_matrix_and_dry_run(self):
        self.assertEqual(len(exp.tasks()),36)
        with tempfile.TemporaryDirectory() as tmp,patch.object(exp,'ROOT',Path(tmp)),patch.object(exp,'make_manifest',return_value={'sources':{}}),patch.object(exp,'run_task',side_effect=AssertionError('no simulation')):
            with redirect_stdout(io.StringIO()) as out:exp.main([])
            self.assertIn('DRY RUN',out.getvalue());self.assertEqual(list(Path(tmp).iterdir()),[])

    def test_roundtrip_immutable_resume(self):
        ts=[dict(t,cohort=4) for t in exp.tasks()[:2]]
        rs=[exp.run_task(t) for t in ts]
        with tempfile.TemporaryDirectory() as tmp,patch.object(exp,'ROOT',Path(tmp)),patch.object(exp,'tasks',return_value=ts),patch.object(exp,'make_manifest',return_value={'sources':{}}),patch.object(exp,'run_task',side_effect=copy.deepcopy(rs)) as run:
            with redirect_stdout(io.StringIO()):
                exp.main(['--execute']);before={p:p.read_bytes() for p in Path(tmp).rglob('*') if p.is_file()}
                exp.main(['--execute'])
            self.assertEqual(run.call_count,2)
            self.assertEqual(before,{p:p.read_bytes() for p in Path(tmp).rglob('*') if p.is_file()})


if __name__=='__main__':unittest.main()
