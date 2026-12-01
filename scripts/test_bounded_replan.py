import copy
from contextlib import redirect_stdout
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import bounded_replan_pilot as exp
from bounded_replan_policy import BoundedReplan, QueueCoordinated, assess, MAX_TRIALS
from environment import User, CostParams
from policies import PallasApprox


class ReplanTests(unittest.TestCase):
    def test_group_max_and_recovery_protection(self):
        before={'finished':{0:8.,1:7.,2:5.}}
        after={'finished':{0:6.,1:8.1,2:5.}}
        d={0:0.,1:0.,2:0.};g={'preparation':[0,1],'recovery':[2]}
        self.assertIn('preparation-harm',assess(before,after,d,g,{},.0625)['reasons'])
        after={'finished':{0:6.,1:7.,2:5.1}}
        self.assertIn('recovery-harm',assess(before,after,d,g,{},.0625)['reasons'])

    def test_cumulative_positive_harm_not_reset(self):
        a={'finished':{0:8.,1:5.}};b={'finished':{0:7.,1:5.2}}
        args=({0:0.,1:0.},{'preparation':[0,1]}, {1:.1},.0625)
        self.assertIn('cumulative-harm',assess(a,b,*args)['reasons'])
        self.assertTrue(assess(a,b,args[0],args[1],{},.0625)['ok'])

    def test_missing_nonfinite_and_minimum_gain(self):
        a={'finished':{0:5.}}
        for b in ({'finished':{}},{'finished':{0:float('nan')}}):
            self.assertEqual(assess(a,b,{0:0.},{}, {},.0625)['reasons'],['unresolved'])
        self.assertIn('insufficient-gain',assess(a,{'finished':{0:4.99}},{0:0.},{},{},.0625)['reasons'])

    def fixture(self, start=4., harm=False, unresolved=False):
        p=BoundedReplan()
        p._users_now={i:User(i,0,0,tokens=1000) for i in (0,1,99)}
        p.obs_rp={1:1000};p.obs_bw={1:100}
        p.replan_last[(1,0,1)]=6.
        old=dict(uid=1,target=1,t_ho=5.,start=start,tw=1.,dur=1.,stream=True)
        new=dict(uid=0,target=1,t_ho=6.,start=3.,tw=3.,dur=1.,stream=True)
        class Forecast:
            preps={}
            engine=SimpleNamespace(jobs={'recovery':SimpleNamespace(user_id=99,target=1,release=1.,background=False)})
            def run(self,plans):
                s=next(x.start for x in plans if x.uid==1)
                f={0:6.25,1:7. if s==start else 5.5,99:4. if harm and s!=start else 3.}
                if unresolved:f.pop(99)
                return dict(finished=f,prefix={x.uid:x.start+.1 for x in plans},admitted={},end=60.)
        p.forecast=Forecast()
        return p,old,new

    def call(self,p,old,new,t=0.):
        with patch.object(QueueCoordinated,'_plan_target',return_value=({0:copy.deepcopy(new)},[])),patch.object(PallasApprox,'_select_window',return_value=2.):
            return p._plan_target(SimpleNamespace(id=1),[],[],[old],t,.0625,CostParams())

    def test_replans_retained_only_and_fires_immediate_once(self):
        p,old,new=self.fixture();before=copy.deepcopy(new)
        ns,tr=self.call(p,old,new)
        d=p.replan_records[-1]
        self.assertEqual(d['status'],'accepted')
        self.assertEqual(old['start'],0.)
        self.assertEqual(ns[0],before)
        self.assertEqual([u.id for u,_ in tr],[1])
        self.assertLessEqual(len(d['trials']),MAX_TRIALS)
        self.assertEqual(p._chosen[1]['start'],old['start'])
        old['start']=4.;p.replan_last[(1,0,1)]=6.
        self.call(p,old,new)
        self.assertEqual(p.replan_records[-1]['status'],'no-eligible-plan')

    def test_due_plan_not_moved(self):
        p,old,new=self.fixture(start=0.)
        self.call(p,old,new)
        self.assertEqual(p.replan_records[-1]['status'],'no-eligible-plan')
        self.assertEqual(old['start'],0.)

    def test_unchanged_forecast_does_not_search(self):
        p,old,new=self.fixture();p.replan_last[(1,0,1)]=7.
        self.call(p,old,new)
        self.assertEqual(p.replan_records[-1]['status'],'no-degradation')
        self.assertEqual(p.replan_records[-1]['extra_forecast_calls'],1)

    def test_failure_and_unresolved_preserve_plans(self):
        for kw,status in [(dict(harm=True),'no-acceptable-candidate'),(dict(unresolved=True),'reference-unresolved')]:
            p,old,new=self.fixture(**kw);expected=copy.deepcopy(old)
            self.call(p,old,new)
            self.assertEqual(p.replan_records[-1]['status'],status)
            self.assertEqual(old,expected)

    def test_live_job_excluded(self):
        p,old,new=self.fixture()
        p.forecast.engine.jobs['prep']=SimpleNamespace(user_id=1,target=1,background=True)
        p.forecast.preps={1:(None,SimpleNamespace(deadline=5.))}
        self.call(p,old,new)
        self.assertEqual(p.replan_records[-1]['status'],'no-eligible-plan')

    def test_parent_executes_newly_due_replanned_trigger(self):
        p,old,new=self.fixture();p.plans={1:old}
        predictions={i:SimpleNamespace(target=1,t_ho=5. if i==1 else 6.) for i in (0,1)}
        with patch.object(QueueCoordinated,'_plan_target',return_value=({0:copy.deepcopy(new)},[])),patch.object(PallasApprox,'_select_window',return_value=2.),patch.object(p,'_observe'),patch.object(p,'_memory_gate',return_value=True),patch.object(p,'_trigger') as trigger:
            p.on_step(0.,.0625,[p._users_now[0],p._users_now[1]],{1:SimpleNamespace(id=1)},CostParams(),predictions,{},None)
        self.assertEqual(trigger.call_count,1)
        self.assertEqual(trigger.call_args.args[0].id,1)
        self.assertEqual(trigger.call_args.kwargs['planned'],0.)

    def test_search_budget_is_hard_cap(self):
        p,old,new=self.fixture()
        kept=[]
        for i in range(1,14):
            p._users_now[i]=User(i,0,0,tokens=1000)
            kept.append(dict(old,uid=i))
            p.replan_last[(i,0,1)]=6.
        class Forecast:
            preps={}
            engine=SimpleNamespace(jobs={})
            def run(self,plans):
                return dict(finished={q.uid:7. for q in plans},prefix={},admitted={},end=60.)
        p.forecast=Forecast()
        with patch.object(QueueCoordinated,'_plan_target',return_value=({0:new},[])),patch.object(PallasApprox,'_select_window',return_value=2.):
            p._plan_target(SimpleNamespace(id=1),[],[],kept,0.,.0625,CostParams())
        self.assertEqual(len(p.replan_records[-1]['trials']),MAX_TRIALS)
        self.assertEqual(p.replan_records[-1]['extra_forecast_calls'],MAX_TRIALS+1)

    def test_disabled_exact_full_reproduction(self):
        t=dict(exp.tasks()[1],cohort=4)
        a=exp.sweep.run_task(t)
        with patch.object(exp.base,'make_policy',return_value=BoundedReplan(enabled=False)):
            b=exp.sweep.run_task(t)
        for k in set(a)-{'elapsed_s'}:self.assertEqual(a[k],b[k],k)

    def test_dry_run_no_files_or_simulation(self):
        self.assertEqual(len(exp.tasks()),36)
        with tempfile.TemporaryDirectory() as tmp,patch.object(exp,'ROOT',Path(tmp)),patch.object(exp,'make_manifest',return_value={'sources':{}}),patch.object(exp,'run_task',side_effect=AssertionError('no simulation')):
            with redirect_stdout(io.StringIO()) as out:exp.main([])
            self.assertIn('DRY RUN',out.getvalue());self.assertEqual(list(Path(tmp).iterdir()),[])

    def test_small_run_validate_and_immutable_resume(self):
        t=dict(exp.tasks()[3],cohort=4)
        r=exp.run_task(t);r['manifest_sha256']='test'
        exp.validate([r],[t],'test')
        with tempfile.TemporaryDirectory() as tmp,patch.object(exp,'ROOT',Path(tmp)),patch.object(exp,'tasks',return_value=[t]),patch.object(exp,'make_manifest',return_value={'sources':{}}),patch.object(exp,'run_task',return_value=copy.deepcopy(r)) as run:
            with redirect_stdout(io.StringIO()):
                exp.main(['--execute'])
                before={p:p.read_bytes() for p in Path(tmp).rglob('*') if p.is_file()}
                exp.main(['--execute'])
            self.assertEqual(run.call_count,1)
            self.assertEqual(before,{p:p.read_bytes() for p in Path(tmp).rglob('*') if p.is_file()})

    def test_two_digit_ids_validate_before_and_after_json(self):
        import json
        t=dict(exp.tasks()[3],cohort=16)
        r=exp.run_task(t);r['manifest_sha256']='test'
        exp.validate([r],[t],'test')
        exp.validate([json.loads(json.dumps(r,sort_keys=True))],[t],'test')


if __name__=='__main__':unittest.main()
