from contextlib import redirect_stdout
import copy
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import personal_guard_pilot as exp
from personal_guard_policy import PersonalGuard, QueueCoordinated, guard_violation
from environment import User, CostParams
from policies import PallasApprox


class GuardTests(unittest.TestCase):
    def fixture(self, harm=False, unresolved=False):
        p=PersonalGuard()
        u=User(0,0,0,tokens=1000)
        other=User(1,0,0,tokens=1000)
        p._users_now={0:u,1:other,99:User(99,0,0)}
        p.obs_rp={1:1000};p.obs_bw={1:100}
        pl=dict(uid=0,target=1,t_ho=5,start=4.,tw=1,dur=.1,stream=True,
                predicted_finish=4.25,predicted_admission=4.,created_t=0)
        kept=dict(uid=1,target=1,t_ho=5,start=3.,tw=2,dur=.1,stream=True)
        class Forecast:
            engine=SimpleNamespace(jobs={('move',99):SimpleNamespace(user_id=99)})
            def run(self, plans):
                new=next((x for x in plans if x.uid==0),None)
                finishes={1:5.,99:(100. if harm and new and new.start<4 else 3.)}
                if new and not (unresolved and new.start==2.):
                    finishes[0]=new.start+.25
                return dict(finished=finishes,prefix={x.uid:x.start+.1 for x in plans},
                            admitted={x.uid:x.start for x in plans},end=60.,pending=[])
        p.forecast=Forecast()
        return p,u,pl,kept

    def call(self, p,u,pl,kept):
        with patch.object(QueueCoordinated,'_plan_target',return_value=({0:copy.deepcopy(pl)},[])), \
             patch.object(PallasApprox,'_select_window',return_value=2.):
            return p._plan_target(SimpleNamespace(id=1),[(u,SimpleNamespace(t_ho=5))],[],[kept],0,.0625,CostParams())

    def test_repairs_new_plan_and_protects_existing_and_recovery(self):
        p,u,pl,kept=self.fixture();original=copy.deepcopy(kept)
        new,_=self.call(p,u,pl,kept)
        d=p.guard_records[0]
        self.assertEqual(d['status'],'repaired-new-plans')
        self.assertEqual(d['protected_ids'],[1,99])
        self.assertTrue(d['selected_check']['feasible'])
        self.assertLess(new[0]['start'],4.)
        self.assertEqual(kept,original)

    def test_no_feasible_candidate_keeps_full_and_logs_failure(self):
        p,u,pl,kept=self.fixture(harm=True)
        new,_=self.call(p,u,pl,kept)
        self.assertEqual(new[0],pl)
        self.assertEqual(p.guard_records[0]['status'],'no-feasible-candidate')
        self.assertFalse(p.guard_records[0]['selected_check']['feasible'])

    def test_unfinished_reference_is_not_success(self):
        p,u,pl,kept=self.fixture(unresolved=True)
        new,_=self.call(p,u,pl,kept)
        self.assertEqual(new[0],pl)
        self.assertEqual(p.guard_records[0]['status'],'reference-unresolved')
        self.assertEqual(p.guard_records[0]['reference_missing'],[0])
        self.assertFalse(guard_violation({'finished':{}},{0:10})['feasible'])

    def test_already_safe_does_not_change_decision(self):
        p,u,pl,kept=self.fixture();p.allowance=10
        new,_=self.call(p,u,pl,kept)
        self.assertEqual(new[0],pl)
        self.assertEqual(p.guard_records[0]['status'],'original-safe')

    def test_invalid_allowance(self):
        for value in (-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):PersonalGuard(value)

    def test_matrix_and_dry_run(self):
        self.assertEqual(len(exp.tasks()),27)
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp,'ROOT',Path(tmp)), \
             patch.object(exp,'make_manifest',return_value={'sources':{}}), \
             patch.object(exp,'run_task',side_effect=AssertionError('no simulation')):
            with redirect_stdout(io.StringIO()) as out:exp.main([])
            self.assertIn('DRY RUN',out.getvalue())
            self.assertEqual(list(Path(tmp).iterdir()),[])

    def test_disabled_guard_exact_reproduction(self):
        t=dict(exp.tasks()[1],cohort=4)
        a=exp.sweep.run_task(t)
        with patch.object(exp.base,'make_policy',return_value=PersonalGuard(enabled=False)):
            b=exp.sweep.run_task(t)
        for k in set(a)-{'elapsed_s'}:self.assertEqual(a[k],b[k],k)

    def test_small_run_roundtrip_and_resume(self):
        t=dict(exp.tasks()[2],cohort=4)
        r=exp.run_task(t);r['manifest_sha256']='test'
        exp.validate([r],[t],'test')
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp,'ROOT',Path(tmp)), \
             patch.object(exp,'tasks',return_value=[t]), \
             patch.object(exp,'make_manifest',return_value={'sources':{}}), \
             patch.object(exp,'run_task',return_value=copy.deepcopy(r)) as run:
            with redirect_stdout(io.StringIO()):
                exp.main(['--execute'])
                before={p:p.read_bytes() for p in Path(tmp).rglob('*') if p.is_file()}
                exp.main(['--execute'])
            self.assertEqual(run.call_count,1)
            self.assertEqual(before,{p:p.read_bytes() for p in Path(tmp).rglob('*') if p.is_file()})


if __name__=='__main__':unittest.main()
