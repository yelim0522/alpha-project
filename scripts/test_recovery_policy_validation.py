"""Preparation-only checks: real trace generation/service is never called."""
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import recovery_policy_validation as exp
from test_external_policy_pilot import fake_record as base_fake
from compact_forecast import SharedGrowthFull
from queue_split_candidate import QueueSplitFull


def fake_record(task):
    r=base_fake(task)
    r['summary']['unified_gpu_tokens']=100.
    r.update(elapsed_s=1.,policy_name='fixture',policy_label=exp.LABELS[task['policy']],
        implementation=exp.IMPLEMENTATIONS[task['policy']],timing=dict(cpu_s=.5,wall_s=1.),
        external_events=[],forecast_calls=0,snapshot_count=0,split_forecasts=0,split_choices=0)
    return r


class PreparationTests(unittest.TestCase):
    def test_matrix_and_policy_isolation(self):
        tasks=exp.tasks()
        self.assertEqual(len(tasks),270)
        self.assertEqual(len({exp.pilot.base.name(t) for t in tasks}),270)
        self.assertEqual({t['seed'] for t in tasks},set(range(9801,9831)))
        for n in exp.COHORTS:
            first=[]
            for s in exp.SEEDS:
                ts=[t for t in tasks if t['cohort']==n and t['seed']==s]
                self.assertEqual({t['policy'] for t in ts},set(exp.POLICIES))
                first.append(ts[0]['policy'])
                for t in ts:
                    c=exp.pilot.config(t)
                    self.assertEqual((c.users,c.vram_mb,c.dt,c.steps*c.dt),(n+2,8192,.0625,900))
            self.assertEqual([first.count(p) for p in exp.POLICIES],[10,10,10])
        cfg=exp.pilot.config(tasks[0])
        full=exp.make_policy('full',cfg)
        self.assertIs(type(full),SharedGrowthFull)
        self.assertFalse(hasattr(full,'prepare_resources'))
        self.assertIs(type(exp.make_policy('recovery',cfg)),QueueSplitFull)
        self.assertEqual(type(exp.make_policy('pallas',cfg)).__name__,'PallasAligned')

    def test_dry_run_never_runs_or_writes(self):
        with patch.object(exp,'execute',side_effect=AssertionError('forbidden')), \
             patch.object(exp,'experiment_lock',side_effect=AssertionError('forbidden')), \
             patch.object(exp.pilot.base,'scenario',side_effect=AssertionError('forbidden')), \
             redirect_stdout(io.StringIO()) as out:
            exp.main([])
        self.assertIn('270/270',out.getvalue());self.assertIn('DRY RUN',out.getvalue())

    def test_manifest_tracks_frozen_code_and_guards(self):
        m=exp.make_manifest(exp.tasks());exp.pilot.source_check(m)
        for name in ('scripts/recovery_policy_validation.py','scripts/queue_split_candidate.py',
                     'sim/compact_forecast.py','sim/optimized_coordinated.py',
                     'sim/unified_resources.py','sim/migration_memory.py'):
            self.assertIn(name,m['sources'])
        self.assertEqual(m['recovery_fractions'],[.1,.25,.5])
        self.assertEqual(m['recovery_min_saving_model_mb'],1.)

    def test_mock_adapter_and_integer_key_serialization(self):
        for t in exp.tasks()[:3]:
            fake=fake_record(t)
            def stub(policy,cfg,servers,trace,audit):
                self.assertEqual(type(policy).__name__,fake['implementation'])
                audit.update(events=fake['events'],ledger=[],memory=SimpleNamespace(events=[]))
                return fake['summary']
            with patch.object(exp.pilot.base,'scenario',return_value=([],[([], {})],[])), \
                 patch.object(exp.pilot.base,'diagnostics',return_value=fake['diagnostics']), \
                 patch.object(exp.pilot,'run_unified_policy',side_effect=stub):
                r=exp.pilot.seal(exp.run_task(t),'unit')
            exp.validate_record(r,t,'unit')
            saved=json.loads(json.dumps(r,sort_keys=True))
            self.assertEqual(saved['record_sha256'],exp.pilot.base.digest({k:v for k,v in saved.items() if k!='record_sha256'}))

    def test_reports_paired_metrics_and_individuals(self):
        rows=[]
        for t in exp.tasks():
            r=fake_record(t);r['summary']['transfer_mb']={'pallas':120.,'full':100.,'recovery':90.}[t['policy']]
            rows.append(exp.compact(r))
        table,seeds,paired,individual=exp.report_tables(rows)
        self.assertEqual((len(table),len(seeds),len(paired),len(individual)),(9,270,90,5940))
        p=next(p for p in paired if p['cohort_users']==16 and p['comparison']=='recovery-minus-full' and p['metric']=='transfer_mb')
        self.assertEqual((p['mean_difference'],p['ci95_low'],p['ci95_high']),(-10.,-10.,-10.))
        self.assertFalse(any('p99' in k for r in table for k in r))
        bad=next(r for r in rows if r['task']['cohort']==16 and r['task']['policy']=='recovery')
        bad['groups']['all']['pending']=1
        _,_,pairs,individual=exp.report_tables(rows)
        p=next(p for p in pairs if p['cohort_users']==16 and p['comparison']=='recovery-minus-full')
        self.assertFalse(p['completion_gate_passed']);self.assertIsNone(p['ci95_low'])
        self.assertFalse(any(r['cohort_users']==16 and r['seed']==9801 and r['comparison']=='recovery-minus-full' for r in individual))

    def test_resume_checksum_and_pairing(self):
        tasks=exp.tasks()[:3];m=dict(sources={});identity='unit'
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            root=Path(tmp)
            with patch.object(exp,'run_task',side_effect=fake_record) as run:
                exp.execute(root,tasks,tasks,m,identity);self.assertEqual(run.call_count,3)
            with patch.object(exp,'run_task',side_effect=AssertionError('must resume')):
                exp.execute(root,tasks,tasks,m,identity)
            path=root/'runs'/(exp.pilot.base.name(tasks[0])+'.json')
            r=exp.load_record(path,tasks[0],identity)
            exp.pilot.base.publish_if_identical(root/'bad.json',dict(r,record_sha256='bad'))
            with self.assertRaises(ValueError):exp.load_record(root/'bad.json',tasks[0],identity)
            paired={};exp.accept_pair(r,paired)
            with self.assertRaises(ValueError):exp.accept_pair(dict(r,trace_sha256='other'),paired)

    def test_guard_and_control_contamination(self):
        t=next(t for t in exp.tasks() if t['policy']=='full');r=fake_record(t)
        r['split_forecasts']=1
        with self.assertRaises(ValueError):exp.validate_record(exp.pilot.seal(r,'unit'),t,'unit')
        t=next(t for t in exp.tasks() if t['policy']=='recovery');r=fake_record(t)
        e=dict(event='recovery-split',key=['move',1,0,1],fraction=.25,replaced_mb=25.,
            before_gpu_tokens=400.,before_transfer_mb=100.,after_gpu_tokens=500.,after_transfer_mb=75.,
            memory_required_mb=200.,reference_mb=200.,chosen_mb=175.,
            reference_finished={'1':2.},chosen_finished={'1':2.})
        r.update(external_events=[e],split_choices=1,split_forecasts=4)
        exp.validate_record(exp.pilot.seal(r,'unit'),t,'unit')
        for key,value in (('chosen_finished',{'1':3.}),('after_gpu_tokens',600.),('fraction',.3)):
            bad=copy.deepcopy(r);bad['external_events'][0][key]=value
            with self.assertRaises((ValueError,AssertionError)):exp.validate_record(exp.pilot.seal(bad,'unit'),t,'unit')

    def test_real_csv_and_complete_cohort_only(self):
        planned=exp.tasks();rows=[exp.compact(fake_record(t)) for t in planned if t['cohort']==8]
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            root=Path(tmp);exp.publish_reports(root,rows[:-1],planned,'unit')
            self.assertFalse((root/'reports').exists())
            exp.publish_reports(root,rows,planned,'unit')
            self.assertTrue((root/'reports/users_8.csv').read_text().startswith('cohort_users,'))
            self.assertFalse((root/'reports/users_all.csv').exists())
            rows=[exp.compact(fake_record(t)) for t in planned]
            exp.publish_reports(root,rows,planned,'unit');exp.publish_reports(root,rows,planned,'unit')
            self.assertTrue((root/'reports/users_all_individual_paired.csv').exists())


if __name__=='__main__':unittest.main()
