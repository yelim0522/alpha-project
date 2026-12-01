"""Preparation tests only: actual simulator and trace generation are mocked."""
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import traffic_policy_validation as exp
from test_external_policy_pilot import fake_record as base_fake
from optimized_coordinated import OptimizedQueueCoordinated
from lean_full import TrafficFull
from queue_coordinated import QueueCoordinated


def fake_record(task):
    r=base_fake(task)
    r.update(elapsed_s=1.,policy_name='fixture',policy_label=exp.LABELS[task['policy']],
        implementation={'pallas':'PallasAligned','full':'OptimizedQueueCoordinated','traffic':'TrafficFull'}[task['policy']],
        timing=dict(cpu_s=.5,wall_s=1.),traffic_records=[],forecast_calls=0,snapshot_count=0)
    return r


class PreparationTests(unittest.TestCase):
    def test_matrix_pairing_order_and_factory(self):
        tasks=exp.tasks()
        self.assertEqual(len(tasks),270)
        self.assertEqual(len({exp.pilot.base.name(t) for t in tasks}),270)
        self.assertEqual({t['seed'] for t in tasks},set(range(9701,9731)))
        for n in exp.COHORTS:
            for s in exp.SEEDS:
                rs=[t for t in tasks if t['cohort']==n and t['seed']==s]
                self.assertEqual({t['policy'] for t in rs},set(exp.POLICIES))
                for t in rs:
                    cfg=exp.pilot.config(t)
                    self.assertEqual((cfg.users,cfg.vram_mb,cfg.dt,cfg.steps*cfg.dt),(n+2,8192,.0625,900))
            first=[next(t['policy'] for t in tasks if t['cohort']==n and t['seed']==s) for s in exp.SEEDS]
            self.assertEqual([first.count(p) for p in exp.POLICIES],[10,10,10])
        cfg=exp.pilot.config(tasks[0])
        self.assertIs(type(exp.make_policy('full',cfg)),OptimizedQueueCoordinated)
        self.assertIs(exp.make_policy('full',cfg)._plan_target.__func__,QueueCoordinated._plan_target)
        self.assertIs(type(exp.make_policy('traffic',cfg)),TrafficFull)
        self.assertEqual(type(exp.make_policy('pallas',cfg)).__name__,'PallasAligned')

    def test_dry_run_never_executes_or_creates_result_files(self):
        with patch.object(exp,'execute',side_effect=AssertionError('forbidden')), \
             patch.object(exp,'experiment_lock',side_effect=AssertionError('forbidden')), \
             patch.object(exp.pilot.base,'scenario',side_effect=AssertionError('forbidden')),redirect_stdout(io.StringIO()) as out:
            exp.main([])
        self.assertIn('270/270',out.getvalue());self.assertIn('DRY RUN',out.getvalue())

    def test_source_contract_includes_candidate_and_core(self):
        m=exp.make_manifest(exp.tasks());exp.pilot.source_check(m)
        for name in ('scripts/traffic_policy_validation.py','scripts/lean_full.py',
                     'sim/optimized_coordinated.py','sim/external_model_profiles.py'):
            self.assertIn(name,m['sources'])
        self.assertIn('NOT yet specified',m['adoption'])

    def test_adapter_without_simulation(self):
        for t in exp.tasks()[:3]:
            fake=fake_record(t)
            def stub(policy,cfg,servers,trace,audit):
                self.assertEqual(type(policy).__name__,fake['implementation'])
                audit.update(events=fake['events'],ledger=[],memory=SimpleNamespace(events=[]))
                if t['policy']=='traffic':
                    policy.traffic_records=[dict(changed=False,reference_finished={2:1.,10:2.})]
                return fake['summary']
            with patch.object(exp.pilot.base,'scenario',return_value=([],[([], {})],[])), \
                 patch.object(exp.pilot.base,'diagnostics',return_value=fake['diagnostics']), \
                 patch.object(exp.pilot,'run_unified_policy',side_effect=stub):
                row=exp.pilot.seal(exp.run_task(t),'unit')
            exp.validate_record(row,t,'unit')
            saved=json.loads(json.dumps(row,sort_keys=True))
            self.assertEqual(saved['record_sha256'],exp.pilot.base.digest({k:v for k,v in saved.items() if k!='record_sha256'}))

    def test_reports_are_paired_30_seeds_and_incomplete_blocks_claim(self):
        rows=[]
        for t in exp.tasks():
            r=fake_record(t)
            r['summary']['transfer_mb']={'pallas':120.,'full':100.,'traffic':96.}[t['policy']]
            rows.append(exp.compact(r))
        table,seeds,paired=exp.report_tables(rows)
        self.assertEqual((len(table),len(seeds),len(paired)),(9,270,72))
        x=next(x for x in paired if x['cohort_users']==16 and x['comparison']=='traffic-minus-full' and x['metric']=='transfer_mb')
        self.assertEqual((x['mean_difference'],x['ci95_low'],x['ci95_high']),(-4.,-4.,-4.))
        self.assertAlmostEqual(x['percent_change'],-4)
        self.assertFalse(any('p99' in k for r in table for k in r))
        r=next(r for r in rows if r['task']['cohort']==16 and r['task']['policy']=='traffic')
        r['groups']['all']['pending']=1
        _,_,paired=exp.report_tables(rows)
        x=next(x for x in paired if x['cohort_users']==16 and x['comparison']=='traffic-minus-full')
        self.assertFalse(x['completion_gate_passed']);self.assertIsNone(x['ci95_low'])

    def test_resume_and_corruption_and_pairing_guard(self):
        tasks=exp.tasks()[:3];m=dict(sources={});identity='unit'
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            directory=Path(tmp)
            with patch.object(exp,'run_task',side_effect=fake_record) as run,patch.object(exp,'publish_reports'):
                exp.execute(directory,tasks,tasks,m,identity);self.assertEqual(run.call_count,3)
            with patch.object(exp,'run_task',side_effect=AssertionError('must resume')),patch.object(exp,'publish_reports'):
                exp.execute(directory,tasks,tasks,m,identity)
            path=directory/'runs'/(exp.pilot.base.name(tasks[0])+'.json')
            r=exp.load_record(path,tasks[0],identity)
            wrong=dict(r,record_sha256='wrong')
            bad=directory/'bad.json';exp.pilot.base.publish_if_identical(bad,wrong)
            with self.assertRaises(ValueError):exp.load_record(bad,tasks[0],identity)
            paired={};exp.accept_pair(r,paired)
            with self.assertRaises(ValueError):exp.accept_pair(dict(r,trace_sha256='other'),paired)

    def test_traffic_guard_and_control_routing_fail_closed(self):
        t=next(t for t in exp.tasks() if t['policy']=='traffic')
        r=fake_record(t)
        r['traffic_records']=[dict(changed=True,reference_finished={'1':1.},chosen_finished={'1':2.},
            reference_pending=[],chosen_pending=[],reference_mb=10.,chosen_mb=9.,reference_cost=1.,chosen_cost=1.)]
        with self.assertRaises(ValueError):exp.validate_record(exp.pilot.seal(r,'unit'),t,'unit')
        t=next(t for t in exp.tasks() if t['policy']=='full');r=fake_record(t)
        r['traffic_records']=[dict(changed=False)]
        with self.assertRaises(ValueError):exp.validate_record(exp.pilot.seal(r,'unit'),t,'unit')

    def test_reports_wait_for_complete_cohort(self):
        planned=exp.tasks();rows=[exp.compact(fake_record(t)) for t in planned if t['cohort']==8]
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            root=Path(tmp)
            exp.publish_reports(root,rows[:-1],planned,'unit')
            self.assertFalse((root/'reports').exists())
            exp.publish_reports(root,rows,planned,'unit')
            self.assertTrue((root/'reports/users_8.csv').exists())
            self.assertFalse((root/'reports/users_all.csv').exists())
            rows=[exp.compact(fake_record(t)) for t in planned]
            exp.publish_reports(root,rows,planned,'unit')
            exp.publish_reports(root,rows,planned,'unit')  # identical report reuse
            self.assertTrue((root/'reports/users_all_paired.csv').exists())


if __name__=='__main__':unittest.main()
