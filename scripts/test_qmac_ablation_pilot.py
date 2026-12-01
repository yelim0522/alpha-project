"""Preparation/contract checks; no experiment matrix is executed.

Runner tests use synthetic records. Tiny fixed-work replay checks only validate
that the planning-memory toggle never changes the live resource engine.
"""
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import qmac_ablation_pilot as exp
from compact_forecast import SharedGrowthFull
from environment import CostParams
from fast_qmac import FastForecast, FastRecoveryFull
from test_compact_forecast import engine
from test_external_policy_pilot import fake_record as pilot_fake
from unified_resources import Job


def fake_record(task):
    row = pilot_fake(task)
    row['summary']['unified_gpu_tokens'] = 100.
    row.update(elapsed_s=1.,timing=dict(cpu_s=.5,wall_s=1.),
        implementation=exp.IMPLEMENTATIONS[task['policy']],policy_label=exp.LABELS[task['policy']],
        external_events=[],split_forecasts=0,split_choices=0,
        ablation_features=copy.deepcopy(exp.FEATURES[task['policy']]),
        planner_counters={key:0 for key in exp.COUNTERS})
    return row


class AblationPreparationTests(unittest.TestCase):
    def test_matrix_and_balanced_order(self):
        tasks = exp.tasks()
        self.assertEqual(len(tasks),75)
        self.assertEqual(len({exp.pilot.base.name(t) for t in tasks}),75)
        self.assertEqual({t['cohort'] for t in tasks},{4,8,12,16,24})
        self.assertEqual({t['seed'] for t in tasks},{10001,10002,10003})
        for position in range(5):
            order=[tasks[i+position]['policy'] for i in range(0,75,5)]
            self.assertEqual([order.count(p) for p in exp.POLICIES],[3]*5)

    def test_same_live_configuration_and_minimal_feature_toggles(self):
        for n in exp.COHORTS:
            configurations=[]
            for t in [t for t in exp.tasks() if t['cohort']==n and t['seed']==10001]:
                cfg=exp.pilot.config(t)
                configurations.append(vars(cfg))
                self.assertEqual((cfg.users,cfg.vram_mb,cfg.dt,cfg.steps*cfg.dt),
                                 (n+2,8192,.0625,900))
                self.assertEqual((cfg.memory_mode,cfg.unified_gpu_order,cfg.unified_recovery_priority),
                                 ('migration-reserved','fcfs',False))
                policy=exp.make_policy(t['policy'],cfg)
                self.assertEqual(type(policy).__name__,exp.IMPLEMENTATIONS[t['policy']])
                if t['policy']=='full':
                    self.assertIs(type(policy),FastRecoveryFull)
                    self.assertEqual(policy.fractions,(.1,.25,.5))
                elif t['policy'].startswith('queue-'):
                    self.assertIs(type(policy),exp.TimingAblation)
                    self.assertIs(type(policy)._plan_target,FastRecoveryFull._plan_target)
                    self.assertEqual(policy.level,exp.FEATURES[t['policy']]['forecast'])
                elif t['policy']=='early':
                    self.assertEqual(policy.early_seconds,1.)
            self.assertTrue(all(c==configurations[0] for c in configurations))

    def test_disabled_split_does_not_touch_live_work(self):
        e=engine(300)
        e.add(Job(('move',0),0,0,1,'recovery',0,0,800,50,memory_required_mb=250))
        before=copy.deepcopy(e.jobs)
        for level in ('work','memory'):
            p=exp.TimingAblation(level=level)
            p.reset()
            p.bind_execution(e,SimpleNamespace(dt=.0625),CostParams())
            p.prepare_resources(0)
            self.assertEqual(e.jobs,before)
            self.assertEqual((p.split_forecasts,p.split_records),(0,[]))

    def test_memory_hidden_only_from_private_forecast(self):
        e=engine(300)
        for uid in range(2):
            e.add(Job(('move',uid),uid,0,1,'recovery',0,0,800,50,memory_required_mb=250))
        before=copy.deepcopy((e.jobs,e.memory.entries))
        args=(e,[],0.,.0625,CostParams(kv_mb_per_token=.25,decode_rate=0),2000)
        work=FastForecast(*args,level='work',share_growth=True)
        memory=FastForecast(*args,level='memory',share_growth=True)
        self.assertIsNone(work.engine.memory)
        self.assertIsNotNone(memory.engine.memory)
        self.assertEqual(set(work.engine.jobs),set(e.jobs))
        self.assertGreater(memory.run([],horizon=4)['finished'][1],
                           work.run([],horizon=4)['finished'][1])
        self.assertEqual(before,(e.jobs,e.memory.entries))
        self.assertIsNotNone(e.memory)

    def test_optimized_planner_matches_reference_for_both_levels(self):
        e=engine(300)
        e.add(Job(('move',0),0,0,1,'recovery',0,0,800,50,memory_required_mb=250))
        u=SimpleNamespace(id=10,session=0,epoch=0,tokens=600.,prep=None)
        pred=SimpleNamespace(target=1,t_ho=1.)
        params=CostParams(kv_mb_per_token=.25,decode_rate=0)
        for level in ('work','memory'):
            results=[]
            for cls in (SharedGrowthFull,exp.TimingAblation):
                p=cls(level=level)
                p.reset()
                # Explicitly create the same pre-control private snapshot.
                from optimized_coordinated import LeanFull
                LeanFull.observe_execution(p,e,[u],0.,.0625,params,2000)
                results.append(p._plan_target(e.servers[1],[(u,pred)],[],[],0.,.0625,params))
            self.assertEqual(results[0],results[1],level)

    def test_manifest_and_source_checks(self):
        m=exp.make_manifest(exp.tasks())
        exp.pilot.source_check(m)
        self.assertEqual(m['ablation_features'],exp.FEATURES)
        self.assertEqual(m['labels'],exp.LABELS)
        for path in ('scripts/qmac_ablation_pilot.py','scripts/final_policy_experiment.py',
                     'sim/fast_qmac.py','sim/migration_memory.py'):
            self.assertIn(path,m['sources'])

    def test_adapter_without_performance_simulation(self):
        for t in exp.tasks()[:5]:
            fake=fake_record(t)
            def stub(policy,cfg,servers,trace,audit):
                self.assertEqual(type(policy).__name__,exp.IMPLEMENTATIONS[t['policy']])
                audit.update(events=fake['events'],ledger=[],memory=SimpleNamespace(events=[]))
                return fake['summary']
            with patch.object(exp.pilot.base,'scenario',return_value=({},[],{})), \
                 patch.object(exp.pilot,'run_unified_policy',side_effect=stub), \
                 patch.object(exp.pilot.base,'diagnostics',return_value=fake['diagnostics']):
                record=exp.run_task(t)
            exp.validate_extra(record)
            exp.pilot.validate([exp.pilot.seal(record,'unit')],[t],'unit')

    def test_guard_rejects_feature_or_split_leakage(self):
        for t in exp.tasks()[:5]:
            r=fake_record(t)
            exp.validate_extra(r)
            bad=copy.deepcopy(r)
            bad['ablation_features']['forecast']='invalid'
            with self.assertRaises(ValueError): exp.validate_extra(bad)
            if t['policy']!='full':
                with self.assertRaises(ValueError):
                    exp.validate_extra(dict(r,split_forecasts=1))

    def test_dry_run_never_creates_trace_or_results(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp,'ROOT',Path(tmp)), \
             patch.object(exp,'make_manifest',side_effect=lambda ts:dict(tasks=ts,sources={})), \
             patch.object(exp,'run_task',side_effect=AssertionError('no simulation')), \
             patch.object(exp.pilot.base,'scenario',side_effect=AssertionError('no trace')):
            with redirect_stdout(io.StringIO()) as output: exp.main([])
            self.assertIn('75/75 runs',output.getvalue())
            self.assertIn('DRY RUN',output.getvalue())
            self.assertEqual(list(Path(tmp).iterdir()),[])

    def test_paired_descriptive_reports_and_incomplete_gate(self):
        rows=[fake_record(t) for t in exp.tasks() if t['cohort']==8]
        for r in rows:
            for g in r['groups'].values():
                g.update(mean_s=10.-exp.POLICIES.index(r['task']['policy']),max_s=20.)
        summary,seeds,paired=exp.report_tables(rows)
        self.assertEqual((len(summary),len(seeds)),(5,15))
        pair=next(p for p in paired if p['comparison']=='full-minus-pallas' and p['metric']=='cohort_mean_s')
        self.assertEqual((pair['mean'],pair['sample_sd'],pair['candidate_lower_seeds']),(-4.,0.,3))
        self.assertFalse(any('p99' in key or 'ci95' in key for r in summary+seeds+paired for key in r))
        full=next(r for r in rows if r['task']['policy']=='full')
        full['groups']['all']['pending']=1
        _,_,paired=exp.report_tables(rows)
        self.assertTrue(all(p['mean'] is None for p in paired if p['comparison'].startswith('full-minus-')))

    def test_resume_and_reports_using_fake_runs_only(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp,'ROOT',Path(tmp)), \
             patch.object(exp,'make_manifest',side_effect=lambda ts:dict(tasks=ts,sources={})), \
             patch.object(exp,'run_task',side_effect=fake_record) as run, \
             redirect_stdout(io.StringIO()):
            exp.main(['--users','4','--execute'])
            self.assertEqual(run.call_count,15)
            old={p:p.read_bytes() for p in Path(tmp).rglob('*.json')}
            exp.main(['--users','4','--execute','--resume'])
            self.assertEqual(run.call_count,15)
            exp.main(['--execute'])
            self.assertEqual(run.call_count,75)
            for path,content in old.items():self.assertEqual(path.read_bytes(),content)
            report=json.loads(next(Path(tmp).rglob('users_all.json')).read_text())
            self.assertEqual(report['runs'],75)
            self.assertTrue(report['completion_gate_passed'])
            self.assertFalse(report['performance_claim_validated'])
            self.assertTrue(list(Path(tmp).rglob('users_all_seeds.csv')))
            self.assertTrue(list(Path(tmp).rglob('users_all_paired.csv')))

    def test_interruption_repeats_only_unfinished_run(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp,'ROOT',Path(tmp)), \
             patch.object(exp,'make_manifest',side_effect=lambda ts:dict(tasks=ts,sources={})), \
             redirect_stdout(io.StringIO()):
            with patch.object(exp,'run_task',side_effect=[fake_record(exp.tasks()[0]),KeyboardInterrupt()]):
                with self.assertRaises(KeyboardInterrupt):exp.main(['--execute'])
            with patch.object(exp,'run_task',side_effect=fake_record) as run:
                exp.main(['--execute'])
                self.assertEqual(run.call_count,74)


if __name__=='__main__':
    unittest.main()
