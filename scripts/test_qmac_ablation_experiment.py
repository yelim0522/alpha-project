"""50-seed preparation checks using synthetic records, not performance runs."""
from contextlib import redirect_stdout
import copy
import io
import json
import math
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import patch

import qmac_ablation_experiment as exp
from test_qmac_ablation_pilot import fake_record


class AblationEvaluationPreparationTests(unittest.TestCase):
    def test_frozen_matrix_and_balanced_execution_order(self):
        ts=exp.tasks()
        self.assertEqual(len(ts),1250)
        self.assertEqual(len({exp.pilot.base.name(t) for t in ts}),1250)
        self.assertEqual({t['cohort'] for t in ts},{4,8,12,16,24})
        self.assertEqual({t['seed'] for t in ts},set(range(10001,10051)))
        for n in exp.COHORTS:
            group=[t for t in ts if t['cohort']==n]
            for position in range(5):
                order=[group[i+position]['policy'] for i in range(0,250,5)]
                self.assertEqual([order.count(p) for p in exp.POLICIES],[10]*5)
        self.assertTrue(all(t['episodes']==1 and t['seconds']==900 and t['dt']==.0625 for t in ts))

    def test_identical_pilot_policies_costs_and_source_contract(self):
        self.assertIs(exp.run_task,exp.ablation.run_task)
        self.assertEqual(exp.POLICIES,exp.ablation.POLICIES)
        manifest=exp.make_manifest(exp.tasks())
        exp.pilot.source_check(manifest)
        self.assertEqual(manifest['schema'],'qmac-ablation-evaluation-v1')
        self.assertEqual(manifest['ablation_features'],exp.ablation.FEATURES)
        self.assertEqual(manifest['implementations'],exp.ablation.IMPLEMENTATIONS)
        for path in ('scripts/qmac_ablation_experiment.py','scripts/qmac_ablation_pilot.py',
                     'scripts/final_policy_experiment.py','sim/fast_qmac.py'):
            self.assertIn(path,manifest['sources'])
        for t in exp.tasks()[:5]:
            old=dict(t,stage='qmac-ablation-pilot')
            self.assertEqual(vars(exp.pilot.config(t)),vars(exp.pilot.config(old)))
            self.assertEqual(exp.pilot.config(t).vram_mb,8192)

    def test_dry_run_has_no_simulation_trace_or_result_files(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp,'ROOT',Path(tmp)), \
             patch.object(exp,'make_manifest',side_effect=lambda ts:dict(tasks=ts,sources={})), \
             patch.object(exp,'run_task',side_effect=AssertionError('no simulation')), \
             patch.object(exp.pilot.base,'scenario',side_effect=AssertionError('no trace')):
            with redirect_stdout(io.StringIO()) as out:exp.main([])
            self.assertIn('1250/1250 runs',out.getvalue())
            self.assertIn('DRY RUN',out.getvalue())
            self.assertEqual(list(Path(tmp).iterdir()),[])
            with redirect_stdout(io.StringIO()) as out:exp.main(['--users','24'])
            self.assertIn('250/1250 runs',out.getvalue())

    def test_50_seed_paired_intervals_and_all_metrics(self):
        rows=[]
        for t in [t for t in exp.tasks() if t['cohort']==8]:
            r=fake_record(t)
            value=(t['seed']-10000)/10+5-exp.POLICIES.index(t['policy'])
            for group in r['groups'].values():group.update(mean_s=value,max_s=value+1)
            rows.append(exp.ablation.compact(r))
        before=exp.ablation.SEEDS
        summary,seeds,paired=exp.report_tables(rows)
        self.assertEqual(exp.ablation.SEEDS,before)
        self.assertEqual((len(summary),len(seeds)),(5,250))
        full=next(r for r in summary if r['policy']=='full')
        self.assertAlmostEqual(full['cohort_mean_s_seed_mean'],3.55)
        half=exp.final.T95_DF49*statistics.stdev([s/10+1 for s in range(1,51)])/math.sqrt(50)
        self.assertAlmostEqual(full['cohort_mean_s_ci95_low'],3.55-half)
        p=next(r for r in paired if r['comparison']=='full-minus-pallas' and r['metric']=='cohort_mean_s')
        self.assertEqual((p['mean'],p['candidate_lower_seeds']),(-4.,50))
        self.assertAlmostEqual(p['ci95_low'],-4.)
        self.assertAlmostEqual(p['ci95_high'],-4.)
        for k in ('simulator_cpu_s_ci95_low','unified_gpu_tokens_seed_mean',
                  'memory_defer_attempts_seed_mean','background_mean_s_ci95_high'):
            self.assertIn(k,full)
        self.assertFalse(any('p99' in k for r in summary+seeds+paired for k in r))
        self.assertEqual(len(exp.individual_pairs(rows)),50*10*6)

    def test_missing_duplicate_or_unpaired_rows_rejected(self):
        rows=[exp.ablation.compact(fake_record(t)) for t in exp.tasks() if t['cohort']==4]
        for bad in (rows[:-1],rows+[rows[0]]):
            with self.assertRaises(ValueError):exp.report_tables(bad)
        changed=copy.deepcopy(rows)
        changed[0]['trace_sha256']='wrong'
        with self.assertRaises(ValueError):exp.report_tables(changed)

    def test_incomplete_observations_suppress_intervals_and_pairs(self):
        rows=[exp.ablation.compact(fake_record(t)) for t in exp.tasks() if t['cohort']==4]
        row=next(r for r in rows if r['task']['policy']=='full')
        row['groups']['all']['pending']=1
        summary,_,paired=exp.report_tables(rows)
        full=next(r for r in summary if r['policy']=='full')
        self.assertIsNone(full['cohort_mean_s_ci95_low'])
        for p in paired:
            if p['comparison'].startswith('full-minus-'):
                self.assertFalse(p['completion_gate_passed'])
                self.assertIsNone(p['mean'])
                self.assertIsNone(p['ci95_low'])
        self.assertEqual(len(exp.individual_pairs(rows)),50*6*6-3*6)

    def test_split_resume_joins_reports_without_overwriting_records(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp,'ROOT',Path(tmp)), \
             patch.object(exp,'COHORTS',(4,8)),patch.object(exp,'SEEDS',(10001,10002)), \
             patch.object(exp,'make_manifest',side_effect=lambda ts:dict(tasks=ts,sources={})), \
             patch.object(exp,'run_task',side_effect=fake_record) as run, \
             redirect_stdout(io.StringIO()):
            exp.main(['--users','4','--execute'])
            self.assertEqual(run.call_count,10)
            self.assertFalse(list(Path(tmp).rglob('users_all.csv')))
            old={p:p.read_bytes() for p in Path(tmp).rglob('*') if p.is_file()}
            exp.main(['--users','4','--execute','--resume'])
            self.assertEqual(run.call_count,10)
            exp.main(['--execute'])
            self.assertEqual(run.call_count,20)
            for p,content in old.items():self.assertEqual(p.read_bytes(),content)
            report=json.loads(next(Path(tmp).rglob('users_all.json')).read_text())
            self.assertEqual(report['runs'],20)
            self.assertTrue(report['completion_gate_passed'])
            self.assertFalse(report['performance_claim_validated'])
            for suffix in ('_seeds','_paired','_individual_paired'):
                self.assertTrue(list(Path(tmp).rglob('users_all'+suffix+'.csv')))

    def test_interruption_resumes_only_unfinished_task(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(exp,'ROOT',Path(tmp)), \
             patch.object(exp,'COHORTS',(4,)),patch.object(exp,'SEEDS',(10001,10002)), \
             patch.object(exp,'make_manifest',side_effect=lambda ts:dict(tasks=ts,sources={})), \
             redirect_stdout(io.StringIO()):
            with patch.object(exp,'run_task',side_effect=[fake_record(exp.tasks()[0]),KeyboardInterrupt()]):
                with self.assertRaises(KeyboardInterrupt):exp.main(['--execute'])
            with patch.object(exp,'run_task',side_effect=fake_record) as run:
                exp.main(['--execute'])
                self.assertEqual(run.call_count,9)

    def test_source_change_stops_before_saving_record(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(exp,'ROOT',Path(tmp)), \
             patch.object(exp,'make_manifest',side_effect=lambda ts:dict(tasks=ts,sources={})), \
             patch.object(exp,'run_task',side_effect=fake_record), \
             patch.object(exp.pilot,'source_check',side_effect=[None,None,ValueError('source changed')]), \
             redirect_stdout(io.StringIO()):
            with self.assertRaises(ValueError):exp.main(['--execute'])
            self.assertFalse(list(Path(tmp).rglob('runs/*.json')))


if __name__=='__main__':
    unittest.main()
