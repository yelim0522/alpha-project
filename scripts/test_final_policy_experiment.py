"""Preparation-only tests: no trace generation or performance simulation."""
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

import final_policy_experiment as exp
from test_external_policy_pilot import fake_record as pilot_fake


def fake_record(task):
    r = dict(pilot_fake(task), elapsed_s=1., timing=dict(cpu_s=.5,wall_s=1.),
        implementation=exp.IMPLEMENTATIONS[task['policy']],policy_label=exp.LABELS[task['policy']],
        external_events=[],split_forecasts=0,split_choices=0)
    r['summary']['unified_gpu_tokens']=100.
    return r


class FinalPreparationTests(unittest.TestCase):
    def test_reactive_baseline_enabled_without_claiming_joint_ctho(self):
        self.assertFalse(exp.EVALUATION_HOLD)
        self.assertIn('Reactive-hybrid', exp.LABELS['reactive'])
        self.assertIn('NOT joint ctHO', exp.LABELS['reactive'])
        self.assertIn('NOT original ctHO', exp.make_manifest(exp.tasks())['baseline_contract'])

    def test_hold_when_enabled_prevents_any_simulation_or_files(self):
        with patch.object(exp, 'EVALUATION_HOLD', True), \
             patch.object(exp, 'make_manifest', side_effect=AssertionError('must stop before manifest')), \
             patch.object(exp, 'execute', side_effect=AssertionError('execution forbidden')):
            with self.assertRaises(SystemExit) as error:
                exp.main(['--execute'])
            self.assertEqual(error.exception.code, 2)

    def test_matrix_frozen_900_unique_tasks(self):
        ts = exp.tasks()
        self.assertEqual(len(ts), 900)
        self.assertEqual(len({exp.pilot.base.name(t) for t in ts}), 900)
        self.assertEqual({t['seed'] for t in ts}, set(range(10001, 10051)))
        self.assertEqual({t['cohort'] for t in ts}, {4,8,12,16,24,36})
        self.assertEqual({t['policy'] for t in ts}, {'reactive','pallas','full'})
        self.assertTrue(all(t['episodes'] == 1 and t['seconds'] == 900 for t in ts))

    def test_config_and_factory_preserve_current_policies(self):
        for n in exp.COHORTS:
            for t in [t for t in exp.tasks() if t['cohort'] == n and t['seed'] == 10001]:
                cfg = exp.pilot.config(t)
                self.assertEqual((cfg.users, cfg.vram_mb, cfg.dt), (n+2, 8192, .0625))
                p = exp.pilot.make_policy(t['policy'], cfg)
                if t['policy'] == 'full':
                    self.assertEqual((p.name, p.level), ('queue-memory-v1','memory'))
                    self.assertEqual(type(p).__name__,'FastRecoveryFull')
                    self.assertEqual(p.formal_name,'Q-MAC')
                    self.assertEqual(p.fractions,(.1,.25,.5))
                if t['policy'] == 'reactive': self.assertEqual(p.name, 'ctho-approx')

    def test_manifest_freezes_driver_and_adapter(self):
        m = exp.make_manifest(exp.tasks())
        exp.pilot.source_check(m)
        self.assertEqual(m['schema'], 'final-policy-evaluation-v2')
        for name in ('final_policy_experiment.py','external_policy_pilot.py'):
            self.assertIn('scripts/'+name, m['sources'])
        self.assertEqual(set(m['labels']), set(exp.POLICIES))
        self.assertIn('sim/recovery_coordinated.py',m['sources'])
        self.assertIn('Pure timing',m['contribution_scope'])
        for n in exp.COHORTS:
            first=[next(t['policy'] for t in exp.tasks() if t['cohort']==n and t['seed']==s)
                   for s in exp.SEEDS]
            self.assertEqual([first.count(p) for p in exp.POLICIES],[17,17,16])

    def test_adapter_collects_cpu_and_frozen_implementation_without_simulation(self):
        for t in exp.tasks()[:3]:
            fake=fake_record(t)
            def stub(policy,cfg,servers,trace,audit):
                self.assertEqual(type(policy).__name__,exp.IMPLEMENTATIONS[t['policy']])
                audit.update(events=fake['events'],ledger=[],memory=type('Memory',(),{'events':[]})())
                return fake['summary']
            with patch.object(exp.pilot.base,'scenario',return_value=({},[],{})), \
                 patch.object(exp.pilot,'run_unified_policy',side_effect=stub), \
                 patch.object(exp.pilot.base,'diagnostics',return_value=fake['diagnostics']):
                r=exp.run_task(t)
            exp.validate_extra(r)
            self.assertGreaterEqual(r['timing']['cpu_s'],0)

    def test_extra_validation_rejects_wrong_policy_or_baseline_split(self):
        t=exp.tasks()[0];r=fake_record(t)
        exp.validate_extra(r)
        for changes in (dict(implementation='Wrong'),dict(policy_label='wrong'),
                        dict(split_forecasts=1),dict(timing=dict(cpu_s=float('nan'),wall_s=1.))):
            with self.assertRaises(ValueError):exp.validate_extra(dict(r,**changes))

    def test_dry_run_has_no_files_trace_or_simulation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp, 'ROOT', Path(tmp)), \
             patch.object(exp, 'make_manifest', side_effect=lambda ts:dict(tasks=ts,sources={})), \
             patch.object(exp, 'run_task', side_effect=AssertionError('simulation forbidden')), \
             patch.object(exp.pilot.base, 'scenario', side_effect=AssertionError('trace forbidden')):
            with redirect_stdout(io.StringIO()) as output: exp.main([])
            self.assertIn('900/900 runs', output.getvalue())
            self.assertIn('DRY RUN', output.getvalue())
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_seed_intervals_and_paired_differences(self):
        rows = []
        for t in [t for t in exp.tasks() if t['cohort'] == 8]:
            r = fake_record(t)
            value = (t['seed']-10000)/10 + {'reactive':2.,'pallas':1.,'full':0.}[t['policy']]
            for g in r['groups'].values(): g.update(mean_s=value, max_s=value+1)
            rows.append(exp.compact(r))
        table, seeds, pairs = exp.report_tables(rows)
        self.assertEqual((len(table),len(seeds),len(pairs)), (3,150,12))
        full = next(r for r in table if r['policy'] == 'full')
        self.assertAlmostEqual(full['cohort_mean_seed_mean_s'], 2.55)
        self.assertLess(full['cohort_mean_ci95_low_s'], 2.55)
        p = next(r for r in pairs if r['comparison'] == 'full-minus-pallas')
        self.assertAlmostEqual(p['mean_difference_s'], -1)
        self.assertAlmostEqual(p['ci95_low_s'], -1)
        self.assertEqual(p['full_lower_seeds'], 50)
        self.assertFalse(any('p99' in k for r in table+seeds for k in r))
        self.assertEqual(full['simulator_cpu_s_seed_mean'],.5)
        self.assertEqual(full['gpu_tokens_seed_mean'],100.)
        self.assertEqual(len(exp.individual_pairs(rows)),1000)
        xs = list(range(50))
        expected = statistics.mean(xs)-exp.T95_DF49*statistics.stdev(xs)/math.sqrt(50)
        self.assertAlmostEqual(exp.interval(xs)[0], expected)
        self.assertEqual(exp.interval(xs[:-1]), (None,None))

    def test_incomplete_runs_suppress_paired_claims(self):
        rows = [fake_record(t) for t in exp.tasks() if t['cohort'] == 8]
        full = next(r for r in rows if r['task']['policy'] == 'full')
        full['groups']['all']['pending'] = 1
        table, _, pairs = exp.report_tables(rows)
        self.assertIsNone(next(r for r in table if r['policy']=='full')['cohort_mean_ci95_low_s'])
        self.assertTrue(all(r['mean_difference_s'] is None for r in pairs))

    def test_pairing_rejects_different_trace(self):
        r = fake_record(exp.tasks()[0]); pairs = {}
        exp.accept_pair(r, pairs)
        changed = dict(r, trace_sha256='wrong')
        with self.assertRaises(ValueError): exp.accept_pair(changed, pairs)

    def test_compact_does_not_retain_large_audits(self):
        r = fake_record(exp.tasks()[0])
        small = exp.compact(r)
        self.assertNotIn('events', small)
        self.assertNotIn('ledger', small)
        self.assertNotIn('config', small)

    def test_split_resume_and_reports_preserve_records(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp, 'ROOT', Path(tmp)), \
             patch.object(exp, 'COHORTS', (8,16)), patch.object(exp, 'SEEDS', (10001,10002)), \
             patch.object(exp, 'make_manifest', side_effect=lambda ts:dict(tasks=ts,sources={})), \
             patch.object(exp, 'run_task', side_effect=fake_record) as run, \
             redirect_stdout(io.StringIO()):
            exp.main(['--users','8','--execute'])
            self.assertEqual(run.call_count, 6)
            self.assertFalse(list(Path(tmp).rglob('users_all.csv')))
            old = {p:p.read_bytes() for p in Path(tmp).rglob('*.json')}
            exp.main(['--users','8','--execute','--resume'])
            self.assertEqual(run.call_count, 6)
            exp.main(['--users','16','--execute'])
            self.assertEqual(run.call_count, 12)
            exp.main(['--execute'])
            self.assertEqual(run.call_count, 12)
            for path, content in old.items(): self.assertEqual(path.read_bytes(), content)
            report = json.loads(next(Path(tmp).rglob('users_all.json')).read_text())
            self.assertEqual(report['runs'], 12)
            self.assertTrue(report['completion_gate_passed'])
            self.assertFalse(report['performance_claim_validated'])
            self.assertTrue(list(Path(tmp).rglob('users_all_seeds.csv')))
            self.assertTrue(list(Path(tmp).rglob('users_all_paired.csv')))
            self.assertTrue(list(Path(tmp).rglob('users_all_individual_paired.csv')))

    def test_interruption_restarts_only_unfinished_task(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp, 'ROOT', Path(tmp)), \
             patch.object(exp, 'COHORTS', (8,16)), patch.object(exp, 'SEEDS', (10001,10002)), \
             patch.object(exp, 'make_manifest', side_effect=lambda ts:dict(tasks=ts,sources={})), \
             redirect_stdout(io.StringIO()):
            ts = exp.tasks()
            with patch.object(exp,'run_task',side_effect=[fake_record(ts[0]),KeyboardInterrupt()]):
                with self.assertRaises(KeyboardInterrupt): exp.main(['--execute'])
            with patch.object(exp,'run_task',side_effect=fake_record) as run:
                exp.main(['--execute'])
                self.assertEqual(run.call_count, 11)

    def test_changed_source_prevents_saving_run(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp,'ROOT',Path(tmp)), \
             patch.object(exp,'make_manifest',side_effect=lambda ts:dict(tasks=ts,sources={})), \
             patch.object(exp.pilot,'source_check',side_effect=[None,None,ValueError('changed')]), \
             patch.object(exp,'run_task',side_effect=fake_record), redirect_stdout(io.StringIO()):
            with self.assertRaises(ValueError): exp.main(['--execute'])
            self.assertFalse(list(Path(tmp).rglob('runs/*.json')))

    def test_concurrent_execution_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            with exp.experiment_lock(Path(tmp)):
                with self.assertRaises(RuntimeError):
                    with exp.experiment_lock(Path(tmp)): self.fail('lock bypassed')
            with exp.experiment_lock(Path(tmp)): pass


if __name__ == '__main__': unittest.main()
