"""Preparation tests only: performance simulation calls are mocked."""
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import external_policy_pilot as exp


def fake_record(task):
    events = []
    for uid in range(task['cohort']+2):
        events += [dict(event='submit',uid=uid,kind='recovery',t=20.),
                   dict(event='complete',uid=uid,kind='recovery',t=100.,wait_s=80.)]
    summary = {k:0 for k in ('memory_violations','memory_after_cleanup_reserved_mb',
        'observed_wait_s','completed_wait_s','censored_wait_s','transfer_mb',
        'memory_defer_attempts','memory_peak_reserved_target_mb','memory_peak_actual_target_mb',
        'unified_censored_move_age_s','unified_cancelled_moves','unified_pending_moves')}
    summary['unified_completed_moves'] = task['cohort']+2
    return dict(task=task,config=vars(exp.config(task)),
        cost_contract=exp.validate_main_config(exp.config(task)),
        trace_sha256=str((task['cohort'],task['seed'])), events=events,
        groups=exp.groups(events,task['cohort']),summary=summary,ledger=[],memory_events=[],
        diagnostics={k:0 for k in ('max_gpu_excess','max_link_excess','traffic_error','wait_error')})


class PreparationTests(unittest.TestCase):
    def test_matrix_has_exactly_30_distinct_runs_and_new_seeds(self):
        tasks = exp.tasks()
        self.assertEqual(len(tasks),30)
        self.assertEqual(len({exp.base.name(t) for t in tasks}),30)
        self.assertEqual({t['seed'] for t in tasks},{8201,8202,8203})
        self.assertEqual({t['policy'] for t in tasks},set(exp.POLICIES))
        self.assertEqual({t['cohort'] for t in tasks},{8,16})

    def test_frozen_costs_absolute_budget_and_one_episode(self):
        for task in exp.tasks():
            cfg = exp.config(task)
            self.assertEqual(cfg.vram_mb,8192)
            self.assertEqual(cfg.users,task['cohort']+2)
            self.assertEqual(cfg.steps*cfg.dt,900)
            self.assertEqual(task['episodes'],1)
            self.assertEqual(exp.validate_main_config(cfg)['activation_to_kv'],2.5)
        cfg = exp.config(exp.tasks()[0])
        edge = exp.make_policy('edgeflow-approx',cfg)
        sym = exp.make_policy('symphony-inspired',cfg)
        full = exp.make_policy('full',cfg)
        self.assertEqual(edge.profile.layers,64)
        self.assertIsNone(edge.profile.projection_work_ratio)
        self.assertEqual(sym.layers,64)
        self.assertEqual(full.name,'queue-memory-v1')
        self.assertEqual(full.level,'memory')

    def test_invalid_horizon_grid_rejected(self):
        for kwargs in ({'seconds':0},{'seconds':29},{'seconds':4000},{'seconds':float('nan')},{'dt':.1}):
            with self.assertRaises(ValueError): exp.tasks(**kwargs)

    def test_completion_after_60_seconds_is_not_dropped(self):
        row = fake_record(exp.tasks()[0])
        self.assertEqual(row['groups']['cohort']['max_s'],80)
        self.assertNotIn('episode_max_mean_s',row['groups']['cohort'])
        self.assertNotIn('p99_s',row['groups']['cohort'])

    def test_no_completion_is_null_and_gate_false(self):
        row = fake_record(exp.tasks()[0])
        row['events'] = [e for e in row['events'] if e['event']=='submit']
        row['groups'] = exp.groups(row['events'],8)
        self.assertIsNone(row['groups']['cohort']['mean_s'])
        self.assertIsNone(row['groups']['cohort']['max_s'])
        self.assertFalse(exp.gate(row))

    def test_validation_detects_pairing_config_and_group_tampering(self):
        tasks = exp.tasks()[:5]
        good = [exp.seal(fake_record(t),'test') for t in tasks]
        exp.validate(good,tasks,'test')
        for field in ('trace','cost','metric','config'):
            rows = copy.deepcopy(good)
            if field=='trace': rows[-1]['trace_sha256']='bad'
            if field=='cost': rows[-1]['cost_contract']['activation_to_kv']=.5
            if field=='metric': rows[-1]['groups']['all']['mean_s']=1
            if field=='config': rows[-1]['config']['vram_mb']=4096
            with self.assertRaises(ValueError,msg=field): exp.validate(rows,tasks,'test')

    def test_record_checksum_prevents_silent_resume_corruption(self):
        task = exp.tasks()[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'row.json'
            row = exp.seal(fake_record(task),'test')
            exp.base.publish_if_identical(path,row)
            self.assertEqual(exp.load_record(path,task,'test'),row)
            wrong = dict(row,trace_sha256='changed')
            bad = Path(tmp)/'bad.json'; exp.base.publish_if_identical(bad,wrong)
            with self.assertRaises(ValueError): exp.load_record(bad,task,'test')

    def test_summary_separates_cohort_prior_and_all_with_worst_max(self):
        table = exp.summary_table([fake_record(t) for t in exp.tasks()])
        self.assertEqual(len(table),10)
        row = next(r for r in table if r['cohort_users']==16)
        self.assertEqual(row['cohort_arrivals_total'],48)
        self.assertEqual(row['background_arrivals_total'],6)
        self.assertEqual(row['all_arrivals_total'],54)
        self.assertEqual(row['cohort_max_observed_s'],80)
        self.assertFalse(any('p99' in k for k in row))

    def test_real_manifest_snapshots_model_contract_and_driver(self):
        manifest = exp.make_manifest(exp.tasks())
        exp.source_check(manifest)
        self.assertIn('scripts/external_policy_pilot.py',manifest['sources'])
        self.assertIn('sim/external_model_profiles.py',manifest['sources'])
        self.assertEqual(manifest['cost_contract']['edgeflow_selected_partition'],0)

    def test_run_adapter_uses_model_factory_without_executing_simulator(self):
        for task in exp.tasks()[:5]:
            record = fake_record(task)
            def stub(policy,cfg,servers,trace,audit):
                if task['policy']=='edgeflow-approx':
                    self.assertEqual(policy.profile.layers,64)
                    self.assertEqual(list(policy.profile.partitions()),[0])
                if task['policy']=='symphony-inspired': self.assertEqual(policy.layers,64)
                audit.update(events=record['events'],ledger=[],memory=SimpleNamespace(events=[]))
                return dict(record['summary'],symphony_fetched_mb=0.,unified_sent_mb=0.)
            with patch.object(exp.base,'scenario',return_value=([],[([], {})],[])), \
                 patch.object(exp,'run_unified_policy',side_effect=stub), \
                 patch.object(exp.base,'diagnostics',return_value=record['diagnostics']):
                row = exp.seal(exp.run_task(task),'test')
                exp.validate([row],[task],'test')
                self.assertEqual(row['cost_contract']['activation_to_kv'],2.5)

    def test_dry_run_never_generates_trace_simulation_or_result_files(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp,'ROOT',Path(tmp)), \
             patch.object(exp,'make_manifest',side_effect=lambda ts:dict(tasks=ts,sources={})), \
             patch.object(exp,'run_task',side_effect=AssertionError('simulation forbidden')), \
             patch.object(exp.base,'scenario',side_effect=AssertionError('trace forbidden')):
            with redirect_stdout(io.StringIO()) as out: exp.main([])
            self.assertIn('30/30 runs',out.getvalue())
            self.assertIn('DRY RUN',out.getvalue())
            self.assertEqual(list(Path(tmp).iterdir()),[])

    def test_split_resume_preserves_files_and_joins_reports(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp,'ROOT',Path(tmp)), \
             patch.object(exp,'make_manifest',side_effect=lambda ts:dict(tasks=ts,sources={})), \
             patch.object(exp,'run_task',side_effect=fake_record) as fake:
            with redirect_stdout(io.StringIO()):
                exp.main(['--users','8','--execute'])
                self.assertEqual(fake.call_count,15)
                self.assertFalse(list(Path(tmp).rglob('users_all.csv')))
                preserved = {p:p.read_bytes() for p in Path(tmp).rglob('*') if p.is_file()}
                exp.main(['--users','8','--execute','--resume'])
                self.assertEqual(fake.call_count,15)
                exp.main(['--users','16','--execute'])
                self.assertEqual(fake.call_count,30)
                exp.main(['--execute'])
                self.assertEqual(fake.call_count,30)
            for path,original in preserved.items(): self.assertEqual(path.read_bytes(),original)
            report = json.loads(next(Path(tmp).rglob('users_all.json')).read_text())
            self.assertTrue(report['completion_gate_passed'])
            self.assertEqual(report['runs'],30)

    def test_interruption_resumes_only_unfinished_run(self):
        tasks = exp.tasks()
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp,'ROOT',Path(tmp)), \
             patch.object(exp,'make_manifest',side_effect=lambda ts:dict(tasks=ts,sources={})), \
             redirect_stdout(io.StringIO()):
            with patch.object(exp,'run_task',side_effect=[fake_record(tasks[0]),KeyboardInterrupt()]):
                with self.assertRaises(KeyboardInterrupt): exp.main(['--execute'])
            self.assertEqual(len(list(Path(tmp).glob('sim/results/*/*/runs/*.json'))),1)
            with patch.object(exp,'run_task',side_effect=fake_record) as fake:
                exp.main(['--execute'])
                self.assertEqual(fake.call_count,29)

    def test_pending_saved_as_review_not_false_success(self):
        def incomplete(task):
            row = fake_record(task)
            row['events'] = [e for e in row['events'] if e['event']=='submit']
            row['groups'] = exp.groups(row['events'],task['cohort'])
            row['summary']['unified_pending_moves'] = task['cohort']+2
            row['summary']['unified_completed_moves'] = 0
            return row
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp,'ROOT',Path(tmp)), \
             patch.object(exp,'make_manifest',side_effect=lambda ts:dict(tasks=ts,sources={})), \
             patch.object(exp,'run_task',side_effect=incomplete):
            with redirect_stdout(io.StringIO()) as out: exp.main(['--execute'])
            report = json.loads(next(Path(tmp).rglob('users_all.json')).read_text())
            self.assertTrue(report['execution_complete'])
            self.assertFalse(report['completion_gate_passed'])
            self.assertIn('REVIEW',out.getvalue())

    def test_source_changes_prevent_publication(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp,'ROOT',Path(tmp)), \
             patch.object(exp,'make_manifest',side_effect=lambda ts:dict(tasks=ts,sources={})), \
             patch.object(exp,'source_check',side_effect=[None,None,ValueError('changed')]), \
             patch.object(exp,'run_task',side_effect=fake_record), redirect_stdout(io.StringIO()):
            with self.assertRaises(ValueError): exp.main(['--execute'])
            self.assertFalse(list(Path(tmp).glob('sim/results/*/*/runs/*.json')))


if __name__=='__main__': unittest.main()
