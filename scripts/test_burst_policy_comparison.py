"""Preparation checks only: no trace generation or simulation is run."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import burst_policy_comparison as exp


def fake_record(t, identity='test'):
    events=[]
    for ep in range(t['episodes']):
        for uid in range(t['cohort']+2):
            start=60*ep+20
            events.extend([dict(event='submit',t=start,uid=uid,kind='recovery'),
                           dict(event='complete',t=start+1,uid=uid,kind='recovery',wait_s=1.)])
    return dict(task=t,config=vars(exp.config(t)),manifest_sha256=identity,
        trace_sha256=str((t['cohort'],t['seed'])),events=events,
        groups=exp.group_metrics(events,t['cohort'],t['episodes']),
        diagnostics={k:0 for k in ('max_gpu_excess','max_link_excess','traffic_error','wait_error')},
        summary={k:0 for k in ('memory_violations','memory_after_cleanup_reserved_mb','observed_wait_s',
            'censored_wait_s','transfer_mb','memory_defer_attempts','memory_peak_reserved_target_mb',
            'memory_peak_actual_target_mb')})


class ComparisonPreparationTests(unittest.TestCase):
    def test_matrix(self):
        ts=exp.tasks()
        self.assertEqual(len(ts),18)
        self.assertEqual({t['cohort'] for t in ts},{8,16})
        self.assertEqual({t['seed'] for t in ts},{2001,2002,2003})
        self.assertEqual({t['policy'] for t in ts},{'p1','early','queue-memory'})
        for n in (8,16):self.assertEqual(sum(t['cohort']==n for t in ts),9)

    def test_fixed_memory_and_background(self):
        for t in exp.tasks():
            c=exp.config(t)
            self.assertEqual(c.vram_mb,8192)
            self.assertEqual(c.users,t['cohort']+2)
            self.assertEqual(c.unified_gpu_order,'fcfs')
            self.assertEqual(c.memory_mode,'migration-reserved')

    def test_policy_identity(self):
        a,b,c=[exp.base.make_policy(k) for k in exp.POLICIES]
        self.assertEqual(a.name,'pallas-aligned-v1')
        self.assertEqual(b.early_seconds,1)
        self.assertEqual(c.name,'queue-memory-v1')
        self.assertEqual(c.level,'memory')
        self.assertFalse(c.suffix_mode)
        self.assertEqual(c.detour_hops,0)

    def test_invalid_arguments(self):
        for kwargs in ({'episodes':0},{'seeds':0},{'base_seed':-1},{'dt':.1}):
            with self.assertRaises(ValueError):exp.tasks(**kwargs)

    def test_event_groups_and_counts(self):
        r=fake_record(exp.tasks()[0]);g=r['groups']
        self.assertEqual(g['cohort']['completed'],24)
        self.assertEqual(g['background']['completed'],6)
        self.assertEqual(g['all']['completed'],30)
        self.assertEqual(g['cohort']['episode_max_mean_s'],1)
        self.assertEqual(g['cohort']['p99_s'],1)

    def test_no_completed_event_is_not_zero_latency(self):
        g=exp.group_metrics([dict(event='submit',t=20,uid=0,kind='recovery')],8,1)['cohort']
        self.assertIsNone(g['mean_s']);self.assertIsNone(g['p99_s'])
        self.assertEqual(g['pending'],1)
        self.assertEqual(g['completion_fraction'],0)

    def test_cancel_is_separate_from_pending(self):
        es=[dict(event=e,t=20,uid=0,kind='recovery') for e in ('submit','cancel')]
        g=exp.group_metrics(es,8,1)['cohort']
        self.assertEqual(g['pending'],0);self.assertEqual(g['cancelled'],1)

    def test_validate_groups_and_pairing(self):
        ts=exp.tasks()[:3];rs=[fake_record(t) for t in ts]
        exp.validate(rs,ts,'test')
        rs[-1]['trace_sha256']='different'
        with self.assertRaises(ValueError):exp.validate(rs,ts,'test')

    def test_tampered_metrics_fail(self):
        t=exp.tasks()[0];r=fake_record(t);r['groups']['cohort']['mean_s']=7
        with self.assertRaises(ValueError):exp.validate([r],[t],'test')

    def test_summary_scope_explicit(self):
        rs=[fake_record(t) for t in exp.tasks()]
        table=exp.summary_table(rs)
        self.assertEqual(len(table),6)
        r=next(r for r in table if r['cohort_users']==16)
        self.assertEqual(r['cohort_completed_total'],144)
        self.assertEqual(r['all_completed_total'],162)
        self.assertEqual(r['cohort_p99_seed_mean_s'],1)
        self.assertIn('cohort_episode_max_mean_seed_mean_s',r)

    def test_dry_run_creates_no_files_or_simulation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp,'ROOT',Path(tmp)), \
             patch.object(exp,'make_manifest',side_effect=lambda ts:dict(tasks=ts,sources={})), \
             patch.object(exp,'run_task',side_effect=AssertionError('simulation forbidden')):
            with redirect_stdout(io.StringIO()) as output:exp.main(['--users','16'])
            self.assertIn('DRY RUN',output.getvalue())
            self.assertEqual(list(Path(tmp).iterdir()),[])

    def test_split_execution_resume_and_combined_report_with_fake_workers(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp,'ROOT',Path(tmp)), \
             patch.object(exp,'make_manifest',side_effect=lambda ts:dict(tasks=ts,sources={})), \
             patch.object(exp,'run_task',side_effect=fake_record) as fake:
            with redirect_stdout(io.StringIO()):
                exp.main(['--users','8','--execute'])
                self.assertEqual(fake.call_count,9)
                exp.main(['--users','8','--execute'])
                self.assertEqual(fake.call_count,9)
                exp.main(['--users','16','--execute'])
                self.assertEqual(fake.call_count,18)
                exp.main(['--execute'])
                self.assertEqual(fake.call_count,18)
            reports=list(Path(tmp).glob('sim/results/*/*/reports/users_8_16.json'))
            self.assertEqual(len(reports),1)
            self.assertEqual(json.loads(reports[0].read_text())['runs'],18)


if __name__=='__main__':unittest.main()
