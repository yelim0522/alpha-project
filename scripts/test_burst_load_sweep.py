"""Preparation tests with fabricated events only: never run a simulation."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import burst_load_sweep as exp
from test_burst_policy_comparison import fake_record


class LoadSweepPreparationTests(unittest.TestCase):
    def test_matrix_and_fixed_configuration(self):
        ts = exp.tasks()
        self.assertEqual(len(ts), 54)
        for n in exp.COHORTS:
            self.assertEqual(sum(t['cohort'] == n for t in ts), 9)
        for t in ts:
            c = exp.config(t)
            self.assertEqual(c.vram_mb, 8192)
            self.assertEqual(c.users, t['cohort']+2)
            self.assertEqual(c.unified_gpu_order, 'fcfs')
            self.assertEqual(c.memory_mode, 'migration-reserved')
            self.assertEqual(t['spread'], 1.)
            self.assertEqual(t['dt'], .0625)
        self.assertEqual({t['policy'] for t in ts}, {'p1', 'early', 'queue-memory'})

    def test_shared_parameters_match_previous_experiment(self):
        old = exp.comparison.tasks()
        new = [dict(t, stage='comparison') for t in exp.tasks() if t['cohort'] in (8, 16)]
        self.assertEqual(new, old)

    def test_invalid_parameters(self):
        for kwargs in ({'episodes': 0}, {'seeds': 0}, {'base_seed': -1}, {'dt': .1}):
            with self.assertRaises(ValueError):
                exp.tasks(**kwargs)

    def test_summary_omits_only_p99(self):
        rows = [fake_record(t) for t in exp.tasks()]
        old = exp.comparison.summary_table(rows)
        new = exp.summary_table(rows)
        self.assertEqual(len(new), 18)
        self.assertEqual(new, [{k: v for k, v in r.items() if 'p99' not in k} for r in old])
        self.assertNotIn('p99', exp.comparison.csv_text(new))
        for row in new:
            self.assertEqual(row['cohort_completed_total'], row['cohort_users']*9)
            self.assertEqual(row['background_completed_total'], 18)

    def test_manifest_tracks_wrapper_and_reused_engine(self):
        m = exp.make_manifest(exp.tasks())
        for name in ('scripts/burst_load_sweep.py', 'scripts/burst_policy_comparison.py',
                     'scripts/burst_experiment.py', 'sim/unified_run.py'):
            self.assertIn(name, m['sources'])
        exp.source_check(m)

    def test_dry_run_does_not_simulate_or_create_results(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp, 'ROOT', Path(tmp)), \
             patch.object(exp, 'make_manifest', side_effect=lambda ts: dict(tasks=ts, sources={})), \
             patch.object(exp, 'run_task', side_effect=AssertionError('simulation forbidden')):
            with redirect_stdout(io.StringIO()) as output:
                exp.main([])
            self.assertIn('54 selected runs', output.getvalue())
            self.assertIn('DRY RUN', output.getvalue())
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_fake_split_resume_only_publishes_complete_coverage(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp, 'ROOT', Path(tmp)), \
             patch.object(exp, 'make_manifest', side_effect=lambda ts: dict(tasks=ts, sources={})), \
             patch.object(exp, 'run_task', side_effect=fake_record) as fake:
            with redirect_stdout(io.StringIO()):
                exp.main(['--users', '4', '--execute'])
                self.assertEqual(fake.call_count, 9)
                self.assertFalse(list(Path(tmp).rglob('users_all.csv')))
                exp.main(['--users', '4', '--execute'])
                self.assertEqual(fake.call_count, 9)
                exp.main(['--execute'])
                self.assertEqual(fake.call_count, 54)
                before = {p: p.read_bytes() for p in Path(tmp).rglob('*') if p.is_file()}
                exp.main(['--execute'])
                self.assertEqual(fake.call_count, 54)
                self.assertEqual(before, {p: p.read_bytes() for p in Path(tmp).rglob('*') if p.is_file()})
            report = next(Path(tmp).rglob('users_all.json'))
            data = json.loads(report.read_text())
            self.assertEqual(data['runs'], 54)
            self.assertEqual(len(data['rows']), 18)
            self.assertEqual(len(list(report.parent.glob('*.csv'))), 7)
            self.assertNotIn('p99', report.with_suffix('.csv').read_text())


if __name__ == '__main__':
    unittest.main()
