"""Preparation only: real simulation entry points are mocked, never executed."""
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import burst_load_sweep_v2 as exp
from test_burst_policy_comparison import fake_record


class SweepV2PreparationTests(unittest.TestCase):
    def test_default_matrix_and_budget(self):
        ts = exp.tasks()
        self.assertEqual(len(ts), 540)
        self.assertEqual(exp.COHORTS, (4, 8, 12, 16, 20, 24, 28, 32, 36))
        self.assertEqual({t['seed'] for t in ts}, set(range(3001, 3021)))
        self.assertEqual(len({exp.base.name(t) for t in ts}), 540)
        args = exp.parser().parse_args([])
        self.assertEqual((args.seeds, args.base_seed), (20, 3001))
        for n in exp.COHORTS:
            group = [t for t in ts if t['cohort'] == n]
            self.assertEqual(len(group), 60)
            self.assertEqual({t['policy'] for t in group}, {'p1', 'early', 'queue-memory'})
            c = exp.config(group[0])
            self.assertEqual(c.users, n+2)
            self.assertEqual(c.vram_mb, 8192)
            self.assertEqual(c.memory_mode, 'migration-reserved')
            self.assertEqual(c.unified_gpu_order, 'fcfs')
            self.assertEqual(group[0]['spread'], 1.)
            self.assertEqual(group[0]['seconds'], 180)

    def test_custom_settings_and_old_policy_parameters(self):
        ts = exp.tasks(seeds=3, base_seed=2001)
        self.assertEqual(len(ts), 81)
        previous = exp.previous.tasks()
        subset = [dict(t, stage='load-sweep') for t in ts if t['cohort'] <= 24]
        self.assertEqual(subset, previous)
        for kwargs in ({'seeds': 0}, {'episodes': 0}, {'base_seed': -1}, {'dt': .1}):
            with self.assertRaises(ValueError):
                exp.tasks(**kwargs)

    def test_manifest_tracks_all_drivers(self):
        m = exp.make_manifest(exp.tasks())
        for path in ('scripts/burst_load_sweep_v2.py', 'scripts/burst_load_sweep.py',
                     'scripts/burst_policy_comparison.py', 'sim/unified_run.py'):
            self.assertIn(path, m['sources'])
        exp.source_check(m)
        self.assertEqual(m['schema'], 'burst-load-sweep-v2')

    def test_default_dry_run_no_simulation_or_files(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp, 'ROOT', Path(tmp)), \
             patch.object(exp, 'make_manifest', side_effect=lambda ts: dict(tasks=ts, sources={})), \
             patch.object(exp.previous, 'run_task', side_effect=AssertionError('simulation forbidden')):
            with redirect_stdout(io.StringIO()) as out:
                exp.main([])
                exp.main(['--users', '36'])
            self.assertIn('540 selected runs', out.getvalue())
            self.assertIn('60 selected runs', out.getvalue())
            self.assertIn('DRY RUN', out.getvalue())
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_fake_resume_and_seed_reports(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp, 'ROOT', Path(tmp)), \
             patch.object(exp, 'make_manifest', side_effect=lambda ts: dict(tasks=ts, sources={})), \
             patch.object(exp.previous, 'run_task', side_effect=fake_record) as fake:
            # Use two synthetic seeds to exercise persistence cheaply; the full
            # 20-seed configuration is checked separately, without simulation.
            common = ['--seeds', '2', '--execute']
            with redirect_stdout(io.StringIO()):
                exp.main(common+['--users', '36'])
                self.assertEqual(fake.call_count, 6)
                self.assertFalse(list(Path(tmp).rglob('users_all.csv')))
                exp.main(common+['--users', '36'])
                self.assertEqual(fake.call_count, 6)
                exp.main(common)
                self.assertEqual(fake.call_count, 54)
                before = {p: p.read_bytes() for p in Path(tmp).rglob('*') if p.is_file()}
                exp.main(common)
                self.assertEqual(fake.call_count, 54)
                self.assertEqual(before, {p: p.read_bytes() for p in Path(tmp).rglob('*') if p.is_file()})
            path = next(Path(tmp).rglob('users_all.json'))
            report = json.loads(path.read_text())
            self.assertEqual(report['runs'], 54)
            self.assertEqual(len(report['rows']), 27)
            self.assertTrue(all(r['seeds'] == 2 for r in report['rows']))
            seed_csv = path.with_name('users_all_seeds.csv')
            seed_rows = list(csv.DictReader(io.StringIO(seed_csv.read_text())))
            self.assertEqual(len(seed_rows), 54)
            self.assertEqual({r['seed'] for r in seed_rows}, {'3001', '3002'})
            self.assertNotIn('p99', seed_csv.read_text())
            self.assertNotIn('p99', path.with_suffix('.csv').read_text())


if __name__ == '__main__':
    unittest.main()
