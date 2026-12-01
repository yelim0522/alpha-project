"""Preparation-only tests: all simulation calls are mocked."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import burst_policy_validation as exp
from test_burst_policy_comparison import fake_record as original_fake


def fake_record(t):
    return dict(original_fake(t), guard_records=[], replan_records=[], forecast_calls=0, elapsed_s=0.)


class ValidationPreparationTests(unittest.TestCase):
    def test_matrix_and_budget(self):
        ts = exp.tasks()
        self.assertEqual(len(ts), 720)
        self.assertEqual(len({exp.base.name(t) for t in ts}), 720)
        self.assertEqual({t['seed'] for t in ts}, set(range(5001, 5031)))
        self.assertEqual(exp.COHORTS, (4, 8, 12, 16, 24, 36))
        self.assertEqual({t['policy'] for t in ts}, set(exp.POLICIES))
        for n in exp.COHORTS:
            self.assertEqual(sum(t['cohort'] == n for t in ts), 120)
        for t in ts:
            c = exp.config(t)
            self.assertEqual((c.users, c.vram_mb), (t['cohort']+2, 8192))
            self.assertEqual(c.memory_mode, 'migration-reserved')
            self.assertEqual(c.unified_gpu_order, 'fcfs')
            self.assertEqual((t['episodes'], t['seconds'], t['dt']), (3, 180, .0625))

    def test_invalid_settings(self):
        for kwargs in ({'seeds': 0}, {'episodes': 0}, {'base_seed': -1}, {'dt': .1}):
            with self.assertRaises(ValueError):
                exp.tasks(**kwargs)

    def test_manifest_dependencies_and_identity(self):
        m = exp.make_manifest(exp.tasks())
        exp.source_check(m)
        for name in ('bounded_replan_policy.py', 'bounded_replan_pilot.py',
                     'personal_guard_pilot.py', 'personal_guard_policy.py', 'burst_policy_validation.py'):
            self.assertIn('scripts/'+name, m['sources'])
        self.assertEqual(m['cache'].split()[0], 'disabled')
        self.assertNotEqual(exp.base.digest(m), exp.base.digest(exp.make_manifest(exp.tasks(seeds=29))))

    def test_dry_run_cannot_simulate_or_write(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp, 'ROOT', Path(tmp)), \
             patch.object(exp, 'make_manifest', side_effect=lambda ts: dict(tasks=ts, sources={})), \
             patch.object(exp, 'run_task', side_effect=AssertionError('simulation forbidden')), \
             patch.object(exp.base, 'scenario', side_effect=AssertionError('trace forbidden')):
            with redirect_stdout(io.StringIO()) as output:
                exp.main([])
                exp.main(['--users', '36'])
            self.assertIn('720 selected runs', output.getvalue())
            self.assertIn('120 selected runs', output.getvalue())
            self.assertIn('DRY RUN', output.getvalue())
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_policy_factory_routing_without_simulation(self):
        for t in exp.tasks(seeds=1)[:4]:
            def intercept(task):
                p = exp.base.make_policy(task['policy'])
                if task['policy'] == 'replan':
                    self.assertIsInstance(p, exp.pilot.BoundedReplan)
                    self.assertTrue(p.enabled)
                elif task['policy'] == 'early':
                    self.assertEqual(p.early_seconds, 1.)
                elif task['policy'] == 'queue-memory':
                    self.assertEqual(p.name, 'queue-memory-v1')
                    self.assertEqual(p.level, 'memory')
                    self.assertFalse(p.suffix_mode)
                else:
                    self.assertEqual(p.name, 'pallas-aligned-v1')
                return fake_record(task)
            with patch.object(exp.sweep, 'run_task', side_effect=intercept):
                r = exp.run_task(t)
                self.assertEqual(r['replan_records'], [])

    def test_pairing_tampering_and_task_checks(self):
        ts = exp.tasks(seeds=1)[:4]
        rows = [fake_record(t) for t in ts]
        exp.validate(rows, ts, 'test')
        rows[-1]['trace_sha256'] = 'wrong'
        with self.assertRaises(ValueError):
            exp.validate(rows, ts, 'test')
        row = fake_record(ts[0])
        row['task'] = dict(ts[0], seconds=999)
        with self.assertRaises(ValueError):
            exp.validate([row], ts[:1], 'test')
        row = fake_record(ts[0])
        row['groups']['cohort']['mean_s'] += 1
        with self.assertRaises(ValueError):
            exp.validate([row], ts[:1], 'test')

    def test_resume_split_reports_and_no_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp, 'ROOT', Path(tmp)), \
             patch.object(exp, 'make_manifest', side_effect=lambda ts: dict(tasks=ts, sources={})), \
             patch.object(exp, 'run_task', side_effect=fake_record) as fake:
            with redirect_stdout(io.StringIO()):
                args = ['--seeds', '2', '--execute']
                exp.main(args+['--users', '36'])
                self.assertEqual(fake.call_count, 8)
                self.assertFalse(list(Path(tmp).rglob('users_all.csv')))
                exp.main(args+['--users', '36'])
                self.assertEqual(fake.call_count, 8)
                exp.main(args)
                self.assertEqual(fake.call_count, 48)
                before = {p: p.read_bytes() for p in Path(tmp).rglob('*') if p.is_file()}
                exp.main(args)
                self.assertEqual(fake.call_count, 48)
                self.assertEqual(before, {p: p.read_bytes() for p in Path(tmp).rglob('*') if p.is_file()})
            path = next(Path(tmp).rglob('users_all.json'))
            report = json.loads(path.read_text())
            self.assertEqual(report['runs'], 48)
            self.assertEqual(len(report['rows']), 24)
            self.assertTrue(all(row['seeds'] == 2 for row in report['rows']))
            self.assertNotIn('p99', path.with_suffix('.csv').read_text())
            seed_csv = path.with_name('users_all_seeds.csv')
            self.assertEqual(len(seed_csv.read_text().splitlines()), 49)

    def test_interrupt_resumes_saved_records(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp, 'ROOT', Path(tmp)), \
             patch.object(exp, 'make_manifest', side_effect=lambda ts: dict(tasks=ts, sources={})):
            calls = []
            def interrupted(t):
                calls.append(t)
                if len(calls) == 3:
                    raise KeyboardInterrupt()
                return fake_record(t)
            args = ['--users', '8', '--seeds', '1', '--execute']
            with redirect_stdout(io.StringIO()), patch.object(exp, 'run_task', side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    exp.main(args)
            self.assertEqual(len(list(Path(tmp).rglob('runs/*.json'))), 2)
            with redirect_stdout(io.StringIO()), patch.object(exp, 'run_task', side_effect=fake_record) as fake:
                exp.main(args)
                self.assertEqual(fake.call_count, 2)


if __name__ == '__main__':
    unittest.main()
