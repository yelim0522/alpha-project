"""Observer isolation, case accounting and small controlled replay checks."""
from contextlib import redirect_stdout
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joint_plan_audit as audit


class JointAuditTests(unittest.TestCase):
    def test_matrix_is_development_only(self):
        ts = audit.tasks()
        self.assertEqual(len(ts), 9)
        self.assertEqual({t['seed'] for t in ts}, {4001, 4002, 4003})
        self.assertEqual({t['cohort'] for t in ts}, {8, 16, 36})
        for t in ts:
            self.assertEqual(t['episodes'], 1)
            self.assertEqual(audit.comparison.config(t).vram_mb, 8192)

    def test_dry_run_never_runs_or_writes(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(audit, 'ROOT', Path(tmp)), \
             patch.object(audit, 'manifest', return_value={'sources': {}}), \
             patch.object(audit, 'run_task', side_effect=AssertionError('forbidden')):
            with redirect_stdout(io.StringIO()) as out:
                audit.main([])
            self.assertIn('DRY RUN', out.getvalue())
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_reproduction_rejects_behavior_change(self):
        a = dict(summary={'mean': 1}, elapsed_s=2)
        audit.assert_reproduction(a, dict(a, elapsed_s=4))
        with self.assertRaises(AssertionError):
            audit.assert_reproduction(a, dict(a, summary={'mean': 2}))

    def test_untriggered_pending_and_post_handover_not_hidden(self):
        row = dict(forecast_records=[], events=[dict(uid=0, kind='recovery', event='submit', t=20)])
        initial = dict(uid=0, session=1, created_t=15, start=20, t_ho=20, target=1, predicted_finish=None)
        def snap(t, finish):
            return dict(t=t, target=1, entries=[dict(uid=0, session=1, finish=finish)])
        info = dict(initial_plans=[initial], joint_snapshots=[snap(15, None), snap(20, 22), snap(21, 23)])
        c = audit.cases_from(row, info)[0]
        self.assertFalse(c['triggered'])
        self.assertIsNone(c['actual_finish'])
        self.assertIsNone(c['latest_joint_finish'])
        self.assertEqual(c['latest_joint_t'], 15)
        row['events'].append(dict(uid=0, kind='recovery', event='complete', t=22, wait_s=2))
        c = audit.cases_from(row, info)[0]
        self.assertEqual(c['actual_finish'], 22)
        self.assertIsNone(c['initial_error_s'])

    def test_repeated_episode_identities(self):
        row = dict(forecast_records=[dict(uid=0, session=2)], events=[])
        info = dict(initial_plans=[], joint_snapshots=[])
        for i in range(2):
            offset = i*60
            row['events'].extend([dict(uid=0, kind='recovery', event='submit', t=offset+20),
                                 dict(uid=0, kind='recovery', event='complete', t=offset+23, wait_s=3)])
            info['initial_plans'].append(dict(uid=0, session=i+1, created_t=offset+15,
                start=offset+19, t_ho=offset+20, target=1, predicted_finish=offset+22))
            info['joint_snapshots'].append(dict(t=offset+15, target=1,
                entries=[dict(uid=0, session=i+1, finish=offset+23)]))
        cases = audit.cases_from(row, info)
        self.assertEqual([c['actual_finish'] for c in cases], [23, 83])
        self.assertEqual([c['triggered'] for c in cases], [False, True])
        self.assertEqual([c['same_batch_error_s'] for c in cases], [0, 0])

    def test_tiny_simulation_exact_reproduction(self):
        t = dict(audit.tasks()[0], cohort=4)
        row = audit.run_task(t)
        row['manifest_sha256'] = 'test'
        audit.validate(row, t, 'test')
        self.assertEqual(len(row['cases']), 4)
        self.assertEqual(row['summary']['matched'], 4)
        self.assertGreater(row['summary']['extra_audit_calls'], 0)
        bad = copy.deepcopy(row)
        bad['cases'][0]['initial_error_s'] = 99
        with self.assertRaises(ValueError):
            audit.validate(bad, t, 'test')
        with tempfile.TemporaryDirectory() as tmp, patch.object(audit, 'ROOT', Path(tmp)), \
             patch.object(audit, 'tasks', return_value=[t]), \
             patch.object(audit, 'manifest', return_value={'sources': {}}), \
             patch.object(audit, 'run_task', return_value=copy.deepcopy(row)) as run:
            with redirect_stdout(io.StringIO()):
                audit.main(['--execute'])
                before = {p: p.read_bytes() for p in Path(tmp).rglob('*') if p.is_file()}
                audit.main(['--execute'])
            self.assertEqual(run.call_count, 1)
            self.assertEqual(before, {p: p.read_bytes() for p in Path(tmp).rglob('*') if p.is_file()})


if __name__ == '__main__':
    unittest.main()
