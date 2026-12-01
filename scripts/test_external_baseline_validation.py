"""Small integration edge cases; no large performance experiment."""
import unittest

import burst_experiment as base
import external_baseline_validation as validation
from unified_run import run_unified_policy


class IntegrationTests(unittest.TestCase):
    def replay(self, name, *, seconds=22, memory=None, hints=True, false_hint=False, reset=False):
        task = dict(validation.tasks()[0], policy=name, seconds=seconds)
        cfg = base.config(task)
        if memory is not None:
            cfg.vram_mb = memory
        servers, trace, _ = base.scenario(task, cfg)
        if not hints:
            trace = [(rows, {}) for rows, _ in trace]
        if false_hint:
            # Predicted users stay on source; no future trace is exposed to policy.
            for rows, _ in trace:
                for uid in range(task['cohort']):
                    rows[uid] = (0.,)+rows[uid][1:]
        if reset:
            for step in range(round(19/cfg.dt), len(trace)):
                rows, predictions = trace[step]
                predictions.clear()
                for uid, row in enumerate(rows):
                    row = list(row); row[0] = 0.; row[5] = step == round(19/cfg.dt)
                    rows[uid] = tuple(row)
        policy, audit = validation.make_policy(name), {}
        summary = run_unified_policy(policy, cfg, servers, trace, audit)
        base.diagnostics(audit, summary, dict(task, users=cfg.users))
        arrivals = sum(e['event']=='submit' for e in audit['events'])
        self.assertEqual(arrivals, summary['unified_completed_moves'] +
                         summary['unified_cancelled_moves'] + summary['unified_pending_moves'])
        return summary, audit

    def test_registry_contains_five_real_distinct_policies(self):
        self.assertEqual(len({validation.make_policy(p).__class__ for p in validation.POLICIES}), 5)

    def test_all_policies_zero_memory_never_materialize(self):
        for name in validation.POLICIES:
            with self.subTest(name=name):
                s, a = self.replay(name, memory=0)
                self.assertEqual(s['memory_peak_actual_target_mb'], 0)
                self.assertEqual(s['unified_completed_moves'], 0)
                self.assertEqual(s['unified_pending_moves'], 4)
                self.assertEqual(s['unified_sent_mb'], 0)
                self.assertEqual(s['unified_gpu_tokens'], 0)

    def test_no_hints_is_a_valid_reactive_fallback(self):
        for name in validation.POLICIES:
            with self.subTest(name=name):
                s, _ = self.replay(name, seconds=360, hints=False)
                self.assertEqual(s['unified_completed_moves'], 4)
                self.assertEqual(s['prep_rate_pct'], 0)

    def test_short_horizon_keeps_unfinished_work_censored(self):
        for name in ('edgeflow-approx', 'symphony-inspired'):
            with self.subTest(name=name):
                s, _ = self.replay(name)
                self.assertGreater(s['unified_pending_moves'], 0)
                self.assertGreater(s['censored_wait_s'], 0)
                self.assertEqual(s['memory_after_cleanup_reserved_mb'], 0)

    def test_spurious_advisory_invalidates_without_ghost_migration(self):
        s, a = self.replay('symphony-inspired', seconds=360, false_hint=True)
        self.assertEqual(s['symphony_invalidations'], 2)
        self.assertEqual(s['unified_completed_moves'], 2)  # prior recoveries only
        self.assertFalse(any(e['event']=='submit' and e['uid'] < 2 for e in a['events']))

    def test_reset_releases_pending_work_for_all_policies(self):
        for name in validation.POLICIES:
            with self.subTest(name=name):
                s, _ = self.replay(name, seconds=30, reset=True)
                self.assertEqual(s['unified_pending_moves'], 0)
                self.assertEqual(s['memory_after_cleanup_reserved_mb'], 0)
                self.assertEqual(s['memory_end_pending'], 0)


if __name__ == '__main__':
    unittest.main()
