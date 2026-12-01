import unittest
from unittest.mock import patch

from conversation import ConversationClock
from migration_memory import MigrationMemory
from policies import AlwaysTransfer, AlwaysRecompute, TurnBoundary, HedgedPallas
from environment import Prep
from unified_resources import ResourceEngine
from unified_run import run_unified_policy
from run import build_parser, finalize_cfg
from test_unified_resources import server, job, config, row, thinking, Preparer


def engine(budget=1000):
    s = server()
    s.vram_budget_mb = budget
    m = MigrationMemory({1: s}, 1)
    return ResourceEngine({1: s}, memory=m), m


def work(uid=0, kind='recovery', gpu=1000, link=0):
    j = job(uid, kind, gpu=gpu, link=link)
    j.memory_required_mb = gpu+link
    return j


class MemoryTests(unittest.TestCase):
    def test_identical_positive_budget_contract_for_all_kinds(self):
        for kind in ('prep', 'recovery', 'boundary', 'settle'):
            e, m = engine(505)
            j = work(kind=kind, gpu=500, link=5)
            e.add(j)
            e.advance(0, .5)
            self.assertTrue(j.admitted)
            self.assertEqual((j.gpu_done, j.link_done), (500, 5))
            self.assertEqual(m.entries[j.key].actual, 505)
            self.assertEqual(m.total(1), 505)

    def test_same_zero_budget_rule_for_every_kind(self):
        for kind in ('prep', 'recovery', 'boundary', 'settle'):
            e, m = engine(0)
            j = work(kind=kind)
            e.add(j)
            _, completed = e.advance(0, .5)
            self.assertFalse(completed)
            self.assertFalse(j.admitted)
            self.assertEqual(j.gpu_done, 0)
            self.assertEqual(m.total(1), 0)

    def test_actual_is_included_not_added_to_reservation(self):
        e, m = engine()
        j = work()
        e.add(j)
        e.advance(0, .5)
        r = m.entries[j.key]
        self.assertEqual((r.reserved, r.actual), (1000, 500))
        self.assertEqual(m.total(1), 1000)

    def test_two_jobs_cannot_overcommit_and_release_unblocks(self):
        e, m = engine()
        a, b = work(0), work(1, 'boundary')
        e.add(a)
        e.add(b)
        _, done = e.advance(0, 1)
        self.assertEqual(done, [a])
        self.assertEqual(b.gpu_done, 0)
        m.release(a.key, 'completion')
        _, done = e.advance(1, 1)
        self.assertEqual(done, [b])
        m.release(b.key, 'completion')
        self.assertFalse(m.entries)

    def test_oversize_does_not_block_smaller_fitting_job(self):
        e, m = engine()
        a, b = work(0, gpu=1001), work(1, gpu=500)
        e.add(a)
        e.add(b)
        e.advance(0, .5)
        self.assertEqual(a.gpu_done, 0)
        self.assertEqual(b.gpu_done, 500)

    def test_growth_failure_retains_bytes_but_stops_service(self):
        e, m = engine(1100)
        a, b = work(0, 'prep'), work(1, 'prep', gpu=100)
        e.add(a)
        e.add(b)
        e.advance(0, .25)
        a.memory_required_mb = 1100
        e.advance(.25, .25)
        self.assertFalse(a.admitted)
        self.assertEqual(a.gpu_done, 250)
        self.assertEqual(m.entries[a.key].actual, 250)
        e.cancel(b.key)
        e.advance(.5, .25)
        self.assertTrue(a.admitted)
        self.assertEqual(a.gpu_done, 500)
        self.assertEqual(m.total(1), 1100)

    def test_promotion_is_atomic(self):
        e, m = engine()
        a = work(0, 'prep')
        e.add(a)
        e.advance(0, .5)
        b = work(1, gpu=500)
        b.resident_mb, b.memory_required_mb = 500, 1000
        m.promote(a.key, b.key, 1, 500)
        e.cancel(a.key)
        e.add(b)
        self.assertEqual(m.total(1), 1000)
        e.advance(.5, .5)
        self.assertEqual(b.resident_mb, 1000)
        self.assertEqual(m.stats['promotions'], 1)

    def test_return_and_horizon_cleanup_are_idempotent(self):
        e, m = engine()
        a = work(0, 'prep')
        e.add(a)
        e.advance(0, .5)
        e.cancel(a.key)
        e.cancel(a.key)
        self.assertEqual(m.stats['releases'], 1)
        b = work(1, 'prep')
        e.add(b)
        e.advance(.5, .5)
        m.finish(e.jobs)
        self.assertEqual(m.stats['end_actual_mb'], 500)
        self.assertEqual(m.stats['after_cleanup_reserved_mb'], 0)

    def test_underreservation_and_unapproved_write_fail(self):
        e, m = engine()
        j = work()
        j.memory_required_mb = 999
        e.add(j)
        with self.assertRaises(AssertionError):
            e.advance(0, .5)
        with self.assertRaises(AssertionError):
            m.write(j, 1)

    def test_bad_capacity_and_orphan_ownership_fail(self):
        s = server()
        s.vram_budget_mb = float('nan')
        with self.assertRaises(ValueError):
            MigrationMemory({1: s}, 1)
        e, m = engine()
        e.add(work())
        e.advance(0, .5)
        with self.assertRaises(AssertionError):
            m.finish([])


def common_cfg():
    cfg = config()
    cfg.memory_mode = 'migration-reserved'
    return cfg


def servers(budget):
    a, b = server(0), server(1)
    a.vram_budget_mb = b.vram_budget_mb = budget
    return [a, b]


class MemoryReplayTests(unittest.TestCase):
    @patch.object(ConversationClock, 'reset_user', thinking)
    def test_never_approved_prep_is_not_counted_as_used(self):
        cfg = common_cfg()
        cfg.unified_activation = 'policy'
        r = run_unified_policy(Preparer(), cfg, servers(0),
                               [([row(0)], {}), ([row(100)], {})])
        self.assertEqual(r['prep_used'], 0)
        self.assertEqual(r['memory_promotions'], 0)
        self.assertEqual(r['unified_pending_moves'], 1)

    @patch.object(ConversationClock, 'reset_user', thinking)
    def test_deadline_extension_pauses_prep_then_promotes_without_rebuilding(self):
        class Revised(Preparer):
            def on_step(self, t, dt, users, srv, params, predictions, loads, metrics):
                super().on_step(t, dt, users, srv, params, predictions, loads, metrics)
                if t == .5:
                    users[0].prep.deadline_t = 100
        audit = {}
        r = run_unified_policy(Revised(), common_cfg(), servers(1020),
                               [([row(0)], {})]*2+[([row(100)], {})]*4, audit)
        self.assertGreater(r['memory_renew_rejected'], 0)
        ev = next(x for x in audit['events'] if x['event'] == 'submit')
        self.assertEqual((ev['retained_mb'], ev['gpu_tokens']), (500, 500))
        self.assertEqual(r['unified_gpu_tokens'], 1000)
        self.assertEqual(r['memory_admissions'], 1)
        self.assertEqual(r['memory_violations'], 0)

    @patch.object(ConversationClock, 'reset_user', thinking)
    def test_all_replay_paths_obey_zero_memory(self):
        for p in (AlwaysTransfer(), AlwaysRecompute(), Preparer(), TurnBoundary()):
            audit = {}
            r = run_unified_policy(p, common_cfg(), servers(0),
                                   [([row(0)], {})]+[([row(100)], {})]*5, audit)
            self.assertEqual(r['unified_gpu_tokens'], 0)
            self.assertEqual(r['unified_sent_mb'], 0)
            self.assertEqual(r['memory_peak_actual_target_mb'], 0)
            self.assertEqual(r['unified_completed_moves'], 0)
            self.assertEqual(audit['users'][0].anchor, 0)
            self.assertGreater(r['memory_oversize_attempts'], 0)
            self.assertFalse(audit['memory'].entries)

    @patch.object(ConversationClock, 'reset_user', thinking)
    def test_residual_inherits_one_reservation(self):
        r = run_unified_policy(Preparer(), common_cfg(), servers(1100),
                               [([row(0)], {})]+[([row(100)], {})]*4)
        self.assertEqual(r['memory_promotions'], 1)
        self.assertEqual(r['memory_admissions'], 1)
        self.assertEqual(r['unified_gpu_tokens'], 1000)
        self.assertLessEqual(r['memory_peak_reserved_target_mb'], 1100)
        self.assertEqual(r['memory_end_reserved_mb'], 0)

    @patch.object(ConversationClock, 'reset_user', thinking)
    def test_reset_and_return_release_memory(self):
        for last in (row(0), row(100, True)):
            r = run_unified_policy(AlwaysTransfer(), common_cfg(), servers(1100),
                                   [([row(0)], {}), ([row(100)], {}), ([last], {})])
            self.assertEqual(r['unified_cancelled_moves'], 1)
            self.assertEqual(r['memory_end_reserved_mb'], 0)
            self.assertEqual(r['memory_after_cleanup_reserved_mb'], 0)

    @patch.object(ConversationClock, 'reset_user', thinking)
    def test_hedged_copy_promotion_and_other_copy_release(self):
        class Copies(HedgedPallas):
            def on_step(self, t, dt, users, srv, params, predictions, loads, metrics):
                if t == 0:
                    u = users[0]
                    u.hedge_preps[1] = Prep(1, 1, 0, .5, u.tokens, u.tokens)
                    u.hedge_preps[2] = Prep(2, 2, 0, .5, u.tokens, u.tokens)
        srv = servers(1100)+[server(2)]
        srv[2].vram_budget_mb = 1100
        r = run_unified_policy(Copies(), common_cfg(), srv,
                               [([row(0)], {})]+[([row(100)], {})]*4)
        self.assertEqual(r['memory_admissions'], 2)
        self.assertEqual(r['memory_promotions'], 1)
        self.assertEqual(r['memory_end_reserved_mb'], 0)
        self.assertEqual(r['memory_violations'], 0)

    def test_cli_requires_unified_engine(self):
        with self.assertRaisesRegex(ValueError, 'unified-v3'):
            finalize_cfg(build_parser().parse_args(['--memory-mode', 'migration-reserved']))
        cfg = finalize_cfg(build_parser().parse_args(['--resource-engine', 'unified-v3',
            '--conversation-clock', 'closed-loop', '--memory-mode', 'migration-reserved', '--alternatives']))
        self.assertEqual(cfg.memory_mode, 'migration-reserved')


if __name__ == '__main__':
    unittest.main()
