import random
import unittest
from unittest.mock import patch

from conversation import ConversationClock
from environment import Prep, Server
from policies import AlwaysRecompute, AlwaysTransfer, Detour, PallasApprox, TurnBoundary
from run import build_parser, finalize_cfg, run_policy
from unified_resources import Job, ResourceEngine
from unified_run import run_unified_policy


def server(sid=1, bw=10, parallel=1, speed=1000):
    return Server(sid, 100*sid, 0, 200, speed, bw, 6000, parallel)


def job(uid, kind='recovery', gpu=1000, link=0, release=0, deadline=10, target=1, activation=0):
    return Job(('test', uid), uid, 0, target, kind, release, deadline, gpu, link, activation)


class EngineTests(unittest.TestCase):
    def test_all_three_kinds_share_one_budget(self):
        e = ResourceEngine({1: server()})
        jobs = [job(i, k, link=100) for i, k in enumerate(('prep', 'recovery', 'boundary'))]
        for j in jobs:
            e.add(j)
        loads, done = e.advance(0, .5)
        self.assertFalse(done)
        self.assertAlmostEqual(sum(j.gpu_done for j in jobs), 500)
        self.assertAlmostEqual(sum(j.link_done for j in jobs), 5)
        self.assertEqual(loads[1].prefills, 3)
        self.assertEqual(len(e.jobs), 3)

    def test_later_arrival_includes_ongoing_recovery(self):
        e = ResourceEngine({1: server()})
        a, b = job(0), job(1, release=.25)
        e.add(a)
        e.advance(0, .25)
        e.add(b)
        e.advance(.25, .5)
        self.assertEqual(a.gpu_done+b.gpu_done, 750)
        self.assertEqual(b.gpu_done, 0)
        _, done = e.advance(.75, 1.25)
        self.assertEqual([j.finished_t for j in done], [1, 2])

    def test_priority_debits_background(self):
        for priority in (False, True):
            e = ResourceEngine({1: server()}, recovery_priority=priority)
            a, b = job(0, 'prep'), job(1)
            e.add(a)
            e.add(b)
            e.advance(0, .5)
            self.assertEqual(a.gpu_done+b.gpu_done, 500)
            self.assertEqual(b.gpu_done, 500 if priority else 0)

    def test_priority_uses_idle_parallel_slots(self):
        e = ResourceEngine({1: server(parallel=2)}, recovery_priority=True)
        a, b = job(0, 'prep'), job(1)
        e.add(a)
        e.add(b)
        e.advance(0, .5)
        self.assertEqual((a.gpu_done, b.gpu_done), (500, 500))

    def test_edf_changes_order_not_budget(self):
        e = ResourceEngine({1: server()}, gpu_order='edf')
        a, b = job(0, deadline=10), job(1, deadline=1)
        e.add(a)
        e.add(b)
        e.advance(0, .5)
        self.assertEqual((a.gpu_done, b.gpu_done), (0, 500))

    def test_transfer_is_served_over_time(self):
        e = ResourceEngine({1: server(bw=1)})
        j = job(0, gpu=0, link=10, activation=.075)
        e.add(j)
        e.advance(0, .5)
        self.assertEqual(j.link_done, .5)
        self.assertEqual(j.link_remaining, 9.5)
        _, done = e.advance(.5, 10)
        self.assertAlmostEqual(done[0].finished_t, 10.075)
        self.assertEqual(sum(x['sent_mb'] for x in e.ledger), 10)

    def test_link_reallocation_within_interval(self):
        e = ResourceEngine({1: server(bw=10)})
        a, b = job(0, gpu=0, link=1), job(1, gpu=0, link=9)
        e.add(a)
        e.add(b)
        _, done = e.advance(0, 1)
        self.assertEqual(len(done), 2)
        self.assertAlmostEqual(a.finished_t, .2)
        self.assertAlmostEqual(b.finished_t, 1)

    def test_per_request_cap_and_future_release(self):
        e = ResourceEngine({1: server(parallel=4)})
        a = job(0, release=.25)
        e.add(a)
        e.advance(0, .5)
        self.assertEqual(a.gpu_done, 250)

    def test_zero_capacity_preserves_work(self):
        e = ResourceEngine({1: server(bw=0, speed=0)})
        a = job(0, link=10)
        e.add(a)
        _, done = e.advance(0, 10)
        self.assertFalse(done)
        self.assertEqual((a.gpu_remaining, a.link_remaining), (1000, 10))

    def test_cancel_keeps_used_resource_accounting(self):
        e = ResourceEngine({1: server()})
        a = job(0)
        e.add(a)
        e.advance(0, .5)
        self.assertEqual(e.cancel(a.key).gpu_done, 500)
        e.advance(.5, .5)
        self.assertEqual(sum(x['gpu_tokens'] for x in e.ledger), 500)
        self.assertFalse(e.jobs)

    def test_targets_have_independent_budgets(self):
        e = ResourceEngine({0: server(0), 1: server(1)})
        for i in (0, 1):
            e.add(job(i, target=i))
        e.advance(0, .5)
        self.assertEqual([x['gpu_tokens'] for x in e.ledger], [500, 500])

    def test_invalid_work_duplicate_and_overlapping_intervals_rejected(self):
        e = ResourceEngine({1: server()})
        with self.assertRaises(ValueError):
            e.add(job(0, gpu=-1))
        a = job(0)
        e.add(a)
        with self.assertRaises(ValueError):
            e.add(a)
        e.advance(0, .5)
        with self.assertRaises(ValueError):
            e.advance(0, .5)

    def test_random_conservation_and_partition_invariance(self):
        def simulate(dt):
            e = ResourceEngine({1: server(parallel=2.5)}, gpu_order='edf')
            rng = random.Random(9)
            jobs = [job(i, gpu=rng.uniform(0, 1000), link=rng.uniform(0, 5),
                        release=rng.uniform(0, .5), deadline=rng.uniform(1, 4), activation=.075)
                    for i in range(20)]
            original = [(j.gpu_remaining, j.link_remaining) for j in jobs]
            for j in jobs:
                e.add(j)
            for i in range(round(20/dt)):
                e.advance(i*dt, dt)
            self.assertFalse(e.jobs)
            for j, (gpu, link) in zip(jobs, original):
                self.assertAlmostEqual(j.gpu_done, gpu)
                self.assertAlmostEqual(j.link_done, link)
            for r in e.ledger:
                self.assertLessEqual(r['gpu_tokens'], r['gpu_capacity']+1e-7)
                self.assertLessEqual(r['sent_mb'], r['link_capacity']+1e-7)
            return [j.finished_t for j in jobs]
        for a, b in zip(simulate(.5), simulate(.125)):
            self.assertAlmostEqual(a, b)


def config(users=1):
    cfg = finalize_cfg(build_parser().parse_args([
        '--resource-engine', 'unified-v3', '--conversation-clock', 'closed-loop',
        '--users', str(users), '--servers', '2']))
    cfg.seed, cfg.dt, cfg.kv_mb_per_token = 0, .5, 1
    return cfg


def row(x, respawn=False):
    return (x, 0, 0, 0, 1000, respawn, 0, 0, 0, 0, False, 0, 0)


_reset = ConversationClock.reset_user


def thinking(clock, u):
    _reset(clock, u)
    clock.states[u.id].phase = 'think'
    clock.states[u.id].think_left = 100
    clock.sync(u)


class Preparer(PallasApprox):
    def on_step(self, t, dt, users, servers, params, predictions, loads, metrics):
        if t == 0:
            u = users[0]
            u.epoch += 1
            u.prep = Prep(1, u.epoch, 0, .5, u.tokens, u.tokens)


class ReplayTests(unittest.TestCase):
    @patch.object(ConversationClock, 'reset_user', thinking)
    def test_promotion_retains_work_and_waits_for_completion(self):
        audit = {}
        trace = [([row(0)], {})] + [([row(100)], {})]*3
        result = run_unified_policy(Preparer(), config(), [server(0), server(1)], trace, audit)
        ev = next(x for x in audit['events'] if x['event'] == 'submit')
        self.assertEqual((ev['retained_mb'], ev['gpu_tokens']), (500, 500))
        self.assertEqual(result['unified_gpu_tokens'], 1000)
        self.assertEqual(result['sit_mean_s'], 1)
        self.assertEqual(audit['users'][0].anchor, 1)
        self.assertEqual(result['unified_pending_moves'], 0)

    @patch.object(ConversationClock, 'reset_user', thinking)
    def test_runner_does_not_double_serve_prep_and_recovery(self):
        class Mixed(Preparer):
            plan_handover = AlwaysRecompute.plan_handover
        audit = {}
        trace = [([row(0), row(0)], {}), ([row(0), row(100)], {})]
        result = run_unified_policy(Mixed(), config(2), [server(0), server(1)], trace, audit)
        interval = next(x for x in audit['ledger'] if x['t'] == .5 and x['target'] == 1)
        self.assertEqual(interval['gpu_tokens'], 500)
        self.assertEqual(result['unified_pending_moves'], 1)
        self.assertEqual(audit['users'][1].anchor, 0)

    @patch.object(ConversationClock, 'reset_user', thinking)
    def test_pending_transfer_is_censored_not_instantaneously_charged(self):
        audit = {}
        result = run_unified_policy(AlwaysTransfer(), config(), [server(0, 1), server(1, 1)],
                                    [([row(0)], {}), ([row(100)], {})], audit)
        self.assertEqual(result['transfer_mb'], .5)
        self.assertEqual(result['unified_pending_moves'], 1)
        self.assertEqual(result['unified_censored_move_age_s'], .5)
        self.assertEqual(audit['users'][0].anchor, 0)
        self.assertEqual(result['handovers'], 1)

    @patch.object(ConversationClock, 'reset_user', thinking)
    def test_return_cancels_without_stale_completion(self):
        audit = {}
        trace = [([row(0)], {}), ([row(100)], {}), ([row(0)], {})]
        result = run_unified_policy(AlwaysTransfer(), config(), [server(0, 1), server(1, 1)], trace, audit)
        self.assertEqual(result['unified_cancelled_moves'], 1)
        self.assertEqual(result['unified_pending_moves'], 0)
        self.assertEqual(audit['users'][0].anchor, 0)
        self.assertEqual(result['transfer_mb'], .5)

    @patch.object(ConversationClock, 'reset_user', thinking)
    def test_session_reset_cancels_old_work(self):
        audit = {}
        trace = [([row(0)], {}), ([row(100)], {}), ([row(100, True)], {})]
        result = run_unified_policy(AlwaysTransfer(), config(), [server(0, 1), server(1, 1)], trace, audit)
        self.assertEqual(result['unified_cancelled_moves'], 1)
        self.assertFalse(audit['pending'])
        self.assertEqual(audit['users'][0].session, 2)

    @patch.object(ConversationClock, 'reset_user', thinking)
    def test_boundary_uses_common_not_private_executor(self):
        audit, p = {}, TurnBoundary()
        p.name = 'renamed-boundary'
        with patch.object(p, 'on_step', side_effect=AssertionError('legacy executor called')):
            result = run_unified_policy(p, config(), [server(0), server(1)],
                                        [([row(0)], {})]+[([row(100)], {})]*6, audit)
        self.assertEqual(result['boundary_moves'], 1)
        self.assertTrue(any(x['kind'] == 'boundary' for x in audit['events']))
        self.assertEqual(audit['users'][0].anchor, 1)
        self.assertAlmostEqual(result['unified_gpu_tokens']+result['unified_sent_mb'], 1000)

    def test_closed_loop_wait_conservation_and_dispatch(self):
        cfg = config()
        cfg.turn_output_tokens, cfg.think_time = 2, 0
        trace = [([row(0)], {})]+[([row(100)], {})]*10
        a = run_policy(AlwaysRecompute(), cfg, [server(0), server(1)], trace)
        b = run_policy(AlwaysRecompute(), cfg, [server(0), server(1)], trace)
        self.assertEqual(a, b)
        self.assertGreater(a['observed_wait_s'], 0)
        self.assertAlmostEqual(a['observed_wait_s'], a['completed_wait_s']+a['censored_wait_s'])
        self.assertEqual(a['resource_engine_version'], 3)

    def test_new_suffix_is_not_sent_before_generation(self):
        def generating(clock, u):
            _reset(clock, u)
            s = clock.states[u.id]
            s.phase, s.remaining_tokens = 'generate', 100
            clock.sync(u)
        audit = {}
        with patch.object(ConversationClock, 'reset_user', generating):
            run_unified_policy(Preparer(), config(), [server(0), server(1)],
                               [([row(0)], {})], audit)
        self.assertEqual(sum(r['sent_mb'] for r in audit['ledger']), 0)
        self.assertGreater(audit['users'][0].prep.suffix_backlog_mb, 0)

    def test_background_settle_enters_same_recovery_queue(self):
        class Settler(Detour):
            def on_step(self, t, dt, users, servers, params, predictions, loads, metrics):
                if t == .5:
                    u = users[0]
                    self._trigger(u, u.server, t, t+2, stream_suffix=False)
        audit = {}
        result = run_unified_policy(Settler(), config(), [server(0), server(1)],
                                   [([row(0)], {})]+[([row(100)], {})]*10, audit)
        self.assertTrue(any(x['kind'] == 'settle' and x['event'] == 'complete'
                            for x in audit['events']))
        self.assertEqual(sum(x['kind'] == 'settle' and x['event'] == 'complete'
                             for x in audit['events']), 1)
        self.assertGreater(result['unified_gpu_tokens'], 1000)
        self.assertEqual(audit['users'][0].anchor, 1)

    def test_boundary_may_finish_current_response_but_blocks_next(self):
        cfg = config()
        cfg.turn_output_tokens, cfg.think_time = 2, 0
        audit = {}
        result = run_unified_policy(TurnBoundary(), cfg, [server(0), server(1)],
                                    [([row(0)], {})]+[([row(100)], {})]*10, audit)
        self.assertEqual(result['boundary_moves'], 1)
        self.assertGreater(result['observed_wait_s'], 0)
        self.assertAlmostEqual(result['observed_wait_s'],
                               result['completed_wait_s']+result['censored_wait_s'])

    def test_unsupported_modes_fail_loudly(self):
        with self.assertRaisesRegex(ValueError, 'closed-loop'):
            finalize_cfg(build_parser().parse_args(['--resource-engine', 'unified-v3']))
        with self.assertRaisesRegex(ValueError, 'memory'):
            finalize_cfg(build_parser().parse_args(['--resource-engine', 'unified-v3',
                '--conversation-clock', 'closed-loop', '--memory-mode', 'reserved']))
        with self.assertRaisesRegex(ValueError, 'observer'):
            run_policy(AlwaysRecompute(), config(), [server(0), server(1)], [], observer=object())


if __name__ == '__main__':
    unittest.main()
