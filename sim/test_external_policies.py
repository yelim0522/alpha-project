import copy
import unittest
from types import SimpleNamespace

from environment import Server, CostParams, User
from external_policies import (EdgeProfile, LayerPipeline, LayerCache,
                               EdgeFlowApprox, SymphonyInspired, pipeline_cost)
from migration_memory import MigrationMemory
from prediction import Prediction
from unified_resources import Job, ResourceEngine
from metrics import Metrics


PROFILE = EdgeProfile(5, .5, 2., 'retained-source-activations', 'analytic-fixture')


def engine(cap=100, speed=1, bw=1, parallel=1):
    s = Server(0, 0, 0, 100, speed, bw, cap, parallel)
    m = MigrationMemory({0: s}, 1)
    return ResourceEngine({0: s}, memory=m)


def staged(w, uid=0, kind='recovery', key=None):
    return Job(key or ('stage', uid), uid, 1, 0, kind, 0, 10, 0, 0,
               work=w, managed=kind=='prep')


def simulate(w, dt=.125, cap=100, seconds=30):
    e = engine(cap)
    j = staged(w)
    e.add(j)
    for i in range(round(seconds/dt)):
        _, done = e.advance(i*dt, dt)
        if done:
            break
    return e, j


class PipelineTests(unittest.TestCase):
    def test_all_partitions_match_independent_hand_calculation(self):
        # 5 layers: KV=2 MB/layer, act=1 MB, GPU=2 work/layer, rates=1.
        for p, expected in enumerate((10, 9, 8, 7, 9, 11)):
            w = LayerPipeline(5, 2, PROFILE, p)
            e, j = simulate(w)
            self.assertAlmostEqual(j.finished_t, expected)
            self.assertAlmostEqual(w.actual_mb(), 10)
            self.assertAlmostEqual(j.link_done, p+2*(5-p))
            self.assertAlmostEqual(j.gpu_done, 2*p)
            self.assertAlmostEqual(pipeline_cost(5, 2, PROFILE, p, 1, 1), expected)
            self.assertEqual(e.memory.stats['violations'], 0)

    def test_no_gpu_before_activation_arrival(self):
        w = LayerPipeline(5, 2, PROFILE, 5)
        e = engine(); j = staged(w); e.add(j)
        e.advance(0, .5)
        self.assertEqual(j.gpu_done, 0)
        e.advance(.5, .5)
        self.assertEqual(j.gpu_done, 0)
        e.advance(1, .5)
        self.assertEqual(j.gpu_done, .5)

    def test_temporary_buffers_not_confused_with_output_kv(self):
        e, j = simulate(LayerPipeline(5, 2, PROFILE, 5))
        self.assertEqual(j.link_done, 5)
        self.assertEqual(j.gpu_done, 10)
        self.assertEqual(j.resident_mb, 10)  # NOT link + gpu*c = 15
        self.assertGreater(e.memory.stats['peak_actual_target_mb'], 10)
        self.assertEqual(e.memory.entries[j.key].reserved, 15)

    def test_same_memory_admission_and_cancellation(self):
        e = engine(cap=14)
        j = staged(LayerPipeline(5, 2, PROFILE, 5)); e.add(j)
        e.advance(0, 3)
        self.assertFalse(j.admitted)
        self.assertEqual(j.link_done+j.gpu_done, 0)
        e.cancel(j.key)
        self.assertFalse(e.memory.entries)

    def test_partial_cancellation_keeps_resource_ledger(self):
        e = engine(); j = staged(LayerPipeline(5, 2, PROFILE, 5)); e.add(j)
        e.advance(0, 2.5)
        sent, gpu = j.link_done, j.gpu_done
        e.cancel(j.key); e.advance(2.5, 1)
        self.assertEqual(sum(r['sent_mb'] for r in e.ledger), sent)
        self.assertEqual(sum(r['gpu_tokens'] for r in e.ledger), gpu)
        self.assertFalse(e.memory.entries)

    def test_competes_with_ordinary_recovery_on_both_resources(self):
        e = engine()
        a = staged(LayerPipeline(5, 2, PROFILE, 3))
        b = Job(('ordinary', 1), 1, 1, 0, 'recovery', 0, 10, 3, 3,
                memory_required_mb=6)
        e.add(a); e.add(b)
        for i in range(30):
            _, done = e.advance(i, 1)
            for j in done:
                e.memory.release(j.key)
        self.assertFalse(e.jobs)
        self.assertAlmostEqual(a.gpu_done+b.gpu_done, 9)
        self.assertAlmostEqual(a.link_done+b.link_done, 10)
        for r in e.ledger:
            self.assertLessEqual(r['gpu_tokens'], r['gpu_capacity']+1e-7)
            self.assertLessEqual(r['sent_mb'], r['link_capacity']+1e-7)

    def test_event_time_not_dependent_on_control_partition(self):
        times = [simulate(LayerPipeline(5, 2, PROFILE, 3), dt=dt)[1].finished_t
                 for dt in (1., .125, .0625)]
        self.assertEqual(times, [7, 7, 7])

    def test_zero_gpu_selects_direct_copy(self):
        p = EdgeFlowApprox(PROFILE)
        u = User(0, 0, 0); u.tokens = 5
        d = p.plan_handover(u, engine().servers[0], CostParams(kv_mb_per_token=2), 0, 1, False, None, 0)
        self.assertEqual(d.work.partition, 0)

    def test_large_activation_not_forced_to_half(self):
        profile = EdgeProfile(5, 2.5, 2, 'retained-source-activations', 'large-activation')
        times = [pipeline_cost(5, 2, profile, p, 1, 1) for p in range(6)]
        self.assertEqual(min(range(6), key=times.__getitem__), 0)

    def test_partition_respects_transient_memory(self):
        p = EdgeFlowApprox(PROFILE)
        u = User(0, 0, 0); u.tokens = 5
        d = p.plan_handover(u, engine(cap=10).servers[0], CostParams(kv_mb_per_token=2), 1, 1, False, None, 0)
        self.assertEqual(d.work.partition, 0)

    def test_explicit_profile_validation(self):
        for args in ((0, .5, 1, 'retained-source-activations', 'x'),
                     (5, float('nan'), 1, 'retained-source-activations', 'x'),
                     (5, .5, 0, 'retained-source-activations', 'x'),
                     (5, .5, 1, 'free-source', 'x')):
            with self.assertRaises(ValueError):
                EdgeProfile(*args)


class CacheTests(unittest.TestCase):
    def test_evicted_bytes_are_retransmitted_not_free(self):
        w = LayerCache(2, 4, 0); w.allocate([2, 2], 0)
        e = engine(); j = staged(w, kind='prep'); e.add(j)
        e.advance(0, 4)
        self.assertEqual(j.link_done, 4)
        w.allocate([2, 0], 4)
        e.memory.shrink(j, 2, w.actual_mb()); w.sync(j)
        self.assertEqual(w.actual_mb(), 2)
        w.freeze(); w.sync(j); j.kind = 'recovery'
        _, done = e.advance(4, 2)
        self.assertEqual(done, [j])
        self.assertEqual(j.link_done, 6)
        self.assertEqual(w.reload_mb, 2)
        self.assertEqual(w.actual_mb(), 4)

    def test_free_purge_requires_current_backing(self):
        w = LayerCache(1, 2, 0); w.allocate([2], 0); w.consume(0, 2, 0, 2)
        w.backing_current = False
        with self.assertRaises(AssertionError):
            w.allocate([0], 2)

    def test_low_layer_is_fetched_first(self):
        w = LayerCache(2, 4, 0); w.allocate([2, 2], 0)
        w.consume(0, 1, 0, 1)
        self.assertEqual(w.cached, [1, 0])

    def test_partial_quota_does_not_fake_completion(self):
        w = LayerCache(2, 4, 0); w.allocate([2, 0], 0)
        e = engine(cap=2); j = staged(w, kind='prep'); e.add(j)
        e.advance(0, 5)
        self.assertEqual(w.cached, [2, 0])
        self.assertEqual(j.link_remaining, 2)
        self.assertEqual(j.ready_link(), 0)
        self.assertEqual(j.resident_mb, 2)

    def test_new_suffix_only_becomes_new_work_after_growth(self):
        w = LayerCache(2, 4, 0); w.allocate([2, 2], 0)
        e = engine(); j = staged(w, kind='prep'); e.add(j); e.advance(0, 4)
        self.assertEqual(j.link_done, 4)
        w.grow(6); w.allocate([3, 3], 4); w.sync(j)
        e.advance(4, 2)
        self.assertEqual(j.link_done, 6)
        self.assertEqual(w.cached, [3, 3])

    def test_full_restoration_waits_under_oversize_capacity(self):
        w = LayerCache(2, 4, 0); w.freeze()
        e = engine(cap=3); j = staged(w); e.add(j); e.advance(0, 10)
        self.assertFalse(j.admitted)
        self.assertIsNone(j.finished_t)
        self.assertEqual(j.link_done, 0)


class SymphonyPolicyTests(unittest.TestCase):
    def setUp(self):
        self.e = engine(cap=6, bw=10)
        self.p = SymphonyInspired(layers=2)
        self.p.bind_execution(self.e, SimpleNamespace(), CostParams(kv_mb_per_token=1))

    def add_prefetch(self, uid, last_use=0):
        w = LayerCache(2, 4, last_use)
        j = staged(w, uid, 'prep', ('advisory', uid, 1, uid))
        self.e.add(j); self.p.preps[uid] = j.key; self.p.works.append(w)
        return j

    def test_layers_shared_across_advisories(self):
        a, b = self.add_prefetch(0), self.add_prefetch(1)
        self.p.prepare_resources(0)
        self.e.advance(0, 1)
        self.assertEqual(a.work.limits, [2, 2])
        self.assertEqual(b.work.limits, [2, 0])
        self.assertEqual(self.e.memory.total(0), 6)

    def test_active_recovery_reclaims_late_layer_then_lru(self):
        a, b = self.add_prefetch(0), self.add_prefetch(1)
        self.p.prepare_resources(0); self.e.advance(0, 1)
        r = staged(LayerCache(2, 4, 1), 2); r.work.freeze(); r.work.sync(r)
        self.e.add(r)
        self.p.prepare_resources(1); self.e.advance(1, 1)
        self.assertIsNotNone(r.finished_t)
        self.assertGreater(a.work.discarded_mb+b.work.discarded_mb, 0)
        self.assertLessEqual(self.e.memory.total(0), 6)
        first = next(ev for ev in a.work.events if ev['event']=='cache-purge')
        self.assertEqual(first['layer'], 1)

    def test_cooperative_pre_admission_does_not_double_count_deferral(self):
        for uid in (0, 1):
            w = LayerCache(2, 4, 0); w.freeze(); self.e.add(staged(w, uid))
        self.p.prepare_resources(0)
        self.e.advance(0, .125)
        self.assertEqual(self.e.memory.stats['defer_attempts'], 1)

    def test_invalidation_cancels_bytes_and_releases_reservation(self):
        j = self.add_prefetch(0)
        self.p.prepare_resources(0); self.e.advance(0, 1)
        self.e.servers[1] = Server(1, 200, 0, 100, 1, 1, 6, 1)
        u = User(0, 200, 0); u.session = 1; u.server = 1
        self.p.before_step([u], {}, 1, 1, Metrics())
        self.assertNotIn(j.key, self.e.jobs)
        self.assertNotIn(j.key, self.e.memory.entries)
        self.assertEqual(self.p.execution_summary()['symphony_invalidations'], 1)

    def test_arrival_promotes_even_when_hint_disappears_before_server_field_updates(self):
        j = self.add_prefetch(0)
        self.p.prepare_resources(0); self.e.advance(0, 1)
        self.e.servers[1] = Server(1, 200, 0, 100, 1, 1, 6, 1)
        u = User(0, 0, 0); u.session = 1; u.server = 1; u.tokens = 4
        self.p.before_step([u], {}, 1, 1, Metrics())
        self.assertIn(j.key, self.e.jobs)

    def test_no_prediction_no_prefetch(self):
        u = User(0, 0, 0); u.server = 1
        self.p.on_step(0, 1, [u], self.e.servers, CostParams(), {}, {}, Metrics())
        self.assertFalse(self.e.jobs)

    def test_session_reset_cannot_reuse_old_state(self):
        j = self.add_prefetch(0)
        self.p.prepare_resources(0); self.e.advance(0, 1)
        u = User(0, 0, 0); u.session = 2; u.server = 0
        self.p.before_step([u], {}, 1, 1, Metrics())
        self.assertNotIn(j.key, self.e.jobs)

    def test_promotion_retains_cache_and_pays_only_remainder(self):
        j = self.add_prefetch(0)
        self.p.prepare_resources(0); self.e.advance(0, .125)
        u = User(0, 0, 0); u.tokens = 4; u.session = 1
        d = self.p.plan_handover(u, self.e.servers[0], CostParams(), 1, 1, False, None, .125)
        self.assertIs(d.work, j.work)
        self.assertEqual(d.preparation_key, j.key)
        self.assertTrue(d.used_prep)
        self.assertAlmostEqual(d.work.actual_mb(), 1.25)


if __name__ == '__main__':
    unittest.main()
