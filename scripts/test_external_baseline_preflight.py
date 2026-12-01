"""Readiness gates and reference-oracle tests, not two missing-policy tests."""
import unittest

from external_baseline_preflight import (AVAILABLE, BLOCKERS, POLICIES,
    make_policy, pipeline_reference, purge_order_reference, tasks)
from environment import Server
from migration_memory import MigrationMemory
from unified_resources import Job, ResourceEngine


class AdapterIdentityTests(unittest.TestCase):
    def test_missing_adapters_never_fall_back(self):
        self.assertEqual(set(POLICIES), set(AVAILABLE) | set(BLOCKERS))
        for name in BLOCKERS:
            with self.assertRaises(NotImplementedError):
                make_policy(name)
        with self.assertRaises(ValueError):
            make_policy('typo')

    def test_accepted_full_not_old_full(self):
        full = make_policy('full')
        self.assertEqual(full.name, 'queue-memory-v1')
        self.assertEqual(full.level, 'memory')

    def test_small_scope_is_paired(self):
        rows = tasks()
        self.assertEqual(len(rows), 12)
        for n in (2, 4):
            for slots in (4, 8):
                selected = [t for t in rows if t['cohort'] == n and t['slots'] == slots]
                configs = [{k: v for k, v in t.items() if k != 'policy'} for t in selected]
                self.assertEqual(configs[0], configs[1])
                self.assertEqual(configs[0], configs[2])


class EdgeFlowReferenceTests(unittest.TestCase):
    def test_pure_kv(self):
        self.assertEqual(pipeline_reference(5, 0, 1, 2, 2)['finish_s'], 10)

    def test_dependency_and_overlap(self):
        r = pipeline_reference(5, 3, 1, 2, 2)
        self.assertEqual(r['finish_s'], 7)
        self.assertEqual([x['projection_start_s'] for x in r['timeline']], [1, 3, 5])
        for x in r['timeline']:
            self.assertGreaterEqual(x['projection_start_s'], x['activation_ready_s'])

    def test_all_activation_includes_startup(self):
        # Aggregate max(total link, total compute)=10 omits the initial 1s.
        self.assertEqual(pipeline_reference(5, 5, 1, 2, 2)['finish_s'], 11)

    def test_enumeration_includes_both_endpoints(self):
        times = [pipeline_reference(5, p, 1, 2, 2)['finish_s'] for p in range(6)]
        self.assertEqual(times, [10, 9, 8, 7, 9, 11])
        self.assertEqual(min(range(6), key=times.__getitem__), 3)

    def test_activation_not_assumed_half_of_kv(self):
        times = [pipeline_reference(3, p, 4, 1, 2)['finish_s'] for p in range(4)]
        self.assertEqual(min(range(4), key=times.__getitem__), 0)

    def test_invalid_inputs(self):
        for args in ((0, 0, 1, 1, 1), (2, 3, 1, 1, 1), (2, 1, -1, 1, 1),
                     (2, 1, float('nan'), 1, 1)):
            with self.assertRaises(ValueError):
                pipeline_reference(*args)

    def test_current_job_is_independent_not_activation_pipeline(self):
        srv = Server(0, 0, 0, 100, 100, 1, 1000, 1)
        engine = ResourceEngine({0: srv})
        j = Job(('reference', 0), 0, 0, 0, 'recovery', 0, 10, 100, 1)
        engine.add(j)
        engine.advance(0, 3)
        self.assertEqual(j.finished_t, 1)
        self.assertEqual(pipeline_reference(1, 1, 1, 1, 2)['finish_s'], 2)
        # This passing test demonstrates a GAP, not an EdgeFlow implementation.


class SymphonyReferenceTests(unittest.TestCase):
    def test_later_layer_then_lru(self):
        blocks = [dict(session=s, layer=l, last_use=t, backing_current=True)
                  for s, l, t in ((1, 0, 1), (2, 1, 5), (3, 1, 2))]
        self.assertEqual([b['session'] for b in purge_order_reference(blocks)], [3, 2, 1])

    def test_free_purge_without_backing_copy_rejected(self):
        with self.assertRaises(ValueError):
            purge_order_reference([dict(session=0, layer=1, last_use=0, backing_current=False)])

    def test_gpu_priority_does_not_implement_cache_purging(self):
        srv = Server(0, 0, 0, 100, 1, 1, 10, 1)
        memory = MigrationMemory({0: srv}, 1)
        engine = ResourceEngine({0: srv}, recovery_priority=True, memory=memory)
        prep = Job(('prep', 0), 0, 0, 0, 'prep', 0, 10, 10, 0,
                   memory_required_mb=10)
        engine.add(prep)
        engine.advance(0, 1)
        recovery = Job(('recovery', 1), 1, 0, 0, 'recovery', 1, 1, 10, 0,
                       memory_required_mb=10)
        engine.add(recovery)
        engine.advance(1, 1)
        self.assertFalse(recovery.admitted)
        self.assertEqual(recovery.gpu_done, 0)
        self.assertIn(prep.key, memory.entries)
        self.assertEqual(memory.stats['violations'], 0)


if __name__ == '__main__':
    unittest.main()
