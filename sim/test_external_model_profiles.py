"""Analytical/profile/unit checks only; no performance experiment."""
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest

from environment import CostParams, Server, User
from external_model_profiles import (SHAPES, FROZEN_COSTS, POLICIES, model_manifest,
                                     validate_main_config, make_policy)
from external_policies import EdgeProfile, LayerPipeline, pipeline_cost
from migration_memory import MigrationMemory
from unified_resources import ResourceEngine, Job


def config(model='qwen32b'):
    c = SHAPES[model].kv_bytes_per_token/2**20
    return SimpleNamespace(model=model, **FROZEN_COSTS[model],
        kv_mb_per_token=c, raw_kv_mb_per_token=c, kv_compression_ratio=1.,
        resource_engine='unified-v3', conversation_clock='closed-loop',
        memory_mode='migration-reserved', unified_activation='common',
        unified_gpu_order='fcfs', unified_recovery_priority=False,
        backhaul_mbps=300., backhaul_bw=37.5, prefill_parallel=4., vram_mb=8192.)


class ModelProfileTests(unittest.TestCase):
    def test_architecture_derived_bytes_not_smoke_half_ratio(self):
        for model, (layers, kv, act, ratio) in dict(qwen32b=(64,256,640,2.5),
                qwen14b=(40,160,400,2.5), llama8b=(32,128,256,2.)).items():
            shape = SHAPES[model]
            self.assertEqual((shape.layers, shape.kv_bytes_per_token/1024,
                              shape.activation_bytes_per_token/1024, shape.activation_to_kv),
                             (layers, kv, act, ratio))

    def test_projection_is_unknown_not_zero(self):
        for model in SHAPES:
            m = model_manifest(model)
            self.assertIsNone(m['projection_work_ratio'])
            self.assertFalse(m['projection_latency_calibrated'])
            self.assertEqual(m['source_contract']['extra_activation_storage_mb'], 0)
            json.dumps(m, allow_nan=False)

    def test_no_retention_cannot_execute_activation_partition(self):
        for shape in SHAPES.values():
            p = shape.edge_profile()
            self.assertEqual(list(p.partitions()), [0])
            with self.assertRaises(ValueError):
                LayerPipeline(4096, shape.kv_bytes_per_token/2**20, p, 1)
            with self.assertRaises(ValueError):
                pipeline_cost(4096, .25, p, 1, 1970, 37.5)

    def test_cannot_claim_dominance_when_activation_smaller(self):
        with self.assertRaises(ValueError):
            replace(SHAPES['qwen32b'].edge_profile(), activation_to_kv=.5)

    def test_unknown_projection_cannot_be_used_by_retained_path(self):
        with self.assertRaises(ValueError):
            replace(SHAPES['qwen32b'].edge_profile(), activation_source='retained-source-activations')
        with self.assertRaises(ValueError):
            replace(SHAPES['qwen32b'].edge_profile(), projection_work_ratio=0.)

    def test_even_free_available_activations_cannot_reduce_link_lower_bound(self):
        for shape in SHAPES.values():
            kv = 4096*shape.kv_bytes_per_token/2**20
            for p in range(shape.layers+1):
                sent = kv*((shape.layers-p)+p*shape.activation_to_kv)/shape.layers
                self.assertGreaterEqual(sent/37.5, kv/37.5)

    def test_retained_pipeline_enumeration_agrees_with_dominance(self):
        # Not calibrated coefficients: deliberately span arbitrary positive
        # compute costs to test the theorem, not to produce performance data.
        for shape in SHAPES.values():
            for ratio in (1e-6, .25, 1., 100.):
                p = EdgeProfile(shape.layers, shape.activation_to_kv, ratio,
                                'retained-source-activations', 'theorem-test-only')
                for gpu, bw in ((1, 1000), (1970, 37.5), (100000, .1)):
                    costs = [pipeline_cost(4096, shape.kv_bytes_per_token/2**20, p, k, gpu, bw)
                             for k in range(shape.layers+1)]
                    self.assertEqual(min(range(len(costs)), key=costs.__getitem__), 0)

    def test_factory_uses_real_layers_and_keeps_existing_full(self):
        for model, shape in SHAPES.items():
            cfg = config(model)
            self.assertEqual(len({type(make_policy(p, cfg)) for p in POLICIES}), 5)
            self.assertEqual(make_policy('edgeflow-approx', cfg).profile.layers, shape.layers)
            self.assertEqual(make_policy('symphony-inspired', cfg).layers, shape.layers)
            from queue_coordinated import QueueCoordinated
            self.assertIsInstance(make_policy('full', cfg), QueueCoordinated)

    def test_cost_or_common_contract_override_rejected(self):
        for key, value in dict(kv_mb_per_token=.125, kv_compression_ratio=.5,
                prefill_speed=1., unified_activation='policy', memory_mode='legacy',
                backhaul_bw=35., prefill_parallel=float('nan')).items():
            cfg = config(); setattr(cfg, key, value)
            with self.assertRaises(ValueError, msg=key):
                make_policy('edgeflow-approx', cfg)

    def test_manifest_keeps_budget_independent_of_model(self):
        for model in SHAPES:
            self.assertEqual(validate_main_config(config(model))['execution']['vram_model_mb'], 8192)

    def test_direct_work_uses_same_link_and_memory_not_unknown_gpu(self):
        cfg = config()
        policy = make_policy('edgeflow-approx', cfg)
        server = Server(0, 0, 0, 100, 1970, 1, 8, 4)
        user = User(0, 0, 0); user.tokens = 4
        work = policy.plan_handover(user, server, CostParams(), 0, 1, False, None, 0).work
        engine = ResourceEngine({0: server}, memory=MigrationMemory({0: server}, .25))
        job = Job(('unit', 0), 0, 0, 0, 'recovery', 0, 10, 0, 0, work=work)
        engine.add(job)
        engine.advance(0, 2)
        self.assertEqual(work.partition, 0)
        self.assertAlmostEqual(job.finished_t, 1)
        self.assertEqual(job.gpu_done, 0)
        self.assertAlmostEqual(job.link_done, 1)
        self.assertAlmostEqual(work.actual_mb(), 1)
        self.assertEqual(work.memory_floor(), 1)
        self.assertEqual(policy.records[0]['source_activation_mb'], 0)
        self.assertEqual(engine.memory.stats['violations'], 0)

    def test_qwen32_hypothetical_full_source_retention_is_not_free_kv(self):
        shape = SHAPES['qwen32b']
        self.assertEqual(4096*shape.activation_bytes_per_token/2**20, 2560)
        self.assertEqual(4096*shape.kv_bytes_per_token/2**20, 1024)


if __name__ == '__main__':
    unittest.main()
