"""Frozen analytical sizes + inherited simulation costs, NOT GPU calibration.

Main comparison: BF16 uncompressed KV, fixed handoff target, no retained
layer inputs. All supported GQA shapes make activation transfer dominated by
direct KV under the current homogeneous single-link pipeline. Projection
latency is unknown/unused, not zero. Synthetic hybrid fixtures stay separate.
"""
from dataclasses import asdict, dataclass
import math

from environment import MODEL_PRESETS
from external_policies import EdgeProfile, EdgeFlowApprox, SymphonyInspired

VERSION = 'external-model-costs-v1'
POLICIES = ('reactive', 'edgeflow-approx', 'pallas', 'symphony-inspired', 'full')


@dataclass(frozen=True)
class ModelShape:
    model: str
    title: str
    layers: int
    hidden: int
    kv_heads: int
    head_dim: int
    source: str
    element_bytes: int = 2  # experiment assumption: BF16 for BOTH KV and input

    @property
    def kv_bytes_per_token(self):
        return 2*self.layers*self.kv_heads*self.head_dim*self.element_bytes

    @property
    def activation_bytes_per_token(self):
        # Hypothetical input to K/V projections for EVERY layer, not just last.
        return self.layers*self.hidden*self.element_bytes

    @property
    def activation_to_kv(self):
        return self.activation_bytes_per_token/self.kv_bytes_per_token

    def edge_profile(self):
        return EdgeProfile(self.layers, self.activation_to_kv, None,
                           'not-retained-dominated', VERSION+'-'+self.model)


SHAPES = {
    'qwen32b': ModelShape('qwen32b', 'Qwen3-32B', 64, 5120, 8, 128,
        'https://huggingface.co/Qwen/Qwen3-32B/raw/main/config.json'),
    'qwen14b': ModelShape('qwen14b', 'Qwen3-14B', 40, 5120, 8, 128,
        'https://huggingface.co/Qwen/Qwen3-14B/raw/main/config.json'),
    'llama8b': ModelShape('llama8b', 'Llama-3-8B architecture', 32, 4096, 8, 128,
        'https://arxiv.org/html/2407.21783v3#S3.T3'),
}

# Explicit snapshots: changing old presets must NOT silently retune new results.
FROZEN_COSTS = {
    'qwen32b': dict(kv_kib=256., prefill_speed=1970., decode_rate=15., itl_ms=67.,
                   t0_reactive=.075, t0_proactive=.32),
    'qwen14b': dict(kv_kib=160., prefill_speed=4700., decode_rate=22., itl_ms=45.5,
                   t0_reactive=.075, t0_proactive=.236),
    'llama8b': dict(kv_kib=128., prefill_speed=7600., decode_rate=40., itl_ms=25.,
                   t0_reactive=.06, t0_proactive=.154),
}


def model_manifest(model='qwen32b'):
    if model not in SHAPES:
        raise ValueError('unsupported model: '+model)
    shape, costs = SHAPES[model], FROZEN_COSTS[model]
    if MODEL_PRESETS[model] != costs:
        raise ValueError('legacy preset changed: review and version the cost contract')
    if costs['kv_kib']*1024 != shape.kv_bytes_per_token:
        raise ValueError('architecture and legacy KV size disagree')
    return dict(version=VERSION, architecture=asdict(shape), checked_on='2026-10-13',
        kv_bytes_per_token=shape.kv_bytes_per_token,
        activation_bytes_per_token=shape.activation_bytes_per_token,
        kv_model_mb_per_token=shape.kv_bytes_per_token/2**20,
        hypothetical_activation_model_mb_per_token=shape.activation_bytes_per_token/2**20,
        activation_to_kv=shape.activation_to_kv,
        edgeflow_profile=asdict(shape.edge_profile()),
        edgeflow_selected_partition=0,
        edgeflow_partition_reason='activation/KV >= 1: direct copy dominates on shared homogeneous link',
        projection_latency_calibrated=False, projection_work_ratio=None,
        projection_status='unknown; unnecessary for the analytically selected p=0 path',
        legacy_simulation_costs=dict(costs),
        timing_provenance='inherited Pallas-number fits; llama8b extrapolated; NOT device measurements',
        units=dict(storage='legacy model MB = bytes/2**20 for tensor sizes',
                   link='legacy model MB/s = nominal backhaul_mbps/8; NOT exact SI Mbps conversion',
                   gpu='prefill-equivalent tokens; per-job rate capped at prefill_speed'),
        source_contract=dict(kv='original serving KV retained until successful handoff or cancellation',
            intermediate='no extra per-layer inputs retained; no activation reconstruction scheduled',
            extra_activation_storage_mb=0,
            source_capacity='resident source KV/weights excluded from destination migration workspace',
            source_failure='not modeled; source must remain reachable during migration',
            symphony='existing remote source KV; every first fetch and reload charged to common ingress',
            resume='all destination KV required; no layerwise inference/read overlap'),
        experiment_scope='mechanism comparison, not original systems or measured hardware reproduction')


def validate_main_config(cfg):
    manifest = model_manifest(cfg.model)
    expected = dict(FROZEN_COSTS[cfg.model],
        kv_mb_per_token=manifest['kv_model_mb_per_token'],
        raw_kv_mb_per_token=manifest['kv_model_mb_per_token'], kv_compression_ratio=1.)
    for key, value in expected.items():
        actual = getattr(cfg, key, None)
        if actual is None or not math.isfinite(actual) or not math.isclose(actual, value, rel_tol=1e-12):
            raise ValueError('cost profile mismatch: '+key)
    for key, value in dict(resource_engine='unified-v3', conversation_clock='closed-loop',
                           memory_mode='migration-reserved', unified_activation='common',
                           unified_gpu_order='fcfs', unified_recovery_priority=False).items():
        if getattr(cfg, key, None) != value:
            raise ValueError('common execution contract mismatch: '+key)
    if (not math.isfinite(cfg.backhaul_mbps) or cfg.backhaul_mbps <= 0
            or not math.isfinite(cfg.backhaul_bw)
            or not math.isclose(cfg.backhaul_bw, cfg.backhaul_mbps/8, rel_tol=1e-12)):
        raise ValueError('invalid or changed legacy bandwidth convention')
    if not math.isfinite(cfg.vram_mb) or cfg.vram_mb < 0:
        raise ValueError('invalid destination migration workspace')
    if (not math.isfinite(cfg.prefill_parallel) or cfg.prefill_parallel < 1
            or cfg.prefill_parallel != int(cfg.prefill_parallel)):
        raise ValueError('positive integer GPU parallelism required')
    return dict(manifest, execution=dict(vram_model_mb=cfg.vram_mb,
        backhaul_model_mb_s=cfg.backhaul_bw, nominal_backhaul_mbps=cfg.backhaul_mbps,
        prefill_parallel=cfg.prefill_parallel,
        aggregate_gpu_tokens_s=cfg.prefill_speed*cfg.prefill_parallel,
        common_activation_s=cfg.t0_reactive, symphony_hint_horizon_s=5.))


def make_policy(name, cfg):
    """Main-profile factory. Call AFTER finalizing cfg, before constructing run.

    Does not pick users/seeds/horizon or execute a simulation. Main driver must
    save validate_main_config(cfg) and source hashes with each paired run.
    """
    from coordination_policies import PallasAligned
    from policies import ReactiveHybrid
    from fast_qmac import FastRecoveryFull
    validate_main_config(cfg)
    shape = SHAPES[cfg.model]
    factories = {'reactive': ReactiveHybrid, 'pallas': PallasAligned,
        'full': lambda: FastRecoveryFull(level='memory'),
        'edgeflow-approx': lambda: EdgeFlowApprox(shape.edge_profile()),
        'symphony-inspired': lambda: SymphonyInspired(layers=shape.layers, hint_horizon=5.)}
    if name not in factories:
        raise ValueError('unknown external comparison policy: '+name)
    return factories[name]()
