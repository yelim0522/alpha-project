"""Restricted literature-inspired migrations on the common resource engine.

EdgeFlow: fixed destination, homogeneous layers; explicit retained activations
for hybrid profiles, or dominance-pruned direct KV with no retained activations.
SYMPHONY-inspired: remote-source-backed advisory KV cache, layer-priority purge
and paid re-fetch. Full KV restoration precedes service (NO layerwise decode
overlap, local host tier, distributed load balancing or vLLM reproduction).

All sizes are simulator model MB; GPU work is prefill-equivalent tokens.
Hybrid projection cost must be explicit: the smoke profile is NOT calibrated.
Unknown projection cost is allowed only for the dominance-pruned direct path.
"""
from dataclasses import dataclass
import math
from typing import Optional

from environment import nearest_server
from policies import Decision, Policy
from unified_resources import Job, EPS


def nonnegative(*values):
    if any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError('finite nonnegative values required')


@dataclass(frozen=True)
class EdgeProfile:
    layers: int
    activation_to_kv: float
    projection_work_ratio: Optional[float]  # None is UNKNOWN, never zero-cost GPU
    activation_source: str       # explicit source storage / candidate contract
    label: str

    def __post_init__(self):
        if type(self.layers) is not int or self.layers < 1:
            raise ValueError('positive integer layer count required')
        nonnegative(self.activation_to_kv)
        if self.activation_to_kv == 0 or not self.label:
            raise ValueError('activation and projection costs must be positive')
        if self.activation_source == 'not-retained-dominated':
            # One homogeneous shared link: p>0 sends at least as much as p=0
            # and cannot use negative compute. No timing calibration is needed.
            if self.activation_to_kv < 1 or self.projection_work_ratio is not None:
                raise ValueError('no-retention profile requires dominance and unknown projection cost')
        elif self.activation_source == 'retained-source-activations':
            if self.projection_work_ratio is None:
                raise ValueError('retained hybrid path requires explicit projection cost')
            nonnegative(self.projection_work_ratio)
            if self.projection_work_ratio == 0:
                raise ValueError('projection cost must be positive')
        else:
            raise ValueError('explicit activation source contract required')

    def partitions(self):
        return range(1 if self.activation_source == 'not-retained-dominated' else self.layers+1)


class LayerPipeline:
    """Independent link/GPU streams with per-layer activation dependencies."""
    def __init__(self, tokens, kv_per_token, profile, partition):
        nonnegative(tokens, kv_per_token)
        if type(partition) is not int or not 0 <= partition <= profile.layers:
            raise ValueError('invalid layer partition')
        if partition not in profile.partitions():
            raise ValueError('activation partition unavailable under source retention contract')
        self.profile, self.partition = profile, partition
        self.kv_mb = tokens*kv_per_token
        self.events = []
        self.layers = []
        for i in range(profile.layers):
            act = i < partition
            kv = self.kv_mb/profile.layers
            gpu = tokens*profile.projection_work_ratio/profile.layers if act else 0.
            self.layers.append(dict(layer=i, act=act, kv=kv,
                size=kv*profile.activation_to_kv if act else kv,
                received=0., gpu=gpu, remaining=gpu, output=0.,
                released=not act, started=False, ready_logged=False))

    def memory_floor(self):
        # Conservative reservation includes final KV AND all activation buffers.
        return self.kv_mb + sum(x['size'] for x in self.layers if x['act'])

    def actual_mb(self):
        return sum((x['received'] if not x['act'] else
                    x['output']+(0. if x['released'] else x['received'])) for x in self.layers)

    def gpu_layer(self):
        for x in self.layers:
            if x['act'] and x['remaining'] > EPS:
                return x if x['received'] >= x['size']-EPS else None
        return None

    def link_layer(self):
        return next((x for x in self.layers if x['size']-x['received'] > EPS), None)

    def ready_gpu(self):
        x = self.gpu_layer()
        return x['remaining'] if x else 0.

    def ready_link(self):
        x = self.link_layer()
        return x['size']-x['received'] if x else 0.

    def consume(self, gpu, link, now, end):
        # Select BOTH before updating either: incoming data is not usable early.
        g, l = self.gpu_layer(), self.link_layer()
        if gpu > EPS:
            if g is None or gpu > g['remaining']+1e-7:
                raise AssertionError('projection before activation arrival')
            if not g['started']:
                self.events.append(dict(event='projection-start', layer=g['layer'], t=now))
                g['started'] = True
            g['remaining'] = max(0., g['remaining']-gpu)
            g['output'] = g['kv']*(1-g['remaining']/g['gpu'])
        if link > EPS:
            if l is None or link > l['size']-l['received']+1e-7:
                raise AssertionError('invalid layer transmission')
            l['received'] = min(l['size'], l['received']+link)

    def settle(self, now):
        for x in self.layers:
            if x['size']-x['received'] <= EPS:
                x['received'] = x['size']
                if x['act'] and not x['ready_logged']:
                    self.events.append(dict(event='activation-ready', layer=x['layer'], t=now))
                    x['ready_logged'] = True
            if x['act'] and x['remaining'] <= EPS and x['received'] >= x['size']-EPS:
                x['remaining'], x['output'] = 0., x['kv']
                if not x['released']:
                    x['released'] = True
                    self.events.append(dict(event='projection-finish-buffer-free', layer=x['layer'], t=now))

    def sync(self, job):
        job.gpu_remaining = sum(x['remaining'] for x in self.layers)
        job.link_remaining = sum(max(0., x['size']-x['received']) for x in self.layers)
        job.memory_required_mb = self.memory_floor()


def pipeline_cost(tokens, c, profile, p, gpu_rate, bandwidth):
    """Homogeneous Fig.4 recurrence, not the aggregate no-startup lower bound."""
    if type(p) is not int or p not in profile.partitions():
        raise ValueError('partition unavailable under cost/source contract')
    kv = tokens*c/profile.layers
    if tokens == 0:
        return 0.
    if bandwidth <= 0 or (p and gpu_rate <= 0):
        return math.inf
    a = kv*profile.activation_to_kv/bandwidth
    g = tokens*profile.projection_work_ratio/profile.layers/gpu_rate if p else 0.
    finish = 0.
    for layer in range(p):
        finish = max((layer+1)*a, finish)+g
    return max(finish, p*a+(profile.layers-p)*kv/bandwidth)


class EdgeFlowApprox(Policy):
    name = 'edgeflow-fixed-target-approx-v1'

    def __init__(self, profile):
        self.profile = profile
        self.reset()

    def reset(self):
        self.records, self.works = [], []

    def bind_execution(self, engine, cfg, params):
        if engine.memory is None:
            raise ValueError('external policies require common migration-reserved memory')

    def plan_handover(self, user, dst, params, v_share, bw_share, is_pingpong, predicted, t):
        c = params.kv_mb_per_token
        candidates = []
        for p in self.profile.partitions():
            w = LayerPipeline(user.tokens, c, self.profile, p)
            if w.memory_floor() <= dst.vram_budget_mb+EPS:
                candidates.append((pipeline_cost(user.tokens, c, self.profile, p, v_share, bw_share), p))
        # Oversize final KV is queued/censored by the SAME common memory rule.
        cost, p = min(candidates) if candidates else (math.inf, 0)
        w = LayerPipeline(user.tokens, c, self.profile, p)
        self.works.append(w)
        self.records.append(dict(event='partition', uid=user.id, session=user.session, t=t,
            partition=p, layers=self.profile.layers, kv_mb=w.kv_mb,
            predicted_s=cost if math.isfinite(cost) else None,
            source_activation_mb=sum(x['size'] for x in w.layers if x['act']),
            reservation_mb=w.memory_floor(), profile=self.profile.label,
            activation_source=self.profile.activation_source))
        return Decision(0., 0., 0., 'migrate', False, work=w)

    def execution_summary(self):
        return dict(edgeflow_migrations=len(self.records),
            edgeflow_activation_layers=sum(r['partition'] for r in self.records),
            edgeflow_retained_source_activation_mb_total=sum(r['source_activation_mb'] for r in self.records))

    def execution_events(self):
        return [dict(r, pipeline_events=w.events) for r, w in zip(self.records, self.works)]


class LayerCache:
    """Source-backed layer cache. Every first fetch/reload pays the same link.

    Immutable prefix bytes remain at the original serving source; generated
    suffix bytes become visible only next control tick. No free target-host
    replica is assumed. Disposable prefetch may occupy a subset of layers.
    Actual handover requires full restoration, matching the common SIT gate.
    """
    def __init__(self, layers, kv_mb, last_use):
        if type(layers) is not int or layers < 1:
            raise ValueError('positive integer layer count required')
        nonnegative(kv_mb, last_use)
        self.sizes = [kv_mb/layers]*layers
        self.cached = [0.]*layers
        self.limits = [0.]*layers
        self.debt = [0.]*layers
        self.backing_current = True
        self.last_use = last_use
        self.frozen = False
        self.events = []
        self.downloaded_mb = self.reload_mb = self.discarded_mb = 0.

    def grow(self, kv_mb):
        nonnegative(kv_mb)
        if self.frozen or kv_mb+1e-7 < sum(self.sizes):
            raise ValueError('cannot mutate frozen/decreasing source context')
        self.sizes = [kv_mb/len(self.sizes)]*len(self.sizes)

    def freeze(self):
        self.frozen = True
        self.limits = self.sizes.copy()

    def allocate(self, limits, now):
        if self.frozen or len(limits) != len(self.sizes):
            raise ValueError('only advisory-cache quota can change')
        for i, cap in enumerate(limits):
            nonnegative(cap)
            if cap > self.sizes[i]+1e-7:
                raise ValueError('quota exceeds layer size')
            lost = max(0., self.cached[i]-cap)
            if lost > EPS:
                if not self.backing_current:
                    raise AssertionError('purge without current source copy')
                self.cached[i] -= lost
                self.debt[i] += lost
                self.discarded_mb += lost
                self.events.append(dict(event='cache-purge', layer=i, t=now, mb=lost))
        self.limits = list(limits)

    def memory_floor(self):
        return sum(self.limits)

    def actual_mb(self):
        return sum(self.cached)

    def ready_gpu(self):
        return 0.

    def link_layer(self):
        return next((i for i in range(len(self.sizes)) if self.limits[i]-self.cached[i] > EPS), None)

    def ready_link(self):
        i = self.link_layer()
        return self.limits[i]-self.cached[i] if i is not None else 0.

    def consume(self, gpu, link, now, end):
        if gpu > EPS:
            raise AssertionError('KV cache copy must not perform unmodelled GPU work')
        if link > EPS:
            i = self.link_layer()
            if i is None or link > self.limits[i]-self.cached[i]+1e-7:
                raise AssertionError('unreserved cache fetch')
            if not self.backing_current:
                raise AssertionError('fetch from invalid source copy')
            reloaded = min(link, self.debt[i])
            self.debt[i] -= reloaded
            self.reload_mb += reloaded
            self.downloaded_mb += link
            self.cached[i] += link
            if reloaded > EPS:
                self.events.append(dict(event='cache-reload', layer=i, t=end, mb=reloaded))

    def settle(self, now):
        for i in range(len(self.sizes)):
            if abs(self.cached[i]-self.limits[i]) <= EPS:
                self.cached[i] = self.limits[i]

    def sync(self, job):
        job.gpu_remaining = 0.
        job.link_remaining = sum(max(0., s-x) for s, x in zip(self.sizes, self.cached))
        job.memory_required_mb = self.memory_floor()


class SymphonyInspired(Policy):
    name = 'symphony-remote-backed-inspired-v1'

    def __init__(self, layers=8, hint_horizon=5.):
        if type(layers) is not int or layers < 1:
            raise ValueError('positive integer layer count required')
        nonnegative(hint_horizon)
        self.layers, self.hint_horizon = layers, hint_horizon
        self.reset()

    def reset(self):
        self.preps, self.records, self.works = {}, [], []
        self.sequence = 0

    def bind_execution(self, engine, cfg, params):
        if engine.memory is None:
            raise ValueError('SYMPHONY-inspired requires common migration memory')
        self.engine, self.c = engine, params.kv_mb_per_token

    def _drop(self, uid, t, metrics, reason):
        key = self.preps.pop(uid)
        job = self.engine.cancel(key)
        if job is not None:
            metrics.wasted_mb += job.work.actual_mb()
            self.records.append(dict(event='advisory-invalidated', uid=uid, t=t, reason=reason))

    def before_step(self, users, predictions, t, dt, metrics):
        by_id = {u.id: u for u in users}
        for uid, key in list(self.preps.items()):
            u, j = by_id[uid], self.engine.jobs.get(key)
            pred = predictions.get(uid)
            observed_target = nearest_server(u, list(self.engine.servers.values())).id
            if j is None:
                del self.preps[uid]
            elif u.session != j.session:
                self._drop(uid, t, metrics, 'session-reset')
            elif ((observed_target != u.server and observed_target != j.target) or
                  (observed_target != j.target and
                   (pred is None or pred.target != j.target or pred.t_ho <= t))):
                self._drop(uid, t, metrics, 'missing-or-changed-hint')
            else:
                j.work.grow(u.tokens*self.c)
                j.work.sync(j)

    def on_step(self, t, dt, users, servers, params, predictions, loads, metrics):
        for u in users:
            pred = predictions.get(u.id)
            if (u.id in self.preps or pred is None or pred.target == u.server
                    or not 0 < pred.t_ho-t <= self.hint_horizon+dt):
                continue
            self.sequence += 1
            key = ('advisory', u.id, u.session, self.sequence)
            w = LayerCache(self.layers, u.tokens*self.c, t)
            j = Job(key, u.id, u.session, pred.target, 'prep', t, pred.t_ho,
                    0., 0., work=w, managed=True)
            self.engine.add(j)
            self.preps[u.id] = key
            self.works.append(w)
            self.records.append(dict(event='advisory-start', uid=u.id, t=t, target=pred.target))

    def plan_handover(self, user, dst, params, v_share, bw_share, is_pingpong, predicted, t):
        key = self.preps.pop(user.id, None)
        j = self.engine.jobs.get(key)
        if j is not None and j.target != dst.id:
            raise AssertionError('wrong-target advisory survived invalidation')
        if j is None:
            w = LayerCache(self.layers, user.tokens*self.c, t)
            self.works.append(w)
        else:
            w = j.work
        w.freeze()
        self.records.append(dict(event='cache-handover', uid=user.id, t=t,
                                  retained_mb=w.actual_mb(), kv_mb=sum(w.sizes)))
        return Decision(0., 0., 0., 'migrate', w.actual_mb() > EPS,
                        work=w, preparation_key=key)

    def _apply_quota(self, j, limits, t):
        j.work.allocate(limits, t)
        m = self.engine.memory
        old = m.entries.get(j.key)
        if old is not None:
            m.shrink(j, min(old.reserved, sum(limits)), j.work.actual_mb())
        j.work.sync(j)

    def prepare_resources(self, t):
        e, m = self.engine, self.engine.memory
        preps = [j for j in e.jobs.values() if j.managed and j.background]
        active = sorted((j for j in e.jobs.values() if not j.background),
                        key=lambda j: (j.key not in m.entries, j.release, j.user_id, j.key))
        # Reclaim only disposable advisory caches, never an active recovery.
        # Later layers first, then least recently used advisory/session.
        for j in active:
            if j.memory_required_mb > m.budgets[j.target]+EPS:
                continue
            old = m.entries.get(j.key)
            extra = max(0., j.memory_required_mb-(old.reserved if old else 0.))
            candidates = sorted(((i, p.work.last_use, p.user_id, p)
                for p in preps if p.target == j.target for i in range(self.layers)
                if p.work.limits[i] > EPS), key=lambda x: (-x[0], x[1], x[2]))
            for i, _, _, p in candidates:
                if m.total(j.target)+extra <= m.budgets[j.target]+EPS:
                    break
                limits = p.work.limits.copy()
                limits[i] = 0.
                self._apply_quota(p, limits, t)
            # Common advance() records the single service-gate deferral. Do not
            # double-count a failed cooperative pre-admission in this tick.
            m.admit([j], t, record_deferral=False)
        # Opportunistic space is shared by layer, not monopolized by a session.
        for sid, budget in m.budgets.items():
            ps = sorted((p for p in preps if p.target == sid),
                        key=lambda p: (-p.work.last_use, p.user_id))
            own = {p.key for p in ps}
            free = max(0., budget-sum(r.reserved for k, r in m.entries.items()
                                     if r.target == sid and k not in own))
            quotas = {p.key: [0.]*self.layers for p in ps}
            for i in range(self.layers):
                for p in ps:
                    size = p.work.sizes[i]
                    if size <= free+EPS:
                        quotas[p.key][i] = size
                        free = max(0., free-size)
            # All releases precede subsequent common admissions.
            for p in ps:
                self._apply_quota(p, quotas[p.key], t)

    def execution_summary(self):
        return dict(symphony_advisories=sum(r['event']=='advisory-start' for r in self.records),
            symphony_invalidations=sum(r['event']=='advisory-invalidated' for r in self.records),
            symphony_purged_mb=sum(w.discarded_mb for w in self.works),
            symphony_reloaded_mb=sum(w.reload_mb for w in self.works),
            symphony_fetched_mb=sum(w.downloaded_mb for w in self.works))

    def execution_events(self):
        return dict(policy=self.records, caches=[dict(events=w.events, downloaded_mb=w.downloaded_mb,
                    reloaded_mb=w.reload_mb, purged_mb=w.discarded_mb) for w in self.works])
