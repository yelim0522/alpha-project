"""Standalone ctHO joint-optimization audit, NOT a production Policy adapter.

Source: arXiv:2603.28018v1, equations (2)-(3), (7)-(9), (18), (24)-(25).
`paper-v1` uses Eq.18 literally. `causal-reference` is explicitly OUR diagnostic
alternative, optimizing the same common prefix against causal link completion.
Never silently substitute the latter for the published algorithm.

Assumptions: known finite batch of (arrival, context), exclusive constant-rate
link, affine batch-prefill duration, no memory/other-job contention. Literal
Eq.7 includes the common batch barrier even at L=0; no undocumented endpoint or
"early completed user" pruning. These ambiguities prohibit main-suite adoption.
"""
from dataclasses import dataclass
import math

SOURCE = 'https://arxiv.org/html/2603.28018v1'
MODES = ('paper-v1', 'causal-reference')


@dataclass(frozen=True)
class Request:
    uid: int
    arrival_s: float
    context_tokens: float


@dataclass(frozen=True)
class Model:
    link_tokens_s: float
    prefill_s_per_token: float
    prefill_fixed_s: float
    batch_cycle_s: float


def checked(requests, model):
    rs = tuple(sorted(requests, key=lambda r: (r.arrival_s, r.uid)))
    if not rs or len({r.uid for r in rs}) != len(rs):
        raise ValueError('nonempty batch with unique user IDs required')
    if any(type(r.uid) is not int or not math.isfinite(r.arrival_s) or r.arrival_s < 0
           or not math.isfinite(r.context_tokens) or r.context_tokens <= 0 for r in rs):
        raise ValueError('finite nonnegative arrival and positive context required')
    for value, positive in ((model.link_tokens_s, True), (model.prefill_s_per_token, False),
                            (model.prefill_fixed_s, False), (model.batch_cycle_s, True)):
        if not math.isfinite(value) or value < 0 or (positive and value == 0):
            raise ValueError('invalid ctHO model coefficient')
    return rs


def split_work(requests, prefix):
    if not math.isfinite(prefix) or not 0 <= prefix <= max(r.context_tokens for r in requests):
        raise ValueError('prefix outside batch context range')
    return {r.uid: (min(r.context_tokens, prefix), max(0., r.context_tokens-prefix))
            for r in requests}


def batch_finish(requests, model, prefix):
    ratio = requests[-1].arrival_s/model.batch_cycle_s
    # Stabilize a floating representation of an exact cycle boundary, not an
    # arbitrary control-grid advance before the latest actual arrival.
    near = round(ratio)
    cycles = near if math.isclose(ratio, near, rel_tol=0, abs_tol=1e-12) else math.ceil(ratio)
    start = max(requests[-1].arrival_s, cycles*model.batch_cycle_s)
    return start + model.prefill_s_per_token*prefix + model.prefill_fixed_s


def paper_transfer_bound(requests, model, prefix):
    """Literal Eq.18; a bound candidate, NOT assumed achievable."""
    total, bound = 0., 0.
    for r in requests:
        total += max(0., r.context_tokens-prefix)
        bound = max(bound, total/model.link_tokens_s-(r.arrival_s-requests[0].arrival_s))
    return bound


def causal_transfer_finish(requests, model, prefix):
    """Closed recurrence of release-ordered, full-rate transmission.

Eq.24 deadlines are arrival + a common D, hence have arrival order. Zero-work
requests finish at their own arrival and must not move the link clock forward.
"""
    now, finished = 0., {}
    for r in requests:
        work = max(0., r.context_tokens-prefix)
        if work == 0:
            finished[r.uid] = r.arrival_s
        else:
            now = max(now, r.arrival_s)+work/model.link_tokens_s
            finished[r.uid] = now
    return finished


def objective(requests, model, prefix, mode):
    if mode not in MODES:
        raise ValueError('unknown ctHO objective')
    gpu = batch_finish(requests, model, prefix)-requests[0].arrival_s
    if mode == 'paper-v1':
        link = paper_transfer_bound(requests, model, prefix)
    else:
        finish = causal_transfer_finish(requests, model, prefix)
        link = max(finish[r.uid]-r.arrival_s for r in requests)
    return max(gpu, link)


def optimize(requests, model, mode='paper-v1', integer_grid=False):
    """Joint common-prefix search plus implied full-rate EDF link schedule.

Continuous search balances monotone GPU and link terms (80 bisections).
Integer grid is ONLY for tiny independent exhaustive correctness checks.
"""
    rs = checked(requests, model)
    if mode not in MODES:
        raise ValueError('unknown mode')
    upper = max(r.context_tokens for r in rs)
    if integer_grid:
        if any(not float(r.context_tokens).is_integer() for r in rs) or upper > 10000:
            raise ValueError('small integer contexts required for exhaustive prefix grid')
        candidates = list(range(int(upper)+1))
    else:
        def balance(p):
            gpu = batch_finish(rs, model, p)-rs[0].arrival_s
            if mode == 'paper-v1':
                link = paper_transfer_bound(rs, model, p)
            else:
                finish = causal_transfer_finish(rs, model, p)
                link = max(finish[r.uid]-r.arrival_s for r in rs)
            return gpu-link
        lo, hi = 0., upper
        if balance(lo) >= 0:
            candidates = [lo]
        elif balance(hi) <= 0:
            candidates = [hi]
        else:
            for _ in range(80):
                mid = (lo+hi)/2
                if balance(mid) < 0: lo = mid
                else: hi = mid
            candidates = [0., upper, lo, hi]
    prefix = min(candidates, key=lambda p: (objective(rs, model, p, mode), p))
    work = split_work(rs, prefix)
    result = replay(rs, model, prefix)
    return dict(mode=mode, prefix_tokens=prefix,
        predicted_worst_s=objective(rs, model, prefix, mode),
        executed_worst_s=result['worst_s'], executed_mean_s=result['mean_s'],
        batch_finish_s=result['batch_finish_s'], integer_prefix_grid=integer_grid,
        users=[dict(uid=r.uid, arrival_s=r.arrival_s, context_tokens=r.context_tokens,
                    prefill_tokens=work[r.uid][0], transfer_tokens=work[r.uid][1],
                    finish_s=result['finish_s'][r.uid], wait_s=result['wait_s'][r.uid]) for r in rs],
        ledger=result['ledger'], source=SOURCE,
        production_ready=False, memory_constraint_modeled=False,
        scope='standalone known-batch/exclusive-link/affine-prefill audit; not original system reproduction')


def replay(requests, model, prefix):
    """Independent event-based Eq.24-25 execution with real release times.

One job gets full rate. Future arrivals split ledger intervals; no byte can be
sent before release. GPU is a separately declared batch-time model, NOT the
existing shared-GPU executor or a claimed measured Qwen32 throughput.
"""
    rs = checked(requests, model)
    work = split_work(rs, prefix)
    remaining = {r.uid: work[r.uid][1] for r in rs}
    finished = {r.uid: r.arrival_s for r in rs if remaining[r.uid] == 0}
    ledger, now = [], rs[0].arrival_s
    deadline_offset = paper_transfer_bound(rs, model, prefix)
    while len(finished) < len(rs):
        active = [r for r in rs if r.arrival_s <= now and r.uid not in finished]
        if not active:
            now = min(r.arrival_s for r in rs if r.uid not in finished)
            continue
        chosen = min(active, key=lambda r: (r.arrival_s+deadline_offset, r.arrival_s, r.uid))
        until_done = now+remaining[chosen.uid]/model.link_tokens_s
        future = [r.arrival_s for r in rs if r.arrival_s > now and r.uid not in finished]
        end = min([until_done]+future)
        if end <= now:
            # Sub-ULP residue: assign the same instant, without fabricating work.
            finished[chosen.uid] = now
            remaining[chosen.uid] = 0.
            continue
        amount = min(remaining[chosen.uid], (end-now)*model.link_tokens_s)
        ledger.append(dict(uid=chosen.uid, start_s=now, end_s=end, tokens=amount))
        remaining[chosen.uid] -= amount
        now = end
        if end == until_done:
            finished[chosen.uid] = now
            remaining[chosen.uid] = 0.
    gpu_end = batch_finish(rs, model, prefix)
    complete = {r.uid: max(gpu_end, finished[r.uid]) for r in rs}
    waits = {r.uid: complete[r.uid]-r.arrival_s for r in rs}
    audit_replay(rs, model, prefix, ledger, finished)
    return dict(batch_finish_s=gpu_end, transfer_finish_s=finished, finish_s=complete,
                wait_s=waits, worst_s=max(waits.values()), mean_s=sum(waits.values())/len(rs),
                transfer_worst_s=max(finished[r.uid]-r.arrival_s for r in rs), ledger=ledger)


def audit_replay(requests, model, prefix, ledger, finished):
    rs = {r.uid: r for r in requests}
    delivered = {r.uid: 0. for r in requests}
    last, last_for_user = -math.inf, {}
    for e in ledger:
        duration = e['end_s']-e['start_s']
        if duration <= 0 or e['start_s'] < last-1e-10 or e['start_s'] < rs[e['uid']].arrival_s:
            raise AssertionError('overlapping, backwards or pre-release link service')
        if e['tokens'] < 0 or e['tokens'] > duration*model.link_tokens_s+1e-8:
            raise AssertionError('link capacity exceeded')
        delivered[e['uid']] += e['tokens']
        last = last_for_user[e['uid']] = e['end_s']
    for r in requests:
        expected = max(0., r.context_tokens-prefix)
        if not math.isclose(delivered[r.uid], expected, rel_tol=1e-10, abs_tol=1e-8):
            raise AssertionError('missing or duplicate transferred work')
        if expected > 1e-8 and not math.isclose(finished[r.uid], last_for_user[r.uid], abs_tol=1e-8):
            raise AssertionError('completion differs from transmission ledger')
