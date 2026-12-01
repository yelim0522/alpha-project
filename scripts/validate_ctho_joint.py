"""Small standalone ctHO audit, NOT the 900-run or unified performance suite.

Compare published Eq.18 to causal release-aware service; independently enumerate
all integer-time link allocations and integer common-prefix lengths for tiny
instances. Preserve disagreements rather than claiming paper reproduction.
"""
import argparse
from dataclasses import asdict
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'sim'))
from ctho_joint import (Request, Model, checked, optimize, replay,
                        paper_transfer_bound, causal_transfer_finish, batch_finish)
from coordination_experiment import digest, publish

SCHEMA = 'ctho-joint-validation-v1'


def exhaustive_link_oracle(requests, prefix):
    """Unit-rate integer-time exhaustive scheduler, independent of FIFO/Eq.18.

Search every eligible user and intentional idle action in every unit slot.
Supports <=3 users/small contexts only. No result from the tested solver is used.
"""
    if (len(requests) > 3 or prefix != int(prefix) or
        any(r.arrival_s != int(r.arrival_s) or r.context_tokens != int(r.context_tokens)
            or r.context_tokens > 10 for r in requests)):
        raise ValueError('oracle only supports <=3 small integer requests/prefix')
    arrivals = tuple(int(r.arrival_s) for r in requests)
    remaining = tuple(max(0, int(r.context_tokens)-int(prefix)) for r in requests)
    horizon = max(arrivals)+sum(remaining)

    @lru_cache(None)
    def search(t, work):
        if not any(work): return 0
        if t >= horizon: return float('inf')
        choices = []
        for i, left in enumerate(work):
            if left and arrivals[i] <= t:
                after = list(work); after[i] -= 1
                completed_delay = t+1-arrivals[i] if after[i] == 0 else 0
                choices.append(max(completed_delay, search(t+1, tuple(after))))
        # Idle is an actual alternative, not ruled out by a FIFO assumption.
        choices.append(search(t+1, work))
        return min(choices)
    return search(min(arrivals), remaining)


def tiny_instances():
    for k in (1,2,3):
        for later in itertools.combinations_with_replacement(range(4), k-1):
            for contexts in itertools.product(range(1,4), repeat=k):
                arrivals = (0,)+later
                yield tuple(Request(i, arrivals[i], contexts[i]) for i in range(k))


def check_tiny():
    cases, prefix_checks, paper_disagreements, paper_suboptimal = 0, 0, 0, 0
    examples = []
    for requests in tiny_instances():
        link_values = {}
        for prefix in range(int(max(r.context_tokens for r in requests))+1):
            model = Model(1., .5, 0., 1.)
            actual = replay(requests, model, prefix)
            oracle = exhaustive_link_oracle(requests, prefix)
            if abs(actual['transfer_worst_s']-oracle) > 1e-8:
                raise AssertionError('causal event schedule disagrees with exhaustive link oracle')
            recurrence = causal_transfer_finish(requests, model, prefix)
            if any(abs(actual['transfer_finish_s'][r.uid]-recurrence[r.uid]) > 1e-8 for r in requests):
                raise AssertionError('independent event replay and completion recurrence differ')
            published = paper_transfer_bound(requests, model, prefix)
            if abs(published-oracle) > 1e-8:
                paper_disagreements += 1
                if len(examples) < 5:
                    examples.append(dict(requests=[asdict(r) for r in requests], prefix=prefix,
                                         paper_eq18_s=published, executed_s=oracle))
            link_values[prefix] = oracle
            prefix_checks += 1
        for slope in (.25, 1.):
            model = Model(1., slope, 0., 1.)
            expected = min(max(batch_finish(requests, model, p)-requests[0].arrival_s, link)
                           for p, link in link_values.items())
            causal = optimize(requests, model, 'causal-reference', integer_grid=True)
            if abs(causal['executed_worst_s']-expected) > 1e-8:
                raise AssertionError('joint prefix/link solution differs from exhaustive oracle')
            original = optimize(requests, model, 'paper-v1', integer_grid=True)
            paper_suboptimal += original['executed_worst_s'] > expected+1e-8
            cases += 1
    return dict(integer_joint_cases=cases, fixed_prefix_link_oracle_checks=prefix_checks,
                causal_reference_all_matched=True, paper_eq18_mismatches=paper_disagreements,
                paper_selected_grid_prefix_suboptimal_cases=paper_suboptimal,
                first_counterexamples=examples,
                scope='tiny integer time/token grid only; no claim of production GPU/memory fidelity')


def named_cases():
    specs = [
        ('single', [Request(0,0,6)], Model(1,.5,0,1)),
        ('simultaneous', [Request(0,0,2), Request(1,0,4)], Model(1,.5,0,1)),
        ('idle_gap', [Request(0,0,1), Request(1,10,100)], Model(1,.1,0,1)),
        ('paper_scale_gap', [Request(0,0,1024), Request(1,.5,3072)], Model(4096,.0001,.0024,.01)),
        ('zero_transfer_late_user', [Request(0,0,10), Request(1,20,2)], Model(1,.1,0,1)),
    ]
    result = []
    for name, rs, model in specs:
        paper = optimize(rs, model, 'paper-v1')
        causal = optimize(rs, model, 'causal-reference')
        at_zero = replay(rs, model, 0)
        result.append(dict(name=name, requests=[asdict(r) for r in rs], model=asdict(model),
            paper=paper, causal_reference=causal,
            zero_prefix_paper_transfer_s=paper_transfer_bound(rs, model, 0),
            zero_prefix_executed_transfer_s=at_zero['transfer_worst_s']))
    return result


def paper_shaped_checks():
    # Table/§IV coefficients are Qwen2.5-7B, NOT the main Qwen3-32B profile.
    model = Model(2e9/458752., 9.4267e-5, .0024, .01)
    rows = []
    for seed in range(8601, 8641):
        rng = random.Random(seed)
        rs = [Request(i, rng.uniform(1.,1.5), rng.uniform(1024.,3072.)) for i in range(4)]
        rs = checked(rs, model)
        paper, causal = (optimize(rs, model, mode) for mode in ('paper-v1','causal-reference'))
        if abs(causal['predicted_worst_s']-causal['executed_worst_s']) > 1e-8:
            raise AssertionError('reference plan/execution mismatch')
        grid = [max(r.context_tokens for r in rs)*(i/200) for i in range(201)]
        grid_best = min(replay(rs, model, p)['worst_s'] for p in grid)
        if causal['executed_worst_s'] > grid_best+1e-8:
            raise AssertionError('continuous reference solver worse than sampled prefix grid')
        rows.append(dict(seed=seed, requests=[asdict(r) for r in rs], model=asdict(model),
                         paper=paper, causal_reference=causal, sampled_grid_best_s=grid_best))
    return rows


def integration_audit():
    """Static capacity checks, not a simulated adapter or batch-speed estimate."""
    from external_model_profiles import model_manifest
    costs = model_manifest('qwen32b')
    speed = costs['legacy_simulation_costs']['prefill_speed']
    kv = costs['kv_model_mb_per_token']
    rows = []
    for users in (4,8,16,36):
        prefix = 4096
        # Deliberately naive substitution exposes why per-request rate cannot
        # be used as a measured constant-size batch profile for arbitrary K.
        duration = prefix/speed
        rows.append(dict(users=users, illustrative_prefix_tokens=prefix,
            naive_batch_duration_s=duration, naive_required_gpu_tokens_s=users*prefix/duration,
            current_aggregate_gpu_tokens_s=4*speed, naive_gpu_overload_factor=users/4,
            cohort_full_context_reservation_model_mb=users*prefix*kv,
            two_prior_full_contexts_model_mb=2*8192*kv, budget_model_mb=8192.,
            note='illustrative simultaneous reservation, not measured peak/claim that all must overlap'))
    return dict(adoption_approved=False, final_900_runs_on_hold=True,
        blockers=[
            'Published Eq.18 is not generally attained by causal release-aware link scheduling.',
            'Paper assumes known entire arrival/context batch; current Full sees online hints/state.',
            'No calibrated batch-prefill p(L,K) mapped to main shared GPU budget.',
            'Existing equal-share link is not the ctHO full-rate EDF link scheduler.',
            'Original problem lacks current migration workspace admission/growth/prior-recovery contention.',
            'L=0 batch barrier and early-completed-user pruning need an explicit documented contract.',
        ], capacity_examples=rows,
        decision='keep standalone; do not register as a production baseline or replace ReactiveHybrid')


def build_report():
    named = named_cases()
    tiny = check_tiny()
    sampled = paper_shaped_checks()
    mismatch = sum(abs(r['paper']['predicted_worst_s']-r['paper']['executed_worst_s']) > 1e-8
                   for r in sampled)
    return dict(schema=SCHEMA, named_cases=named, exhaustive=tiny,
        paper_shaped_cases=sampled, paper_shaped_prediction_mismatches=mismatch,
        integration=integration_audit(),
        implementation_checks_passed=True,
        published_formula_consistency_passed=(tiny['paper_eq18_mismatches'] == 0 and mismatch == 0),
        performance_comparison_executed=False, final_evaluation_executed=False,
        source='https://arxiv.org/html/2603.28018v1',
        caution='causal-reference is a diagnostic alternative, not original ctHO; no automatic adoption')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--execute', action='store_true')
    args = ap.parse_args(argv)
    paths = [Path(__file__).resolve(), ROOT/'sim/ctho_joint.py',
             ROOT/'sim/external_model_profiles.py', ROOT/'sim/environment.py']
    sources = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    manifest = dict(schema=SCHEMA, sources=sources, python=sys.version,
        reference='arXiv:2603.28018v1, Eqs.2-3,7-9,18,24-25',
        seeds=list(range(8601,8641)), main_evaluation_seeds_used=False,
        scope='small ideal-model correctness audit only, independent of production policies')
    directory = ROOT/'sim/results'/SCHEMA.replace('-', '_')/digest(manifest)
    print('ctHO standalone small audit; 900-run evaluation remains ON HOLD.')
    print('Results: '+str(directory))
    if not args.execute:
        print('DRY RUN: add --execute for small checks only.')
        return
    report = build_report()
    for name, expected in sources.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('source changed during audit')
    def preserve(path, value):
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n'
        if path.exists():
            if path.read_text() != text: raise ValueError('existing artifact differs: '+str(path))
        else: publish(path, text)
    preserve(directory/'manifest.json', manifest)
    preserve(directory/'report.json', report)
    for name in sources:
        target = directory/'source_snapshots'/name
        if not target.exists(): publish(target, (ROOT/name).read_text())
        elif target.read_text() != (ROOT/name).read_text(): raise ValueError('snapshot mismatch')
    print(json.dumps(dict(exhaustive=report['exhaustive'],
        paper_shaped_prediction_mismatches=report['paper_shaped_prediction_mismatches'],
        adoption_approved=False), ensure_ascii=False, indent=2))
    print('Implementation checks PASS; published-formula consistency FAIL; main integration NOT APPROVED.')
    print('Report: '+str(directory/'report.json'))


if __name__ == '__main__': main()
