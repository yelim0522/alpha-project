"""Second ctHO audit: interpretation checks + small common-resource snapshots.

No main benchmark, no change to baseline labels, no final evaluation seeds.
An explicit inspired snapshot adapter is tested, not claimed as original ctHO.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'sim'))
from ctho_joint import Request, Model, paper_transfer_bound, replay
from ctho_queue_probe import ArrivedRequest, SerialTransferEngine, optimize_snapshot, simulate_snapshot
from environment import Server
from external_model_profiles import model_manifest
from migration_memory import MigrationMemory
from unified_resources import Job
from coordination_experiment import digest, publish
from validate_ctho_joint import tiny_instances, exhaustive_link_oracle

SCHEMA = 'ctho-recheck-v1'


def interval_transfer_bound(requests, model, prefix):
    """Independent interval demand formula for diagnostic comparison, NOT Eq.18.

Check every contiguous release interval, not only those starting at tau_1.
Units: tokens / (tokens/s) - seconds. No simulation recurrence is used.
"""
    rs = sorted(requests, key=lambda r:(r.arrival_s,r.uid))
    best = 0.
    for start in range(len(rs)):
        work = 0.
        for end in range(start,len(rs)):
            work += max(0.,rs[end].context_tokens-prefix)
            best = max(best,work/model.link_tokens_s-(rs[end].arrival_s-rs[start].arrival_s))
    return best


def interpretation_checks():
    counts = dict(cases=0, literal_mismatches=0, drop_zero_transfer_mismatches=0,
                  interval_bound_mismatches=0, simultaneous_mismatches=0,
                  continuously_busy_cases=0, continuously_busy_mismatches=0)
    model = Model(1.,.5,0.,1.)
    for rs in tiny_instances():
        for prefix in range(int(max(r.context_tokens for r in rs))+1):
            oracle = exhaustive_link_oracle(rs,prefix)
            actual = replay(rs,model,prefix)
            positive = [r for r in rs if r.context_tokens > prefix]
            drop_zero = paper_transfer_bound(positive,model,prefix) if positive else 0.
            blocks = interval_transfer_bound(rs,model,prefix)
            counts['cases'] += 1
            counts['literal_mismatches'] += abs(paper_transfer_bound(rs,model,prefix)-oracle)>1e-8
            counts['drop_zero_transfer_mismatches'] += abs(drop_zero-oracle)>1e-8
            counts['interval_bound_mismatches'] += abs(blocks-oracle)>1e-8
            simultaneous = [Request(r.uid,0,r.context_tokens) for r in rs]
            counts['simultaneous_mismatches'] += abs(paper_transfer_bound(simultaneous,model,prefix)-
                replay(simultaneous,model,prefix)['transfer_worst_s'])>1e-8
            ledger = actual['ledger']
            busy = bool(ledger) and ledger[0]['start_s']==rs[0].arrival_s and all(
                b['start_s']<=a['end_s']+1e-9 for a,b in zip(ledger,ledger[1:]))
            if busy:
                counts['continuously_busy_cases'] += 1
                counts['continuously_busy_mismatches'] += abs(
                    paper_transfer_bound(rs,model,prefix)-oracle)>1e-8
    if counts['interval_bound_mismatches'] or counts['simultaneous_mismatches'] or counts['continuously_busy_mismatches']:
        raise AssertionError('second independent audit failed expected agreement checks')
    # Both jobs have positive transfer. Neither zero-work removal nor L=0 GPU
    # fast-path conventions change the necessary 100 seconds for the late job.
    rs = [Request(0,0,1),Request(1,10,100)]
    counter = dict(requests=[asdict(r) for r in rs], prefix_tokens=0, link_tokens_s=1,
        literal_s=paper_transfer_bound(rs,model,0),
        interval_bound_s=interval_transfer_bound(rs,model,0),
        replay_s=replay(rs,model,0)['transfer_worst_s'],
        conclusion='positive remaining work; changing only zero-prefix GPU barrier cannot fix link bound')
    return dict(counts=counts,counterexample=counter,
        interpretation='zero-transfer filtering is insufficient; all release intervals restore causal bound',
        caveat='all-interval formula is our derived reference, not an author-approved correction; '
               'early full-copy pruning requires accounting for its bytes and changed set, not free deletion')


def fixture(users, budget, prior):
    # Inherit current Qwen3-32B costs, NOT the paper 7B batch time coefficients.
    profile = model_manifest('qwen32b')
    c = profile['kv_model_mb_per_token']
    server = Server(1,200,0,200,profile['legacy_simulation_costs']['prefill_speed'],37.5,budget,4)
    engine = SerialTransferEngine({1:server}, memory=MigrationMemory({1:server},c))
    for uid in range(prior):
        j = Job(('prior',uid),uid,0,1,'recovery',0,0,4096,4096*c,.075)
        j.memory_required_mb = 8192*c
        engine.add(j)
    _, done = engine.advance(0,.25)
    if done: raise AssertionError('prior jobs should remain unfinished at decision')
    requests = [ArrivedRequest(10+i,.25,2048+512*i) for i in range(users)]
    return engine,requests


def resource_checks():
    results = []
    for users in (2,4):
        for budget in (4096.,8192.):
            for prior in (0,2):
                engine,requests = fixture(users,budget,prior)
                before = pickle.dumps(engine,protocol=4)
                upper = max(r.context_tokens for r in requests)
                grid = sorted({upper*(i/16) for i in range(17)} |
                              {r.context_tokens for r in requests})
                decision = optimize_snapshot(engine,requests,grid,.25)
                chosen = decision['best']
                if chosen is None: raise AssertionError('small fixture failed to drain')
                executed = simulate_snapshot(engine,requests,chosen['prefix_tokens'],.25)
                if chosen != executed: raise AssertionError('same frozen snapshot replay changed')
                if pickle.dumps(engine,protocol=4) != before:
                    raise AssertionError('trial plans mutated live resource state')
                if executed['pending'] or executed['memory_peak_reserved_mb']>budget+1e-7:
                    raise AssertionError('incomplete or over-budget snapshot')
                results.append(dict(users=users,prior_recoveries=prior,budget_model_mb=budget,
                    now_s=.25,dt_s=.0625,requests=[asdict(r) for r in requests],
                    candidate_count=len(grid),candidates=decision['candidates'],
                    execution=executed,planner_matches_replay=True,
                    original_ctho_reproduction=False,main_suite_ready=False))
                print(f'  snapshot users={users} prior={prior} memory={budget:g}: '
                      f"PASS L={chosen['prefix_tokens']:g}, completed={executed['completed']}/"
                      f"{executed['expected']}",flush=True)
    return results


def build_report():
    interpretations = interpretation_checks()
    resources = resource_checks()
    return dict(schema=SCHEMA,interpretations=interpretations,resource_snapshots=resources,
        original_ctho_adoption=False,inspired_snapshot_feasible=True,
        main_evaluation_executed=False,main_evaluation_hold=True,
        scope='small deterministic math/resource checks only; no new-vs-Full performance comparison',
        remaining=[
            'Only current arrived-recovery snapshots, not rolling mobility or predictive batch formation.',
            'Per-request FCFS GPU replaces original calibrated batch p(L); this is an explicit adaptation.',
            'Finite candidate grid replaces the original continuous Eq.18 optimization.',
            'Original-formula issues need assumption/author clarification before claiming original ctHO.',
        ],decision='Original ctHO remains unapproved. Inspired variant is technically feasible but '
                    'not ready for the main suite. Recommend Reactive-hybrid for the short-paper main '
                    'comparison unless a separately specified inspired-baseline extension is authorized.')


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--execute',action='store_true')
    args=ap.parse_args(argv)
    paths=[Path(__file__).resolve(),ROOT/'scripts/validate_ctho_joint.py'] + [ROOT/'sim'/n for n in
           ('ctho_joint.py','ctho_queue_probe.py','unified_resources.py','migration_memory.py',
            'environment.py','external_model_profiles.py')]
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    manifest=dict(schema=SCHEMA,sources=sources,python=sys.version,
        scope='8 deterministic snapshot fixtures, finite candidate grid; no final evaluation seeds',
        paper='https://arxiv.org/html/2603.28018v1',no_original_policy_reproduction_claim=True)
    directory=ROOT/'sim/results/ctho_recheck_v1'/digest(manifest)
    print('ctHO second audit; final 900-run experiment remains ON HOLD.')
    print('Results: '+str(directory))
    if not args.execute:
        print('DRY RUN: --execute runs small checks only.'); return
    report=build_report()
    for name,sha in sources.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha:
            raise RuntimeError('source changed during recheck')
    for filename,value in (('manifest.json',manifest),('report.json',report)):
        path=directory/filename
        text=json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n'
        if path.exists():
            if path.read_text()!=text: raise ValueError('existing artifact differs')
        else: publish(path,text)
    for name in sources:
        path=directory/'source_snapshots'/name
        if not path.exists(): publish(path,(ROOT/name).read_text())
        elif path.read_text()!=(ROOT/name).read_text(): raise ValueError('snapshot differs')
    print(json.dumps(report['interpretations']['counts'],indent=2))
    print('8 snapshot checks PASS. Original ctHO adoption: NO; final evaluation still ON HOLD.')
    print('Report: '+str(directory/'report.json'))


if __name__=='__main__': main()
