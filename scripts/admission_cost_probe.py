"""Isolated Pallas/Full CPU cost attribution, never changes frozen policies.

Three development seeds, 8/16/36 users, two policies, plain/instrumented pairs.
Same 900s one-burst protocol as main; timings never advance simulation time.
No energy, money, network control-message or deployment-latency claims.
"""
from collections import defaultdict
from contextlib import contextmanager
import argparse
import json
from pathlib import Path
import platform
import statistics
import sys
import time
from unittest.mock import patch

import external_policy_pilot as pilot
from migration_memory import MigrationMemory

ROOT = pilot.ROOT
COHORTS = (8, 16, 36)
SEEDS = (9401, 9402, 9403)
SCHEMA = 'admission-cost-probe-v1'


class Timing:
    def __init__(self):
        self.totals = defaultdict(lambda: dict(calls=0, cpu_s=0., wall_s=0.,
                                             max_cpu_s=0., max_wall_s=0.))
        self.plan_depth = 0
        self.plan_calls = []

    @contextmanager
    def span(self, key, details=None):
        wall, cpu = time.perf_counter_ns(), time.process_time_ns()
        try:
            yield
        finally:
            used_cpu = (time.process_time_ns()-cpu)/1e9
            used_wall = (time.perf_counter_ns()-wall)/1e9
            r = self.totals[key]
            r['calls'] += 1
            r['cpu_s'] += used_cpu
            r['wall_s'] += used_wall
            r['max_cpu_s'] = max(r['max_cpu_s'], used_cpu)
            r['max_wall_s'] = max(r['max_wall_s'], used_wall)
            if details is not None:
                self.plan_calls.append(dict(details, cpu_s=used_cpu, wall_s=used_wall))

    def admission(self, original, memory, jobs, t, record_deferral=True):
        # Prediction calls are inside control/plan totals, never actual admission.
        if self.plan_depth:
            return original(memory, jobs, t, record_deferral)
        key = 'admit_active' if jobs else 'admit_empty'
        with self.span(key):
            return original(memory, jobs, t, record_deferral)

    def attach(self, policy):
        if hasattr(policy, '_plan_target'):
            original_plan = policy._plan_target
            def plan(srv, cands, active, kept, t, dt, params):
                self.plan_depth += 1
                try:
                    with self.span('plan_subset', dict(t=t, target=srv.id,
                            candidate_users=len(cands), dt=dt)):
                        return original_plan(srv, cands, active, kept, t, dt, params)
                finally:
                    self.plan_depth -= 1
            policy._plan_target = plan
        # These hooks are separate calls in unified_run. _plan_target is nested
        # in on_step and MUST NOT be added to control_hooks a second time.
        for name in ('observe_execution', 'on_step', 'prepare_handover',
                     'plan_handover', 'finalize'):
            if not hasattr(policy, name):
                continue
            method = getattr(policy, name)
            def call(*args, _method=method, **kwargs):
                with self.span('control_hooks'):
                    return _method(*args, **kwargs)
            setattr(policy, name, call)
        return policy


def semantic_digest(record):
    # Strict equality includes events, all resource/memory ledgers, predictions,
    # summary/config/trace. Only wall elapsed time is intentionally excluded.
    return pilot.base.digest({k:v for k,v in record.items() if k != 'elapsed_s'})


def measure(task, instrumented):
    timing = Timing()
    original_factory, original_run = pilot.make_policy, pilot.run_unified_policy
    original_admit = MigrationMemory.admit
    policies = []
    def factory(key, cfg):
        policy = original_factory(key, cfg)
        policies.append(policy)
        return timing.attach(policy) if instrumented else policy
    def run(*args, **kwargs):
        with timing.span('simulator_total'):
            return original_run(*args, **kwargs)
    def admit(memory, jobs, t, record_deferral=True):
        return timing.admission(original_admit, memory, jobs, t, record_deferral)
    with patch.object(pilot, 'make_policy', factory), \
         patch.object(pilot, 'run_unified_policy', run):
        if instrumented:
            with patch.object(MigrationMemory, 'admit', admit):
                record = pilot.run_task(task)
        else:
            record = pilot.run_task(task)
    identity = 'cost-probe-local-validation'
    pilot.validate([pilot.seal(record, identity)], [task], identity)
    if not pilot.gate(record):
        raise AssertionError('small case incomplete; do not infer cost benefit')
    return record, dict(instrumented=instrumented, totals=dict(timing.totals),
        plan_calls=timing.plan_calls, forecast_calls=getattr(policies[0], 'forecast_calls', 0))


def tasks():
    planned = []
    for n in COHORTS:
        for index, seed in enumerate(SEEDS):
            order = ('pallas', 'full') if (index+COHORTS.index(n))%2 == 0 else ('full', 'pallas')
            for policy in order:
                planned.append(dict(stage='admission-cost', cohort=n, spread=1., background=2,
                    slots=8, seed=seed, policy=policy, dt=.0625, episodes=1, seconds=900))
    return planned


def pair(task, index):
    # Alternate instrumentation order independently of policy order.
    order = (False, True) if (task['seed']+int(task['policy']=='full'))%2 else (True, False)
    records, measurements = {}, {}
    for instrumented in order:
        print(f'[{index}/18] users={task["cohort"]} seed={task["seed"]} '
              f'{task["policy"]} instrumented={instrumented}', flush=True)
        record, clock = measure(task, instrumented)
        records[instrumented], measurements[instrumented] = record, clock
    digests = [semantic_digest(records[x]) for x in (False, True)]
    if digests[0] != digests[1]:
        raise AssertionError('timing instrumentation changed semantic behavior')
    r = records[False]
    result = dict(task=task, semantics_equal=True, semantic_sha256=digests[0],
        trace_sha256=r['trace_sha256'], groups=r['groups'], summary=r['summary'],
        diagnostics=r['diagnostics'], plain=measurements[False], measured=measurements[True])
    print('  PASS identical behavior; instrumented simulator CPU='
          f'{measurements[True]["totals"]["simulator_total"]["cpu_s"]:.3f}s', flush=True)
    return result, records


def summarize(records):
    rows = []
    for n in COHORTS:
        for policy in ('pallas', 'full'):
            rs = [r for r in records if r['task']['cohort']==n and r['task']['policy']==policy]
            if len(rs) != len(SEEDS): continue
            row = dict(cohort_users=n, policy=policy, seeds=len(rs),
                semantics_equal=all(r['semantics_equal'] for r in rs))
            for mode in ('plain','measured'):
                for name in ('simulator_total','control_hooks','plan_subset','admit_active','admit_empty'):
                    for metric in ('cpu_s','wall_s','calls'):
                        row[f'{mode}_{name}_{metric}_mean'] = statistics.mean(
                            r[mode]['totals'].get(name,{}).get(metric,0) for r in rs)
            row['plan_single_call_wall_s_max'] = max((c['wall_s'] for r in rs
                for c in r['measured']['plan_calls']), default=0.)
            row['forecast_calls_mean'] = statistics.mean(r['measured']['forecast_calls'] for r in rs)
            for key in ('memory_defer_attempts','transfer_mb'):
                row[key+'_mean'] = statistics.mean(r['summary'][key] for r in rs)
            for group in ('cohort','background','all'):
                row[group+'_wait_mean_s'] = statistics.mean(r['groups'][group]['mean_s'] for r in rs)
            rows.append(row)
    return rows


def comparisons(rows):
    result = []
    by_key = {(r['cohort_users'],r['policy']):r for r in rows}
    for n in COHORTS:
        if (n,'full') not in by_key or (n,'pallas') not in by_key: continue
        f,p = by_key[n,'full'],by_key[n,'pallas']
        admission = lambda r: sum(r['measured_'+k+'_cpu_s_mean'] for k in ('admit_active','admit_empty'))
        saving = admission(p)-admission(f)
        extra = f['measured_control_hooks_cpu_s_mean']-p['measured_control_hooks_cpu_s_mean']
        result.append(dict(cohort_users=n, admission_cpu_saved_s=saving,
            control_cpu_added_s=extra, accounted_net_cpu_added_s=extra-saving,
            plain_simulator_cpu_added_s=f['plain_simulator_total_cpu_s_mean']-p['plain_simulator_total_cpu_s_mean'],
            note='control includes nested plan/forecast; do not add plan_subset again; '
                 'these are host CPU seconds, not simulated user-wait seconds'))
    return result


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--execute',action='store_true')
    args=ap.parse_args(argv)
    planned=tasks()
    manifest=pilot.make_manifest(planned)
    source=Path(__file__).resolve()
    manifest['sources'][str(source.relative_to(ROOT))]=pilot.base.sha(source)
    manifest.update(schema=SCHEMA,labels={'pallas':'Pallas-aligned approximation',
        'full':'Existing Full queue-memory-v1'}, scope=__doc__,
        machine=dict(platform=platform.platform(),machine=platform.machine(),python=sys.version),
        timing='process_time_ns CPU and perf_counter_ns wall; 3 seeds, one plain+measured pair each; '
               'counterbalanced order; exploratory host timing, not a repeated isolated benchmark',
        exclusions='no network control traffic, energy or pricing; planning latency not charged to simulated waits',
        accounting='forecast admissions stay within nested plan/control time, not actual admission time; '
                   'control and actual admission disjoint; plan is subset; timer overhead uncorrected',
        preservation='main 900 records unchanged; independent development seeds 9401..9403')
    identity=pilot.base.digest(manifest)
    directory=ROOT/'sim/results/admission_cost_probe_v1'/identity
    print('18 paired cases / 36 simulator runs. Results: '+str(directory),flush=True)
    if not args.execute:
        print('DRY RUN: no simulations/files.');return
    pilot.source_check(manifest)
    pilot.base.publish_if_identical(directory/'manifest.json',manifest)
    for name,sha in manifest['sources'].items():
        dest=directory/'source_snapshots'/name
        if dest.exists():
            if pilot.base.sha(dest)!=sha: raise ValueError('source snapshot mismatch')
        else: pilot.base.publish(dest,(ROOT/name).read_text())
    results=[]; traces={}
    for i,t in enumerate(planned,1):
        pilot.source_check(manifest)
        path=directory/'pairs'/(pilot.base.name(t)+'.json')
        if path.exists():
            sealed=json.loads(path.read_text())
            row={k:v for k,v in sealed.items() if k!='record_sha256'}
            if pilot.base.digest(row)!=sealed['record_sha256'] or row['manifest_sha256']!=identity:
                raise ValueError('stored cost pair checksum/manifest mismatch')
            if row['task']!=t or not row['semantics_equal']: raise ValueError('stored pair mismatch')
            for mode in (False,True):
                raw=pilot.load_record(directory/'runs'/(pilot.base.name(t)+f'_{int(mode)}.json'),t,identity)
                if semantic_digest({k:v for k,v in raw.items() if k not in ('manifest_sha256','record_sha256')})!=row['semantic_sha256']:
                    raise ValueError('stored behavior changed')
            print(f'[{i}/18] reuse '+path.name,flush=True)
        else:
            row,raws=pair(t,i)
            pilot.source_check(manifest)
            for mode,raw in raws.items():
                # A partial pair is never resumed from an individual timed run.
                dest=directory/'runs'/(pilot.base.name(t)+f'_{int(mode)}.json')
                if dest.exists(): raise ValueError('partial pair exists; preserve it and use a new result directory')
                pilot.base.publish_if_identical(dest,pilot.seal(raw,identity))
            row=dict(row,manifest_sha256=identity)
            pilot.base.publish_if_identical(path,dict(row,record_sha256=pilot.base.digest(row)))
        key=t['cohort'],t['seed']
        if traces.setdefault(key,row['trace_sha256'])!=row['trace_sha256']:
            raise AssertionError('policies used different inputs')
        results.append(row)
    rows=summarize(results)
    report=dict(schema=SCHEMA,pairs=len(results),semantics_equal=all(r['semantics_equal'] for r in results),
        rows=rows,comparisons=comparisons(rows),manifest_sha256=identity,
        caveat='CPU/wall costs on this host only; timer overhead and run-to-run noise; '
               'not a deployment benchmark or online-latency validation')
    pilot.base.publish_if_identical(directory/'report.json',report)
    dest=directory/'summary.csv';content=pilot.csv_text(rows)
    if dest.exists():
        if dest.read_text()!=content:raise ValueError('summary differs')
    else:pilot.base.publish(dest,content)
    print(json.dumps(report['comparisons'],indent=2),flush=True)
    print('Complete: 18 behavior-identical pairs. Report: '+str(directory/'report.json'))


if __name__=='__main__': main()
