"""Separate development benchmark for CPU-only Full optimizations.

Dry run by default. 8/16/36 users, 3 development seeds, same 900s horizon.
No default routing change. Exact semantic equality is mandatory for CPU arms.
"""
import argparse
import json
import statistics
import time
from unittest.mock import patch

import external_policy_pilot as pilot
from admission_cost_probe import semantic_digest, Timing
from optimized_coordinated import OptimizedQueueCoordinated
from compact_forecast import CompactFull, SharedGrowthFull
from final_policy_experiment import experiment_lock, publish_csv

ARMS = dict(reference=OptimizedQueueCoordinated, compact=CompactFull, shared=SharedGrowthFull)
SEEDS = (9501,9502,9503)


def tasks():
    return [dict(stage='compact-full',cohort=n,spread=1.,background=2,slots=8,
                 seed=s,policy='full',dt=.0625,episodes=1,seconds=900)
            for n in (8,16,36) for s in SEEDS]


def measure(task, cls):
    timing=Timing()
    instances=[]
    def factory(*args):
        policy=cls();instances.append(policy)
        original=policy._plan_target
        def plan(*a,**kw):
            with timing.span('plan',dict(t=a[4])):
                return original(*a,**kw)
        policy._plan_target=plan
        return policy
    original_run=pilot.run_unified_policy
    def run(*a,**kw):
        with timing.span('simulator'):
            return original_run(*a,**kw)
    with patch.object(pilot,'make_policy',factory),patch.object(pilot,'run_unified_policy',run):
        raw=pilot.run_task(task)
    policy=instances[0]
    return raw,dict(timing=dict(timing.totals),plan_calls=timing.plan_calls,
        forecast_calls=policy.forecast_calls,snapshot_count=policy.snapshot_count)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--execute',action='store_true')
    args=ap.parse_args(argv)
    planned=tasks();m=pilot.make_manifest(planned)
    for name in ('compact_full_pilot.py','admission_cost_probe.py','final_policy_experiment.py'):
        p=pilot.ROOT/'scripts'/name;m['sources'][str(p.relative_to(pilot.ROOT))]=pilot.base.sha(p)
    m.update(schema='compact-full-pilot-v1',arms=list(ARMS),scope=__doc__,
        timing='one paired rotating-order host measurement per development seed; not deployment latency',
        equality='all raw semantic records except elapsed_s; logical forecasts unchanged',
        adoption='opt-in only; 3 seeds do not establish final performance',
        stage2='snapshot-local exact token growth reuse, NOT execution checkpoint reuse')
    identity=pilot.base.digest(m);directory=pilot.ROOT/'sim/results/compact_full_pilot_v1'/identity
    print('27 runs; '+str(directory),flush=True)
    if not args.execute:print('DRY RUN');return
    with experiment_lock(directory):
        pilot.source_check(m);pilot.base.publish_if_identical(directory/'manifest.json',m)
        for name in m['sources']:
            dest=directory/'source_snapshots'/name
            if dest.exists():
                if pilot.base.sha(dest)!=m['sources'][name]:raise ValueError('snapshot mismatch')
            else:
                pilot.base.publish(dest,(pilot.ROOT/name).read_text())
        rows=[]
        for task in planned:
            keys=list(ARMS);offset=(task['seed']-SEEDS[0])%3
            current=[]
            for arm in keys[offset:]+keys[:offset]:
                pilot.source_check(m)
                path=directory/'runs'/(pilot.base.name(task)+'_'+arm+'.json')
                if path.exists():
                    r=json.loads(path.read_text())
                    if r['record_sha256']!=pilot.base.digest({k:v for k,v in r.items() if k!='record_sha256'}):
                        raise ValueError('record checksum mismatch')
                    if r['manifest_sha256']!=identity or r['arm']!=arm or r['raw']['task']!=task:
                        raise ValueError('record identity mismatch')
                    print('reuse',task['cohort'],task['seed'],arm,flush=True)
                else:
                    print('start',task['cohort'],task['seed'],arm,flush=True)
                    raw,measurement=measure(task,ARMS[arm])
                    pilot.source_check(m)
                    r=json.loads(json.dumps(dict(raw=raw,measurement=measurement,arm=arm,
                        manifest_sha256=identity)))
                    r['record_sha256']=pilot.base.digest(r)
                    pilot.base.publish_if_identical(path,r)
                pilot.validate([pilot.seal(r['raw'],identity)],[task],identity)
                if not pilot.gate(r['raw']):raise AssertionError('incomplete')
                current.append(r);rows.append(r)
                print(' CPU',r['measurement']['timing']['simulator']['cpu_s'],flush=True)
            if len({semantic_digest(r['raw']) for r in current})!=1:
                raise AssertionError('CPU optimization changed semantics')
            print('PASS exact equality',flush=True)
        table=[]
        for n in (8,16,36):
            for arm in ARMS:
                rs=[r for r in rows if r['raw']['task']['cohort']==n and r['arm']==arm]
                out=dict(users=n,arm=arm,seeds=len(rs))
                for segment in ('simulator','plan'):
                    for metric in ('cpu_s','wall_s'):
                        out[segment+'_'+metric]=statistics.mean(r['measurement']['timing'][segment][metric] for r in rs)
                out['max_plan_wall_s']=max(c['wall_s'] for r in rs for c in r['measurement']['plan_calls'])
                table.append(out)
        pilot.base.publish_if_identical(directory/'report.json',dict(rows=table,exact_pairs=9))
        publish_csv(directory/'summary.csv',table)
        print('Complete:',directory/'summary.csv',flush=True)


if __name__=='__main__':main()
