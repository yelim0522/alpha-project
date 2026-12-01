"""18 regression runs: final Q-MAC vs fast private replay; no policy changes.

8/16/36, seeds 9501..9503, rotating order. Exact semantic equality required.
Not new performance evidence for adopting the recovery mechanism.
"""
import argparse
import json
import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch

import external_policy_pilot as pilot
from recovery_coordinated import RecoveryFull
from fast_qmac import FastRecoveryFull
from admission_cost_probe import semantic_digest
from queue_split_candidate import QueueSplitFull
from compact_full_pilot import tasks
from final_policy_experiment import experiment_lock, publish_csv
from run import make_params

ARMS=dict(reference=RecoveryFull,optimized=FastRecoveryFull)


def measure(task, cls):
    ps=[];timing={}
    original=pilot.run_unified_policy
    def factory(*args):
        p=cls();ps.append(p);return p
    def run(*args,**kwargs):
        cpu,wall=time.process_time(),time.perf_counter()
        try:return original(*args,**kwargs)
        finally:timing.update(cpu_s=time.process_time()-cpu,wall_s=time.perf_counter()-wall)
    with patch.object(pilot,'make_policy',factory),patch.object(pilot,'run_unified_policy',run):
        raw=pilot.run_task(task)
    return raw,dict(timing=timing,split_forecasts=getattr(ps[0],'split_forecasts',0),
                    split_choices=len(getattr(ps[0],'split_records',[])),
                    forecast_calls=ps[0].forecast_calls,
                    memo_hits=getattr(ps[0],'memo_hits',0),memo_evaluations=getattr(ps[0],'memo_evaluations',0))


def check(raw):
    c=make_params(SimpleNamespace(**raw['config'])).kv_mb_per_token
    for r in raw['external_events']:
        if abs(r['before_gpu_tokens']*c+r['before_transfer_mb']-
               r['after_gpu_tokens']*c-r['after_transfer_mb'])>1e-6:
            raise AssertionError('split conservation')
        if (set(r['reference_finished'])!=set(r['chosen_finished']) or
            any(r['chosen_finished'][u]>v+1e-9 for u,v in r['reference_finished'].items()) or
            r['chosen_mb']>r['reference_mb']-1.+1e-7):
            raise AssertionError('split guard')


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--execute',action='store_true')
    ap.add_argument('--repetition',type=int,default=1)
    args=ap.parse_args(argv)
    if args.repetition<1:ap.error('positive repetition required')
    planned=[dict(t,stage='qmac-fast-cpu-r'+str(args.repetition)) for t in tasks()]
    m=pilot.make_manifest(planned)
    for name in ('qmac_cpu_pilot.py','queue_split_candidate.py','compact_full_pilot.py',
                 'admission_cost_probe.py','final_policy_experiment.py'):
        path=pilot.ROOT/'scripts'/name;m['sources'][str(path.relative_to(pilot.ROOT))]=pilot.base.sha(path)
    m.update(schema='qmac-fast-cpu-pilot-v1',scope=__doc__,arms=list(ARMS),repetition=args.repetition,
        fractions=list(QueueSplitFull.fractions),min_saving_mb=QueueSplitFull.min_saving_mb,
        seeds='9501..9503 development only',
        implementation_note='submit records original split; external_events record before-service replacements',
        adoption='CPU-only equality check against adopted recovery policy')
    identity=pilot.base.digest(m);directory=pilot.ROOT/'sim/results/qmac_cpu_pilot_v1'/identity
    print('18 runs; '+str(directory),flush=True)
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
            keys=list(ARMS)
            if task['seed']%2==0:keys.reverse()
            pair=[]
            for arm in keys:
                pilot.source_check(m)
                path=directory/'runs'/(pilot.base.name(task)+'_'+arm+'.json')
                if path.exists():
                    r=json.loads(path.read_text())
                    if (r['record_sha256']!=pilot.base.digest({k:v for k,v in r.items() if k!='record_sha256'})
                        or r['manifest_sha256']!=identity or r['arm']!=arm or r['raw']['task']!=task):
                        raise ValueError('saved identity/checksum mismatch')
                else:
                    print('start',task['cohort'],task['seed'],arm,flush=True)
                    raw,measurement=measure(task,ARMS[arm]);pilot.source_check(m)
                    r=json.loads(json.dumps(dict(raw=raw,measurement=measurement,arm=arm,
                                                manifest_sha256=identity)))
                    r['record_sha256']=pilot.base.digest(r)
                    pilot.base.publish_if_identical(path,r)
                pilot.validate([pilot.seal(r['raw'],identity)],[task],identity);check(r['raw'])
                if not pilot.gate(r['raw']):raise AssertionError('incomplete case; review before continuation')
                rows.append(r);pair.append(r)
                print(' mean=',r['raw']['groups']['cohort']['mean_s'],
                      'MB=',r['raw']['summary']['transfer_mb'],
                      'choices=',r['measurement']['split_choices'],flush=True)
            if len({semantic_digest(r['raw']) for r in pair})!=1:
                raise AssertionError('CPU optimization changed semantics')
            print('PASS exact semantic equality',flush=True)
        table=[]
        for n in (8,16,36):
            for arm in ARMS:
                rs=[r for r in rows if r['raw']['task']['cohort']==n and r['arm']==arm]
                out=dict(users=n,arm=arm,seeds=len(rs))
                for g in ('cohort','background','all'):
                    for k in ('mean_s','max_s'):
                        out[g+'_'+k]=statistics.mean(r['raw']['groups'][g][k] for r in rs)
                for k in ('transfer_mb','unified_gpu_tokens','memory_defer_attempts','memory_violations'):
                    out[k]=statistics.mean(r['raw']['summary'][k] for r in rs)
                out['cpu_s']=statistics.mean(r['measurement']['timing']['cpu_s'] for r in rs)
                out['split_forecasts']=statistics.mean(r['measurement']['split_forecasts'] for r in rs)
                out['split_choices']=statistics.mean(r['measurement']['split_choices'] for r in rs)
                for k in ('forecast_calls','memo_hits','memo_evaluations'):
                    out[k]=statistics.mean(r['measurement'][k] for r in rs)
                table.append(out)
        pilot.base.publish_if_identical(directory/'report.json',dict(rows=table,runs=18))
        publish_csv(directory/'summary.csv',table)
        print('Complete:',directory/'summary.csv',flush=True)


if __name__=='__main__':main()
