"""Controlled same-target 8-user burst, paired with spread-out handovers.

Synthetic mechanism experiment, not a calibrated 48GB deployment. New seeds
1001..1003. Dry-run default; immutable, resumable source-addressed results.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import pickle
import random
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'sim'))
from coordination_experiment import digest,publish
from coordination_policies import make_policy as original_policy
from environment import Server
from prediction import Prediction
from queue_coordinated import QueueCoordinated
from fast_qmac import FastRecoveryFull
from run import build_parser,finalize_cfg
from unified_run import run_unified_policy
from unified_experiment import diagnostics
from resume_coordination_diagnosis import publish_if_identical,sha

POLICIES=('early','full','no-suffix','queue-fcfs','queue-work','queue-memory')
SEEDS=(1001,1002,1003)


def make_policy(key):
    if key == 'queue-memory':
        return FastRecoveryFull(level='memory')
    return QueueCoordinated(key[6:]) if key.startswith('queue-') else original_policy(key)


def tasks(stage='all'):
    rows=[]
    def add(label,policies,spreads=(1.,),background=2,slots=(8,),dt=.125):
        for spread in spreads:
            for cap in slots:
                for seed in SEEDS:
                    for policy in policies:
                        rows.append(dict(stage=label,cohort=8,spread=spread,background=background,
                                         slots=cap,seed=seed,policy=policy,dt=dt,episodes=3,seconds=180))
    add('core',POLICIES,spreads=(1.,8.))
    add('clean',('early','queue-memory'),spreads=(1.,8.),background=0)
    add('memory',('early','no-suffix','queue-work','queue-memory'),slots=(4,16))
    add('grid',('early','queue-memory'),dt=.0625)
    return rows if stage=='all' else [r for r in rows if r['stage']==stage]


def name(t):
    return f"{t['stage']}_k{t['cohort']}_w{t['spread']:g}_b{t['background']}_m{t['slots']}_s{t['seed']}_dt{t['dt']}_{t['policy']}"


def config(t):
    cfg=finalize_cfg(build_parser().parse_args([
        '--resource-engine','unified-v3','--conversation-clock','closed-loop',
        '--memory-mode','migration-reserved','--users',str(t['cohort']+t['background']),
        '--servers','2','--dt',str(t['dt']),'--steps',str(round(t['seconds']/t['dt'])),
        '--think-time','0','--turn-output-tokens','10000',
        '--unified-activation','common','--unified-gpu-order','fcfs']))
    cfg.seed=t['seed']
    cfg.min_context,cfg.max_context=2048.,16384.
    cfg.vram_mb=t['slots']*4096*cfg.kv_mb_per_token
    return cfg


def scenario(t,cfg):
    servers=[Server(i,i*200,0,200,cfg.prefill_speed,cfg.backhaul_bw,cfg.vram_mb,
                    cfg.prefill_parallel) for i in range(2)]
    rng=random.Random(t['seed'])
    episodes=[]
    for episode in range(t['episodes']):
        offsets=[0.,1.]+[rng.random() for _ in range(t['cohort']-2)]
        rng.shuffle(offsets)
        tokens=[rng.uniform(2048,6144) for _ in range(t['cohort'])]
        arrivals=[20+round(x*t['spread']/.0625)*.0625 for x in offsets]
        arrivals += [14+i*.25 for i in range(t['background'])]
        tokens += [8192.]*t['background']
        episodes.append(dict(arrivals=arrivals,tokens=tokens))
    trace=[]
    for step in range(cfg.steps):
        now=step*cfg.dt
        episode=min(int(now//60),t['episodes']-1)
        local=now-episode*60
        data=episodes[episode]
        rows,preds=[],{}
        for uid,(deadline,tokens) in enumerate(zip(data['arrivals'],data['tokens'])):
            x=100+25*(local-deadline)+1e-7
            rows.append((x,0.,25.,0.,tokens,abs(local)<1e-9,0.,0.,0.,0.,False,0.,0.))
            # Constant-velocity extrapolation from current position, not future
            # trace lookup. Background arrivals deliberately have no prediction.
            remaining=(100-x)/25
            if uid<t['cohort'] and 0<remaining<=5+cfg.dt:
                when=now+remaining
                predicted=round(when/.0625)*.0625
                preds[uid]=Prediction(1,predicted,1.)
        trace.append((rows,preds))
    return servers,trace,episodes


def run_task(t):
    cfg=config(t); servers,trace,episodes=scenario(t,cfg)
    p=make_policy(t['policy']);audit={}
    started=time.monotonic()
    summary=run_unified_policy(p,cfg,servers,trace,audit)
    diag=diagnostics(audit,summary,dict(t,users=cfg.users))
    completed=[e for e in audit['events'] if e['event']=='complete' and e['kind']=='recovery'
               and e['uid']<t['cohort']]
    submits=[e for e in audit['events'] if e['event']=='submit' and e['kind']=='recovery'
             and e['uid']<t['cohort']]
    waits=[e['wait_s'] for e in completed]
    burst_max=[]
    for ep in range(t['episodes']):
        ew=[e['wait_s'] for e in completed if ep*60<=e['t']<ep*60+60]
        if ew: burst_max.append(max(ew))
    forecast_records=getattr(p,'forecast_records',[])
    errors=[]
    for r in forecast_records:
        matches=[e for e in completed if e['uid']==r['uid'] and
                 r['t_ho']-1e-8<=e['t']<(int(r['trigger_t']//60)+1)*60]
        if matches and r['predicted_finish'] is not None:
            errors.append(matches[0]['t']-r['predicted_finish'])
    cohort=dict(arrivals=len(submits),completed=len(completed),
                mean_s=statistics.mean(waits) if waits else None,
                mean_burst_max_s=statistics.mean(burst_max) if burst_max else None,
                max_s=max(waits,default=None),
                forecast_error_mean_s=statistics.mean(errors) if errors else None,
                forecast_error_mae_s=statistics.mean(map(abs,errors)) if errors else None,
                forecast_error_samples=len(errors))
    if len(submits)!=t['episodes']*t['cohort']:
        raise AssertionError('cohort arrival count changed')
    return dict(task=t,config=vars(cfg),summary=summary,diagnostics=diag,cohort=cohort,
                trace_sha256=hashlib.sha256(pickle.dumps(trace,protocol=4)).hexdigest(),
                scenario=episodes,events=audit['events'],forecast_records=forecast_records,
                forecast_calls=getattr(p,'forecast_calls',0),elapsed_s=time.monotonic()-started)


def validate(rows,planned,identity):
    if len(rows)!=len(planned) or {name(r['task']) for r in rows}!={name(t) for t in planned}:
        raise ValueError('missing or duplicate records')
    traces={}
    for r in rows:
        t=r['task'];d=r['diagnostics'];s=r['summary']
        if r['manifest_sha256']!=identity or r['config']!=vars(config(t)):
            raise ValueError('identity/config mismatch')
        if s['memory_violations'] or s['memory_after_cleanup_reserved_mb'] or max(
                d[k] for k in ('max_gpu_excess','max_link_excess','traffic_error','wait_error'))>1e-6:
            raise ValueError('resource invariant failed')
        key=(t['cohort'],t['spread'],t['background'],t['seed'],t['dt'],t['episodes'])
        if traces.setdefault(key,r['trace_sha256'])!=r['trace_sha256']:
            raise ValueError('unpaired inputs')


def aggregate(rows):
    groups={}
    for r in rows:
        t=r['task'];key=(t['stage'],t['spread'],t['background'],t['slots'],t['dt'],t['policy'])
        groups.setdefault(key,[]).append(r)
    return [dict(stage=k[0],spread=k[1],background=k[2],slots=k[3],dt=k[4],policy=k[5],seeds=len(rs),
                 cohort={f:statistics.mean(r['cohort'][f] for r in rs)
                         if all(r['cohort'][f] is not None for r in rs) else None for f in rs[0]['cohort']},
                 observed_wait_per_user_s=statistics.mean(r['diagnostics']['observed_wait_per_user_s'] for r in rs),
                 cancelled=statistics.mean(r['summary']['unified_cancelled_moves'] for r in rs),
                 pending=statistics.mean(r['summary']['unified_pending_moves'] for r in rs),
                 memory_defer_attempts=statistics.mean(r['summary']['memory_defer_attempts'] for r in rs))
            for k,rs in sorted(groups.items())]


def worker(t,directory,identity):
    print('start '+name(t),flush=True)
    row=run_task(t);row['manifest_sha256']=identity
    path=directory/'runs'/(name(t)+'.json')
    publish(path,json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
    print(f"saved {name(t)} mean={row['cohort']['mean_s']} max={row['cohort']['mean_burst_max_s']}",flush=True)
    return str(path)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--execute',action='store_true')
    ap.add_argument('--stage',choices=('all','core','clean','memory','grid'),default='all')
    ap.add_argument('--workers',type=int,choices=(1,2),default=2)
    args=ap.parse_args();planned=tasks(args.stage)
    paths=sorted((ROOT/'sim').glob('*.py'))+[Path(__file__).resolve(),
        ROOT/'scripts/unified_experiment.py',ROOT/'scripts/resume_coordination_diagnosis.py']
    manifest=dict(schema='burst-queue-v1',tasks=planned,python=sys.version,
                  sources={str(p.relative_to(ROOT)):sha(p) for p in paths},
                  purpose='synthetic 8-user same-target burst; not a deployment memory recommendation',
                  primary='mean cohort SIT and per-burst maximum; no p99 claim with 24 events/seed',
                  forecast='FCFS prep-only -> all ongoing work -> common memory admission; always stream',
                  memory='slots * 4096 tokens * configured KV size; model accounting units retained',
                  limits='perfect straight-path CVH; no resident decode GPU contention; constant active generation; '
                         'queue forecasts ignore unknown future arrivals; migration workspace not total VRAM',
                  grid_gate='relative mean difference <=5% against dt=.0625 per policy, otherwise exploratory')
    identity=digest(manifest);directory=ROOT/'sim/results/burst_queue_v1'/identity
    print(f'{len(planned)} runs: {directory}',flush=True)
    if not args.execute:
        print('DRY RUN: no files/simulations');return
    publish_if_identical(directory/'manifest.json',manifest)
    rows,pending=[],[]
    for t in planned:
        path=directory/'runs'/(name(t)+'.json')
        if path.exists():
            row=json.loads(path.read_text());validate([row],[t],identity);rows.append(row)
            print('reuse '+name(t),flush=True)
        else:pending.append(t)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for stage in ('core','clean','memory','grid'):
            fs=[pool.submit(worker,t,directory,identity) for t in pending if t['stage']==stage]
            for f in as_completed(fs):
                rows.append(json.loads(Path(f.result()).read_text()))
                print(f'Collected {len(rows)}/{len(planned)}',flush=True)
    validate(rows,planned,identity)
    for path,expected in manifest['sources'].items():
        if sha(ROOT/path)!=expected:raise ValueError('source changed during execution: '+path)
    publish_if_identical(directory/'report.json',dict(runs=len(rows),seed_means=aggregate(rows)))
    print('Complete: all paired inputs/resources/source hashes checked',flush=True)


if __name__=='__main__':main()
