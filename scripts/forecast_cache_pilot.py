"""Step 4: paired cache off/on replay equivalence and modest timing diagnosis."""
import argparse
import copy
import json
from pathlib import Path
import statistics
from unittest.mock import patch

import bounded_replan_pilot as previous
from forecast_cache_policy import CachedFull, CachedReplan, MAX_ENTRIES

base,sweep,ROOT=previous.base,previous.sweep,previous.ROOT


def tasks():
    result=[]
    for t in previous.tasks():
        if t['policy'] not in ('queue-memory','replan'):continue
        # Sequential paired runs, alternate order to reduce systematic warmup
        # bias. This is not a repeated isolated performance benchmark.
        order=(False,True) if t['seed']%2 else (True,False)
        result.extend(dict(t,stage='forecast-cache-'+('on' if on else 'off'),cache_enabled=on) for on in order)
    return result


def run_task(t):
    cls=CachedReplan if t['policy']=='replan' else CachedFull
    p=cls(cache_enabled=t['cache_enabled'])
    with patch.object(base,'make_policy',return_value=p):
        r=sweep.run_task(t)
    r.update(guard_records=[],replan_records=getattr(p,'replan_records',[]),
        cache_records=p.cache_records,plan_decisions=p.plan_decisions)
    return r


def semantic(row):
    r=copy.deepcopy(row)
    for k in ('task','manifest_sha256','elapsed_s','cache_records'):
        r.pop(k,None)
    for d in r['replan_records']:
        d.pop('seconds')
    # Normalize serialization keys/tuples; do not round any values or remove
    # candidate order, resource events, failures, decisions or logical calls.
    return json.loads(json.dumps(r))


def validate(rows,planned,identity):
    previous.validate(rows,planned,identity)
    pairs={}
    for r in rows:
        ds=r['cache_records'];on=r['task']['cache_enabled']
        if sum(d['requests'] for d in ds)!=r['forecast_calls']:
            raise ValueError('logical forecast accounting mismatch')
        for d in ds:
            if d['requests']!=d['hits']+d['evaluations'] or not 0<=d['peak_entries']<=MAX_ENTRIES:
                raise ValueError('cache budget/accounting mismatch')
            if not on and (d['hits'] or d['peak_entries'] or d['evictions']):
                raise ValueError('disabled cache retained entries')
        t=r['task'];key=(t['cohort'],t['seed'],t['policy'],t['dt'],t['episodes'])
        ps=pairs.setdefault(key,{})
        if on in ps:raise ValueError('duplicate pair arm')
        ps[on]=r
    for ps in pairs.values():
        if len(ps)==2 and semantic(ps[False])!=semantic(ps[True]):
            raise ValueError('cache changed behavior')


def summary_table(rows):
    out=[]
    for n in sorted({r['task']['cohort'] for r in rows}):
        for policy in ('queue-memory','replan'):
            rs=[r for r in rows if r['task']['cohort']==n and r['task']['policy']==policy]
            if not rs:continue
            result=dict(cohort_users=n,policy=policy,paired_seeds=len(rs)//2)
            for on in (False,True):
                arm=[r for r in rs if r['task']['cache_enabled']==on]
                if not arm:raise ValueError('missing pair arm')
                ds=[d for r in arm for d in r['cache_records']]
                prefix='on_' if on else 'off_'
                result.update({prefix+k:v for k,v in dict(
                    logical_calls=sum(d['requests'] for d in ds),
                    replay_evaluations=sum(d['evaluations'] for d in ds),
                    hits=sum(d['hits'] for d in ds),peak_entries=max(d['peak_entries'] for d in ds),
                    planner_seconds_mean=sum(d['seconds'] for d in ds)/len(arm),
                    elapsed_seconds_mean=statistics.mean(r['elapsed_s'] for r in arm),
                    cohort_mean_s=statistics.mean(r['groups']['cohort']['mean_s'] for r in arm),
                    cohort_episode_max_mean_s=statistics.mean(r['groups']['cohort']['episode_max_mean_s'] for r in arm)).items()})
            result['replay_reduction_pct']=100*(1-result['on_replay_evaluations']/result['off_replay_evaluations'])
            result['planner_time_reduction_pct']=100*(1-result['on_planner_seconds_mean']/result['off_planner_seconds_mean'])
            out.append(result)
    return out


def make_manifest(planned):
    m=previous.make_manifest(planned)
    for path in (Path(__file__).resolve(),ROOT/'scripts/forecast_cache_policy.py',ROOT/'scripts/bounded_replan_pilot.py'):
        m['sources'][str(path.relative_to(ROOT))]=base.sha(path)
    m.update(schema='forecast-cache-pilot-v1',max_cache_entries=MAX_ENTRIES,
        scope='one target _plan_target invocation, unchanged private snapshot; discard on return/exception',
        cache_key='ordered exact PreparationPlan tuple plus horizon; deepcopy values; LRU capacity 128',
        equivalence='all fields incl decisions/trials/events/logical calls except cache diagnostics, measured time and task/manifest',
        timing='serial paired off/on, alternate order by seed; 3 development seeds, no isolated repeated benchmark',
        limits='not a policy change or new efficacy evaluation; time-grid/heldout limits unchanged; no online deadline guarantee')
    return m


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true');args=parser.parse_args(argv)
    planned=tasks();m=make_manifest(planned);identity=base.digest(m)
    directory=ROOT/'sim/results/forecast_cache_pilot_v1'/identity
    print(f'{len(planned)} paired development runs; {directory}',flush=True)
    if not args.execute:
        print('DRY RUN: no trace, simulation, or result files created.');return
    base.publish_if_identical(directory/'manifest.json',m);rows=[]
    for i,t in enumerate(planned,1):
        sweep.source_check(m);path=directory/'runs'/(base.name(t)+'.json')
        if path.exists():
            r=json.loads(path.read_text());print('reuse '+base.name(t),flush=True)
        else:
            print(f'[{i}/{len(planned)}] start '+base.name(t),flush=True)
            r=run_task(t);r['manifest_sha256']=identity
            validate([r],[t],identity);sweep.source_check(m)
            base.publish(path,json.dumps(r,sort_keys=True,allow_nan=False)+'\n')
        rows.append(r);validate(rows,planned[:len(rows)],identity)
        print(f" hits={sum(d['hits'] for d in r['cache_records'])}/{r['forecast_calls']}; mean={r['groups']['cohort']['mean_s']:.6f}",flush=True)
    sweep.source_check(m);report=dict(complete=True,runs=len(rows),rows=summary_table(rows))
    base.publish_if_identical(directory/'report.json',report)
    content=sweep.comparison.csv_text(report['rows']);path=directory/'summary.csv'
    if path.exists():
        if path.read_text()!=content:raise ValueError('CSV differs')
    else:base.publish(path,content)
    print('Complete: '+str(path),flush=True)


if __name__=='__main__':main()
