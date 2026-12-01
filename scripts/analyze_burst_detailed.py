"""Generate paired per-user diagnostic tables; never overwrite raw runs."""
import argparse
import csv
import io
import json
from pathlib import Path
import statistics as st

import burst_detailed_diagnosis as diag


def csv_text(rows):
    stream=io.StringIO();w=csv.DictWriter(stream,fieldnames=list(rows[0]))
    w.writeheader();w.writerows(rows);return stream.getvalue()


def analyze(rows):
    groups={};pairs={}
    for r in rows:
        t=r['result']['task'];key=(t['stage'],t['slots'],t['dt'])
        groups.setdefault((key,t['policy']),[]).append(r)
        pairs.setdefault((key,t['seed']),{})[t['policy']]=r
    aggregate=[]
    for (key,policy),rs in sorted(groups.items()):
        cases=[c for r in rs for c in r['details']['cases']]
        events=[e for r in rs for e in r['result']['events'] if e['event']=='complete']
        jobs=[j for c in cases for j in c['jobs']]
        background=[e['wait_s'] for e in events if e['uid']>=8]
        decisions=[d for r in rs for d in r['details']['decisions']]
        tradeoffs=[x for r in rs for x in r['details']['tradeoffs']]
        row=dict(stage=key[0],slots=key[1],dt=key[2],policy=policy,seeds=len(rs),events=len(cases),
            mean_sit=st.mean(c['sit'] for c in cases),background_mean_sit=st.mean(background),
            all_mean_sit=st.mean(e['wait_s'] for e in events),
            burst_max_mean=st.mean(r['result']['cohort']['mean_burst_max_s'] for r in rs),
            lead_mean=st.mean(c['lead_s'] for c in cases),
            prefix_ready=sum(c['prefix_ready'] for c in cases),
            no_trigger=sum(c['trigger'] is None for c in cases),
            later_replans=sum(c['explicit_later_replans'] for c in cases),
            plan_delays=sum(c['initial_plan_delay_s'] is not None and c['initial_plan_delay_s']>1e-9 for c in cases),
            predicted_sit_tradeoffs=len(tradeoffs),
            tradeoffs_reduce_externality=sum(x['chosen']['externality']<x['minimum_own_sit']['externality']-1e-9 for x in tradeoffs),
            tradeoffs_reduce_early=sum(x['chosen']['early']<x['minimum_own_sit']['early']-1e-9 for x in tradeoffs),
            forecast_mae_all_plans=diag.mean([abs(c['forecast_error_s']) for c in cases if c['forecast_error_s'] is not None]),
            reservation_surplus_mean=diag.mean([c['reservation_surplus_vs_full_demand_mb'] for c in cases
                if c.get('reservation_surplus_vs_full_demand_mb') is not None]),
            recovery_gpu_tokens_mean=st.mean(c['recovery_gpu_tokens'] for c in cases),
            recovery_transfer_mb_mean=st.mean(c['recovery_transfer_mb'] for c in cases))
        for kind in ('prep','recovery'):
            js=[j for j in jobs if j['kind']==kind]
            for k in ('memory_block_s','memory_attempts','memory_block_episodes','gpu_wait_s',
                      'gpu_service_s','reserved_mb_s','actual_mb_s','sent_mb'):
                row[kind+'_'+k]=sum(j[k] for j in js)
        aggregate.append(row)
    paired=[]
    for (key,seed),ps in sorted(pairs.items()):
        a,b=ps['early']['details']['cases'],ps['queue-memory']['details']['cases']
        bm={(c['episode'],c['uid']):c for c in b}
        for c in a:
            d=bm[(c['episode'],c['uid'])]
            row=dict(stage=key[0],slots=key[1],dt=key[2],seed=seed,episode=c['episode'],uid=c['uid'],arrival=c['arrival'],
                     sit_difference=d['sit']-c['sit'])
            for policy,case in (('early',c),('queue',d)):
                for k in ('sit','trigger','lead_s','prefix_ready','planned_start','predicted_sit','forecast_error_s',
                          'memory_block_s','gpu_wait_s','recovery_gpu_tokens','recovery_transfer_mb',
                          'handover_reserved_mb','handover_full_demand_mb','reservation_surplus_vs_full_demand_mb'):
                    row[policy+'_'+k]=case.get(k)
            paired.append(row)
    return aggregate,paired


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('directory',type=Path);args=ap.parse_args()
    paths=sorted((args.directory/'runs').glob('*.json'))
    rows=[json.loads(p.read_text()) for p in paths]
    if len(rows)!=18 or any(r['reproduction']!='exact summary/events/forecast/input match' for r in rows):
        raise ValueError('expected all 18 verified rows')
    aggregate,paired=analyze(rows)
    identity=diag.exp.digest(dict(script=diag.exp.sha(Path(__file__)),inputs={p.name:diag.exp.sha(p) for p in paths}))
    out=args.directory/'analysis'/identity
    for name,content in (('summary.csv',csv_text(aggregate)),('paired_cases.csv',csv_text(paired))):
        path=out/name
        if path.exists():
            if path.read_text()!=content:raise ValueError('existing analysis differs')
        else:diag.exp.publish(path,content)
    diag.exp.publish_if_identical(out/'summary.json',aggregate)
    print(out)
    for r in aggregate:
        print(r['stage'],r['policy'],'cohort/all/bg',*[round(r[k],4) for k in ('mean_sit','all_mean_sit','background_mean_sit')],
              'mem seconds',round(r['prep_memory_block_s']+r['recovery_memory_block_s'],3),
              'tradeoffs',r['predicted_sit_tradeoffs'])


if __name__=='__main__':main()
