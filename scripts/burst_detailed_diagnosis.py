"""Read-only instrumentation of the frozen burst policies, not a policy change.

Default dry-run. Three diagnostic conditions x two policies x three seeds.
Capture actual engine ticks and all planner candidate costs. Assert exact
summary/events/forecast reproduction against frozen 78-run artifacts.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import statistics as st
import sys
from unittest.mock import patch

import burst_experiment as exp
import unified_run
from coordination_policies import trigger_cycle
from fast_qmac import FastRecoveryFull, PlanningMemo
from unified_resources import ResourceEngine, EPS

ROOT = exp.ROOT
REFERENCE = ROOT/'sim/results/burst_queue_v1/9d4611e98e9be3c62028958ab5bf56c50db6f8c6a8a469b3b4d01c99dd769080'


def tasks():
    return [t for t in exp.tasks() if t['policy'] in ('early','queue-memory') and
            ((t['stage']=='core' and t['spread']==1) or t['stage']=='grid' or
             (t['stage']=='memory' and t['slots']==4))]


class Recorder:
    def __init__(self):
        self.ticks, self.decisions, self.controls = [], [], []

    def engine_class(self):
        recorder = self
        class ObservedEngine(ResourceEngine):
            def advance(self, t, dt):
                before = {k:asdict(j) for k,j in self.jobs.items()}
                result = super().advance(t,dt)
                after = {**self.jobs, **{j.key:j for j in result[1]}}
                for k,b in before.items():
                    j = after[k]
                    entry = self.memory.entries.get(k) if self.memory else None
                    recorder.ticks.append(dict(t=t,dt=dt,before=b,after=asdict(j),
                        reservation=asdict(entry) if entry else None,
                        prefill_speed=self.servers[j.target].prefill_speed))
                return result
        return ObservedEngine

    def attach(self, policy):
        original_step = policy.on_step
        def step(t,dt,users,servers,params,predictions,loads,metrics):
            old = {u.id:(u.prep is not None) for u in users}
            old_plans = {k:dict(v) for k,v in getattr(policy,'plans',{}).items()}
            original_step(t,dt,users,servers,params,predictions,loads,metrics)
            for u in users:
                pred = predictions.get(u.id)
                if pred is None or pred.target == u.anchor:
                    continue
                pl = getattr(policy,'plans',{}).get(u.id)
                recorder_row = dict(t=t,dt=dt,uid=u.id,session=u.session,tokens=u.tokens,
                    deadline=pred.t_ho,had_prep=old[u.id],has_prep=u.prep is not None,
                    plan=dict(pl) if pl else None,old_plan=old_plans.get(u.id))
                self.controls.append(recorder_row)
        policy.on_step = step
        if not hasattr(policy,'forecast_records'):
            return
        original_plan = policy._plan_target
        def plan(srv,cands,active,kept,t,dt,params):
            calls=[]
            def capture(plans, forecast_result):
                calls.append((list(plans), forecast_result))
                return forecast_result

            if isinstance(policy, FastRecoveryFull):
                memo_run = PlanningMemo.run
                def observed_memo(memo, plans, *args, **kwargs):
                    return capture(plans, memo_run(memo, plans, *args, **kwargs))
                with patch.object(PlanningMemo, 'run', observed_memo):
                    result = original_plan(srv,cands,active,kept,t,dt,params)
            else:
                forecast_run = policy.forecast.run
                def observed(plans, *args, **kwargs):
                    return capture(plans, forecast_run(plans, *args, **kwargs))
                with patch.object(policy.forecast, 'run', observed):
                    result = original_plan(srv,cands,active,kept,t,dt,params)
            index=0
            for u,pred in sorted(cands,key=lambda x:(x[1].t_ho,x[0].id)):
                if pred.t_ho<=t:
                    continue
                _,base=calls[index];index+=1
                starts={trigger_cycle(pred.t_ho-w,t,dt)
                        for w in policy._windows(min(policy.t_max,pred.t_ho-t))}
                candidates=[]
                for _ in starts:
                    plans,r=calls[index];index+=1
                    p=plans[-1]
                    assert p.uid==u.id
                    sit=max(0,r['finished'].get(u.id,r['end'])-pred.t_ho)
                    early=max(0,pred.t_ho-r['prefix'].get(u.id,pred.t_ho))
                    ext=sum(max(0,r['finished'].get(uid,r['end'])-old)
                            for uid,old in base['finished'].items())
                    candidates.append(dict(start=p.start,sit=sit,early=early,externality=ext,
                        cost=policy.alpha*sit+(1-policy.alpha)*early+policy.beta*ext,
                        predicted_finish=r['finished'].get(u.id),
                        predicted_admission=r['admitted'].get(u.id)))
                chosen=result[0][u.id]
                self.decisions.append(dict(t=t,uid=u.id,session=u.session,
                    deadline=pred.t_ho,tokens=u.tokens,plan=dict(chosen),candidates=candidates))
            assert index==len(calls)
            return result
        policy._plan_target=plan


def mean(xs):
    return st.mean(xs) if xs else None


def reduce_records(recorder, row):
    """Exact memory blocked and FCFS GPU wait; sampled memory occupancy.

    GPU wait = time with pending prefix while admitted minus tokens/rate;
    per-job FCFS rate is either zero or prefill_speed (integer P=4 here).
    Memory area is a boundary trapezoid, not exact sub-event integration.
    Link/GPU overlap means their pending times must NOT be added as SIT.
    """
    jobs={}
    for tick in recorder.ticks:
        b,a=tick['before'],tick['after'];k=tuple(a['key']);dt=tick['dt'];t=tick['t']
        j=jobs.setdefault(k,dict(key=list(k),uid=a['user_id'],session=a['session'],
            kind=a['kind'],release=a['release'],first_admission=None,
            memory_block_s=0.,memory_block_episodes=0,memory_attempts=0,gpu_wait_s=0.,
            gpu_service_s=0.,link_pending_sample_s=0.,gpu_tokens=0.,sent_mb=0.,
            reserved_mb_s=0.,actual_mb_s=0.,peak_reserved_mb=0.,peak_actual_mb=0.,
            previous_blocked=False,last_t=None,prefix_done=None,last_state=None))
        blocked=not a['admitted']
        if blocked:
            j['memory_attempts']+=1;j['memory_block_s']+=dt
            if not j['previous_blocked'] or j['last_t'] is None or t-j['last_t']>dt+EPS:
                j['memory_block_episodes']+=1
        elif j['first_admission'] is None:
            j['first_admission']=t
        j['previous_blocked'],j['last_t']=blocked,t
        dg=a['gpu_done']-b['gpu_done'];dl=a['link_done']-b['link_done']
        j['gpu_tokens']+=dg;j['sent_mb']+=dl
        j['gpu_service_s']+=dg/tick['prefill_speed']
        if not blocked and b['gpu_remaining']>EPS:
            stop=min(t+dt,a['prefix_done_t']) if a['prefix_done_t'] is not None else t+dt
            waiting=stop-t-dg/tick['prefill_speed']
            if waiting < -1e-7:
                raise AssertionError('GPU queue accounting unsupported rate')
            j['gpu_wait_s']+=max(0.,waiting)
        if not blocked and b['link_remaining']>EPS:
            j['link_pending_sample_s']+=dt
        r=tick['reservation']
        if r:
            j['reserved_mb_s']+=r['reserved']*dt
            j['actual_mb_s']+=(b['resident_mb']+a['resident_mb'])*.5*dt
            j['peak_reserved_mb']=max(j['peak_reserved_mb'],r['reserved'])
            j['peak_actual_mb']=max(j['peak_actual_mb'],r['actual'])
        j['prefix_done']=a['prefix_done_t'];j['last_state']=dict(a,reservation=r)
    cases=[]
    for ep in range(row['task']['episodes']):
        for uid in range(row['task']['cohort']):
            lo,hi=ep*60,(ep+1)*60
            ev=[e for e in row['events'] if e['uid']==uid and lo<=e['t']<hi]
            submit=next(e for e in ev if e['event']=='submit')
            done=next(e for e in ev if e['event']=='complete')
            js=[j for j in jobs.values() if j['uid']==uid and lo<=j['release']<hi]
            preps=[j for j in js if j['kind']=='prep']
            controls=[c for c in recorder.controls if c['uid']==uid and lo<=c['t']<hi]
            decisions=[d for d in recorder.decisions if d['uid']==uid and lo<=d['t']<hi]
            prep=preps[0] if preps else None
            decision=decisions[-1] if decisions else None
            candidate=None
            if decision:
                candidate=next(c for c in decision['candidates'] if c['start']==decision['plan']['start'])
            case=dict(episode=ep,uid=uid,arrival=submit['t'],sit=done['wait_s'],
                recovery_gpu_tokens=submit['gpu_tokens'],recovery_transfer_mb=submit['transfer_mb'],
                retained_mb=submit['retained_mb'],trigger=prep['release'] if prep else None,
                lead_s=submit['t']-prep['release'] if prep else 0.,
                prefix_ready=bool(prep and prep['prefix_done'] is not None and prep['prefix_done']<=submit['t']),
                planned_start=decision['plan']['start'] if decision else None,
                initial_plan_delay_s=decision['plan']['start']-decision['t'] if decision else None,
                explicit_later_replans=sum(c['old_plan'] is not None and c['plan'] is not None and
                    c['plan']['start']>c['old_plan']['start']+EPS for c in controls),
                predicted_sit=candidate['sit'] if candidate else None,
                forecast_error_s=done['t']-candidate['predicted_finish']
                    if candidate and candidate['predicted_finish'] is not None else None,
                memory_block_s=sum(j['memory_block_s'] for j in js),
                gpu_wait_s=sum(j['gpu_wait_s'] for j in js),jobs=js)
            if prep:
                case['admission_lag_s']=prep['first_admission']-prep['release'] if prep['first_admission'] is not None else None
                last=prep['last_state'];r=last['reservation']
                case['handover_reserved_mb']=r['reserved'] if r else 0.
                case['handover_materialized_mb']=last['resident_mb']
                # The unused portion still includes work that has NOT finished:
                # do not mislabel all unmaterialized reservation as waste.
                total=submit['retained_mb']+submit['gpu_tokens']*row['config']['kv_mb_per_token']+submit['transfer_mb']
                case['handover_full_demand_mb']=total
                case['reservation_surplus_vs_full_demand_mb']=r['reserved']-total if r else None
            cases.append(case)
    main=[j for j in jobs.values() if j['uid']<row['task']['cohort']]
    summary={}
    for kind in ('prep','recovery'):
        js=[j for j in main if j['kind']==kind]
        summary[kind]={k:sum(j[k] for j in js) for k in
            ('memory_block_s','memory_block_episodes','memory_attempts','gpu_wait_s','gpu_service_s',
             'gpu_tokens','sent_mb','reserved_mb_s','actual_mb_s')}
        summary[kind]['jobs']=len(js)
    summary.update(mean_sit=mean([c['sit'] for c in cases]),
        mean_lead_s=mean([c['lead_s'] for c in cases]),
        prefix_ready=sum(c['prefix_ready'] for c in cases),
        untriggered=sum(c['trigger'] is None for c in cases),
        explicit_later_replans=sum(c['explicit_later_replans'] for c in cases),
        planned_delay_count=sum(c['initial_plan_delay_s'] is not None and c['initial_plan_delay_s']>EPS for c in cases),
        mean_initial_plan_delay_s=mean([c['initial_plan_delay_s'] for c in cases if c['initial_plan_delay_s'] is not None]),
        mean_reservation_surplus_mb=mean([c['reservation_surplus_vs_full_demand_mb'] for c in cases
            if c.get('reservation_surplus_vs_full_demand_mb') is not None]))
    summary['all_plans_forecast_mae_s']=mean([abs(c['forecast_error_s']) for c in cases if c['forecast_error_s'] is not None])
    tradeoffs=[]
    for d in recorder.decisions:
        chosen=next(c for c in d['candidates'] if c['start']==d['plan']['start'])
        fastest=min(d['candidates'],key=lambda c:(c['sit'],c['cost']))
        if chosen['sit']>fastest['sit']+EPS:
            tradeoffs.append(dict(uid=d['uid'],t=d['t'],chosen=chosen,minimum_own_sit=fastest))
    summary['higher_own_sit_selected_count']=len(tradeoffs)
    return dict(summary=summary,cases=cases,tradeoffs=tradeoffs,
                all_jobs=list(jobs.values()),decisions=recorder.decisions,
                controls=recorder.controls,ticks=recorder.ticks)


def run_task(task):
    rec=Recorder()
    original=exp.make_policy
    def factory(key):
        p=original(key);rec.attach(p);return p
    with patch.object(exp,'make_policy',factory), patch.object(unified_run,'ResourceEngine',rec.engine_class()):
        row=exp.run_task(task)
    details=reduce_records(rec,row)
    return dict(result=row,details=details)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--execute',action='store_true')
    args=ap.parse_args()
    sources=sorted((ROOT/'sim').glob('*.py'))+sorted((ROOT/'scripts').glob('*.py'))
    manifest=dict(schema='burst-detailed-v1',tasks=tasks(),python=sys.version,
        sources={str(p.relative_to(ROOT)):exp.sha(p) for p in sources},reference=str(REFERENCE.relative_to(ROOT)),
        purpose='diagnostic reruns; SAME seeds, no holdout or superiority claim; policies unchanged')
    identity=exp.digest(manifest);folder=ROOT/'sim/results/burst_detailed_v1'/identity
    print(f'{len(tasks())} diagnostic reruns: {folder}',flush=True)
    if not args.execute:
        print('DRY RUN');return
    exp.publish_if_identical(folder/'manifest.json',manifest)
    rows=[]
    for i,t in enumerate(tasks(),1):
        path=folder/'runs'/(exp.name(t)+'.json')
        print(f'[{i}/{len(tasks())}] {exp.name(t)}',flush=True)
        r=json.loads(path.read_text()) if path.exists() else run_task(t)
        old=json.loads((REFERENCE/'runs'/(exp.name(t)+'.json')).read_text())
        for key in ('task','config','summary','diagnostics','cohort','trace_sha256','scenario','events','forecast_records','forecast_calls'):
            if json.loads(json.dumps(r['result'][key]))!=old[key]:
                raise AssertionError('instrumentation changed original '+key)
        r['reproduction']='exact summary/events/forecast/input match'
        exp.publish_if_identical(path,r)
        rows.append(dict(task=t,summary=r['details']['summary']))
    for f,h in manifest['sources'].items():
        if exp.sha(ROOT/f)!=h:raise AssertionError('source changed')
    exp.publish_if_identical(folder/'report.json',dict(runs=len(rows),rows=rows))
    print('Complete: exact reproduction and source checks passed',flush=True)


if __name__=='__main__':main()
