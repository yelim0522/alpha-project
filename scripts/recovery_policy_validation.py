"""Prepare 270 paired runs: Pallas / CPU-only Full / Full + recovery split.

Dry-run default. 8/16/36 users + 2 prior recoveries, 8192 model MB,
30 fresh seeds 9801..9830, one burst and 900s drain. No automatic adoption.
"""
import argparse
import json
import math
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import external_policy_pilot as pilot
from compact_forecast import SharedGrowthFull
from queue_split_candidate import QueueSplitFull
from recovery_split_pilot import check as check_split_records
from final_policy_experiment import experiment_lock, publish_csv, accept_pair

ROOT=pilot.ROOT
COHORTS=(8,16,36)
SEEDS=tuple(range(9801,9831))
POLICIES=('pallas','full','recovery')
LABELS={'pallas':'Pallas-aligned approximation',
        'full':'Full: CPU-only compact replay + shared growth',
        'recovery':'Full + queue-aware recovery split (candidate)'}
IMPLEMENTATIONS={'pallas':'PallasAligned','full':'SharedGrowthFull','recovery':'QueueSplitFull'}
RESULT_ROOT='sim/results/recovery_policy_validation_v1'
MAIN_FACTORY=pilot.make_policy
T95=2.045229642132703


def tasks():
    result=[]
    for n in COHORTS:
        for i,s in enumerate(SEEDS):
            order=POLICIES[i%3:]+POLICIES[:i%3]
            result.extend(dict(stage='recovery-validation',cohort=n,spread=1.,background=2,
                slots=8,seed=s,policy=p,dt=.0625,episodes=1,seconds=900) for p in order)
    return result


def make_policy(key,cfg):
    pilot.validate_main_config(cfg)
    if key=='recovery':return QueueSplitFull()
    # Freeze the original 270-run CPU-only control after default adoption.
    if key=='full':return SharedGrowthFull(level='memory')
    if key not in ('pallas','full'):raise ValueError('unknown validation policy')
    policy=MAIN_FACTORY(key,cfg)
    if type(policy).__name__!=IMPLEMENTATIONS[key]:raise ValueError('unexpected default policy')
    return policy


def make_manifest(planned):
    m=pilot.make_manifest(planned)
    for name in ('recovery_policy_validation.py','queue_split_candidate.py','recovery_split_pilot.py',
                 'compact_full_pilot.py','admission_cost_probe.py','final_policy_experiment.py'):
        p=ROOT/'scripts'/name;m['sources'][str(p.relative_to(ROOT))]=pilot.base.sha(p)
    m.update(schema='recovery-policy-validation-v1',scope=__doc__,labels=LABELS,
        implementations=IMPLEMENTATIONS,seed_protocol='9801..9830, 30 new paired seeds',
        full_implementation=SharedGrowthFull.implementation_variant,
        recovery_fractions=list(QueueSplitFull.fractions),
        recovery_min_saving_model_mb=QueueSplitFull.min_saving_mb,
        guard='All jobs and unstarted plans KNOWN at the boundary must finish no later '
              'than the unmodified whole-batch replay; no pending; same completed sets; '
              '>=1 model MB saving. Unknown future jobs/prediction changes NOT guaranteed.',
        cost='Same live GPU/link/memory service. Replaced bytes become GPU work; reservation unchanged.',
        pairing='Identical cohort/seed input across three policies; cohorts are NOT nested samples',
        timing='Serial simulator process CPU/wall, rotated policy order; NOT deployment latency/energy',
        statistics='30 paired seed differences; pointwise t95 df29, no multiple-testing correction; '
                   'no p99. Incomplete pairs disable superiority summaries.',
        adoption='Manual review only; no agreed practical noninferiority margin or automatic adoption',
        control_scope='Full-only mechanism ablation; Pallas has original common recovery rule. '
                      'For a temporal-coordination claim, also test Pallas with the same new recovery rule.',
        preservation='New root/source hash; do not reuse historical timing or overwrite old results')
    return m


def run_task(task):
    instances=[];timing={};original_run=pilot.run_unified_policy
    def factory(key,cfg):
        p=make_policy(key,cfg);instances.append(p);return p
    def run(*a,**kw):
        cpu,wall=time.process_time(),time.perf_counter()
        try:return original_run(*a,**kw)
        finally:timing.update(cpu_s=time.process_time()-cpu,wall_s=time.perf_counter()-wall)
    with patch.object(pilot,'make_policy',factory),patch.object(pilot,'run_unified_policy',run):
        raw=pilot.run_task(task)
    p=instances[0]
    raw.update(policy_label=LABELS[task['policy']],implementation=type(p).__name__,timing=timing,
        forecast_calls=getattr(p,'forecast_calls',0),snapshot_count=getattr(p,'snapshot_count',0),
        split_forecasts=getattr(p,'split_forecasts',0),split_choices=len(getattr(p,'split_records',[])))
    return json.loads(json.dumps(raw))


def validate_record(r,t,identity):
    pilot.validate([r],[t],identity)
    if r['implementation']!=IMPLEMENTATIONS[t['policy']] or r['policy_label']!=LABELS[t['policy']]:
        raise ValueError('policy identity mismatch')
    if any(not math.isfinite(r['timing'][k]) or r['timing'][k]<0 for k in ('cpu_s','wall_s')):
        raise ValueError('invalid timing')
    for key in ('forecast_calls','snapshot_count','split_forecasts','split_choices'):
        if type(r[key]) is not int or r[key]<0:raise ValueError('invalid counter')
    if t['policy']!='recovery':
        if r['external_events'] or r['split_forecasts'] or r['split_choices']:
            raise ValueError('recovery candidate leaked into control')
    else:
        if len(r['external_events'])!=r['split_choices']:raise ValueError('split count mismatch')
        check_split_records(r)
        seen=set()
        for e in r['external_events']:
            key=tuple(e['key'])
            if key in seen or e['event']!='recovery-split':raise ValueError('duplicate/unknown split')
            seen.add(key)
            if e['fraction'] not in QueueSplitFull.fractions:raise ValueError('unexpected split fraction')
            values=[e[k] for k in ('before_gpu_tokens','after_gpu_tokens','before_transfer_mb',
                'after_transfer_mb','replaced_mb','memory_required_mb','reference_mb','chosen_mb')]
            if any(not math.isfinite(x) or x<0 for x in values):raise ValueError('invalid split work')
            if not math.isclose(e['before_transfer_mb']-e['after_transfer_mb'],e['replaced_mb'],abs_tol=1e-7):
                raise ValueError('replacement bytes mismatch')


def load_record(path,t,identity):
    r=pilot.load_record(path,t,identity);validate_record(r,t,identity);return r


def compact(r):
    keys=('task','summary','groups','trace_sha256','timing','forecast_calls','snapshot_count',
          'split_forecasts','split_choices')
    out={k:r[k] for k in keys}
    out['waits']={e['uid']:e['wait_s'] for e in r['events']
                  if e['event']=='complete' and e['kind']=='recovery'}
    return out


def report_tables(rows):
    with patch.object(pilot,'LABELS',LABELS):table=pilot.summary_table(rows)
    for out in table:
        rs=[r for r in rows if (r['task']['cohort'],r['task']['policy'])==(out['cohort_users'],out['policy'])]
        for k in ('cpu_s','wall_s'):
            out['simulator_'+k+'_seed_mean']=statistics.mean(r['timing'][k] for r in rs)
        for k in ('forecast_calls','snapshot_count','split_forecasts','split_choices'):
            out[k+'_seed_mean']=statistics.mean(r[k] for r in rs)
        out['gpu_tokens_seed_mean']=statistics.mean(r['summary']['unified_gpu_tokens'] for r in rs)
    seeds=[]
    for r in rows:
        out=dict(cohort_users=r['task']['cohort'],seed=r['task']['seed'],policy=r['task']['policy'],
            completion_gate_passed=pilot.gate(r),transfer_mb=r['summary']['transfer_mb'],
            gpu_tokens=r['summary']['unified_gpu_tokens'],memory_defer_attempts=r['summary']['memory_defer_attempts'],
            simulator_cpu_s=r['timing']['cpu_s'],simulator_wall_s=r['timing']['wall_s'],
            split_forecasts=r['split_forecasts'],split_choices=r['split_choices'])
        for group in ('cohort','background','all'):
            out.update({group+'_'+k:v for k,v in r['groups'][group].items()})
        seeds.append(out)
    indexed={(r['task']['cohort'],r['task']['seed'],r['task']['policy']):r for r in rows}
    metrics=[(g,k,'s') for g in ('cohort','background','all') for k in ('mean_s','max_s')]
    metrics += [('summary','transfer_mb','model_MB'),('summary','unified_gpu_tokens','tokens'),
                ('summary','memory_defer_attempts','attempts'),('timing','cpu_s','host_CPU_s')]
    paired=[];individual=[]
    for n in sorted({r['task']['cohort'] for r in rows}):
        for candidate,baseline in (('recovery','full'),('full','pallas'),('recovery','pallas')):
            pairs=[(indexed[n,s,candidate],indexed[n,s,baseline]) for s in SEEDS]
            comparison=candidate+'-minus-'+baseline
            for group,k,unit in metrics:
                get=lambda r:r[group][k] if group in ('summary','timing') else r['groups'][group][k]
                valid=all(pilot.gate(a) and pilot.gate(b) and get(a) is not None and get(b) is not None for a,b in pairs)
                xs=[get(a)-get(b) for a,b in pairs] if valid else []
                am=statistics.mean(get(a) for a,b in pairs) if valid else None
                bm=statistics.mean(get(b) for a,b in pairs) if valid else None
                mean=statistics.mean(xs) if valid else None
                half=T95*statistics.stdev(xs)/math.sqrt(len(xs)) if valid and len(xs)==30 else None
                paired.append(dict(cohort_users=n,comparison=comparison,group=group,metric=k,unit=unit,
                    seeds=len(pairs),completion_gate_passed=valid,candidate_mean=am,baseline_mean=bm,
                    mean_difference=mean,ci95_low=mean-half if half is not None else None,
                    ci95_high=mean+half if half is not None else None,
                    percent_change=100*(am/bm-1) if valid and bm else None,
                    candidate_lower_seeds=sum(x<0 for x in xs) if valid else None,
                    equal_seeds=sum(x==0 for x in xs) if valid else None,
                    candidate_higher_seeds=sum(x>0 for x in xs) if valid else None))
            for seed,(a,b) in zip(SEEDS,pairs):
                valid=pilot.gate(a) and pilot.gate(b) and set(a['waits'])==set(b['waits'])
                if not valid:continue
                for uid in sorted(a['waits']):
                    individual.append(dict(cohort_users=n,seed=seed,comparison=comparison,uid=uid,
                        group='cohort' if uid<n else 'background',baseline_wait_s=b['waits'][uid],
                        candidate_wait_s=a['waits'][uid],difference_s=a['waits'][uid]-b['waits'][uid]))
    return table,seeds,paired,individual


def publish_reports(directory,rows,planned,identity):
    for cohorts in [(n,) for n in COHORTS]+[COHORTS]:
        subset=[r for r in rows if r['task']['cohort'] in cohorts]
        expected=[t for t in planned if t['cohort'] in cohorts]
        if not expected or {pilot.base.name(r['task']) for r in subset}!={pilot.base.name(t) for t in expected}:continue
        # Require all 30 seeds of every policy, even when invoked by tests/tools.
        if len(subset)!=len(cohorts)*30*3:continue
        subset.sort(key=lambda r:(r['task']['cohort'],r['task']['seed'],r['task']['policy']))
        tables=report_tables(subset);stem='users_all' if cohorts==COHORTS else 'users_'+str(cohorts[0])
        for suffix,data in zip(('', '_seeds','_paired','_individual_paired'),tables):
            publish_csv(directory/'reports'/(stem+suffix+'.csv'),data)
        pilot.base.publish_if_identical(directory/'reports'/(stem+'.json'),dict(manifest_sha256=identity,
            runs=len(subset),execution_complete=True,completion_gate_passed=all(map(pilot.gate,subset)),
            adoption_decision='not made',rows=tables[0]))
        print('Report:',directory/'reports'/(stem+'.csv'),flush=True)


def execute(directory,planned,selected,m,identity):
    pilot.source_check(m);pilot.base.publish_if_identical(directory/'manifest.json',m)
    for name,sha in m['sources'].items():
        dest=directory/'source_snapshots'/name
        if dest.exists():
            if pilot.base.sha(dest)!=sha:raise ValueError('snapshot mismatch')
        else:pilot.base.publish(dest,(ROOT/name).read_text())
    rows={};paired={}
    with pilot.heartbeat('validating saved runs'):
        for t in planned:
            name=pilot.base.name(t);path=directory/'runs'/(name+'.json')
            if not path.exists():continue
            r=load_record(path,t,identity);accept_pair(r,paired);rows[name]=compact(r)
    print('Resume scan:',len(rows),'saved runs validated.',flush=True)
    for i,t in enumerate(selected,1):
        name=pilot.base.name(t)
        if name in rows:print(f'[{i}/{len(selected)}] reuse {name}',flush=True);continue
        pilot.source_check(m);print(f'[{i}/{len(selected)}] start {name}',flush=True)
        with pilot.heartbeat(name):r=pilot.seal(run_task(t),identity)
        validate_record(r,t,identity);accept_pair(r,paired);pilot.source_check(m)
        pilot.base.publish_if_identical(directory/'runs'/(name+'.json'),r);rows[name]=compact(r)
        print(f'  saved: mean={r["groups"]["cohort"]["mean_s"]}; '
              f'transfer={r["summary"]["transfer_mb"]:.3f}MB; '
              f'gate={"PASS" if pilot.gate(r) else "REVIEW"}',flush=True)
        del r
        if sum(x['task']['cohort']==t['cohort'] for x in rows.values())==90:
            publish_reports(directory,list(rows.values()),planned,identity)
    pilot.source_check(m);publish_reports(directory,list(rows.values()),planned,identity)
    print('Complete:',len(selected),'selected runs saved/validated.',flush=True)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--users',choices=('8','16','36','all'),default='all')
    ap.add_argument('--execute',action='store_true')
    ap.add_argument('--resume',action='store_true',help='completed runs always resume automatically')
    args=ap.parse_args(argv);planned=tasks()
    selected=[t for t in planned if args.users=='all' or t['cohort']==int(args.users)]
    m=make_manifest(planned);identity=pilot.base.digest(m);directory=ROOT/RESULT_ROOT/identity
    print(f'{len(selected)}/270 runs; memory=8192 model MB; users={args.users} + 2 prior recoveries; seeds=9801..9830')
    for key,label in LABELS.items():print(key,'->',label)
    print('Results:',directory)
    if not args.execute:print('DRY RUN: no simulation or result files created. Add --execute to run.');return
    with experiment_lock(directory):execute(directory,planned,selected,m,identity)


if __name__=='__main__':main()
