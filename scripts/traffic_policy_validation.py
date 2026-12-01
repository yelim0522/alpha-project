"""270 paired runs: Pallas, optimized Full (1+2), traffic candidate (1+2+3).

Dry-run by default. Frozen 8/16/36 users, 8192 model MB, 30 new seeds.
No automatic adoption or p99 claim. Historical datasets are never overwritten.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import external_policy_pilot as pilot
from final_policy_experiment import experiment_lock, publish_csv, accept_pair
from lean_full import TrafficFull
from optimized_coordinated import OptimizedQueueCoordinated

ROOT=pilot.ROOT
COHORTS=(8,16,36)
SEEDS=tuple(range(9701,9731))
POLICIES=('pallas','full','traffic')
LABELS={'pallas':'Pallas-aligned approximation',
        'full':'Full: stages 1+2 CPU optimization',
        'traffic':'Full + traffic selection: stages 1+2+3 (candidate)'}
RESULT_ROOT='sim/results/traffic_policy_validation_v1'
T95_DF29=2.045229642132703
MAIN_FACTORY=pilot.make_policy


def tasks():
    rows=[]
    for n in COHORTS:
        for index,seed in enumerate(SEEDS):
            # Balance host timing order; all three policies get the same trace.
            order=POLICIES[index%3:]+POLICIES[:index%3]
            for policy in order:
                rows.append(dict(stage='traffic-validation',cohort=n,spread=1.,
                    background=2,slots=8,seed=seed,policy=policy,dt=.0625,episodes=1,seconds=900))
    return rows


def make_policy(key,cfg):
    pilot.validate_main_config(cfg)
    if key=='traffic':return TrafficFull()
    # Historical comparison stays on the pre-compact CPU implementation.
    # New recovery-policy validation has a separate driver/root.
    if key=='full':return OptimizedQueueCoordinated(level='memory')
    if key not in ('pallas','full'):raise ValueError('unknown validation policy: '+key)
    return MAIN_FACTORY(key,cfg)


def make_manifest(planned):
    m=pilot.make_manifest(planned)
    for name in ('traffic_policy_validation.py','lean_full.py','final_policy_experiment.py'):
        path=ROOT/'scripts'/name;m['sources'][str(path.relative_to(ROOT))]=pilot.base.sha(path)
    m.update(schema='traffic-policy-validation-v1',labels=LABELS,scope=__doc__,
        seed_protocol='9701..9730, 30 fresh paired seeds; unchanged traffic candidate',
        pairing='same input per cohort/seed across 3 policies; cohorts are not nested samples',
        implementation='pallas=PallasAligned; full=OptimizedQueueCoordinated; traffic=TrafficFull',
        policy_name_note='full/traffic retain queue-memory-v1 internally; task.policy, policy_label and implementation distinguish them',
        guard='traffic: only jobs in reference replay protected; no pending, same completed sets, '
              'no later predicted finishes, objective <= reference+dt, strictly fewer predicted bytes',
        statistics='seed is replicate; 30-seed pointwise 95% t intervals df=29; paired differences; '
                   'no multiplicity correction, no p99 claim; any incomplete pair disables superiority summary',
        adoption='manual review only; acceptable delay margin/minimum traffic benefit NOT yet specified; '
                 'do not infer noninferiority from an insignificant difference',
        timing='serial host process_time/perf_counter over simulator call; not added to user wait; '
               'not physical deployment CPU or energy; rotated order',
        preservation='new result root and source identity; never mix prior 3-seed/50-seed data')
    return m


def run_task(task):
    policies=[];timing={};original_run=pilot.run_unified_policy
    def factory(key,cfg):
        p=make_policy(key,cfg);policies.append(p);return p
    def run(*args,**kwargs):
        wall,cpu=time.perf_counter(),time.process_time()
        try:return original_run(*args,**kwargs)
        finally:timing.update(cpu_s=time.process_time()-cpu,wall_s=time.perf_counter()-wall)
    with patch.object(pilot,'make_policy',factory),patch.object(pilot,'run_unified_policy',run):
        raw=pilot.run_task(task)
    p=policies[0]
    raw.update(policy_label=LABELS[task['policy']],implementation=type(p).__name__,
        timing=timing,forecast_calls=getattr(p,'forecast_calls',0),
        snapshot_count=getattr(p,'snapshot_count',0),traffic_records=getattr(p,'traffic_records',[]))
    # Normalize integer user-map keys before hashing, including multi-digit IDs.
    return json.loads(json.dumps(raw))


def validate_record(row,task,identity):
    pilot.validate([row],[task],identity)
    expected={'pallas':'PallasAligned','full':'OptimizedQueueCoordinated','traffic':'TrafficFull'}
    if row['implementation']!=expected[task['policy']] or row['policy_label']!=LABELS[task['policy']]:
        raise ValueError('policy routing/label mismatch')
    if any(not math.isfinite(row['timing'][k]) or row['timing'][k]<0 for k in ('cpu_s','wall_s')):
        raise ValueError('invalid host timing')
    if task['policy']!='traffic' and row['traffic_records']:
        raise ValueError('traffic selection leaked into control policy')
    for r in row['traffic_records']:
        if not r['changed']:continue
        a,b=r['reference_finished'],r['chosen_finished']
        if (r['reference_pending'] or r['chosen_pending'] or set(a)!=set(b)
            or any(b[u]>t+1e-9 for u,t in a.items())
            or r['chosen_mb']>=r['reference_mb']-1e-7
            or r['chosen_cost']>r['reference_cost']+task['dt']+1e-12):
            raise ValueError('traffic forecast guard violated')


def load_record(path,task,identity):
    r=pilot.load_record(path,task,identity)
    validate_record(r,task,identity)
    return r


def compact(r):
    return {k:r[k] for k in ('task','summary','groups','trace_sha256','timing','forecast_calls','snapshot_count')} | {
        'traffic_changed_choices':sum(x['changed'] for x in r['traffic_records'])}


def interval(xs,valid=True):
    if not valid or len(xs)!=30 or any(x is None or not math.isfinite(x) for x in xs):return None,None
    mean=statistics.mean(xs);half=T95_DF29*statistics.stdev(xs)/math.sqrt(30)
    return mean-half,mean+half


def report_tables(rows):
    with patch.object(pilot,'LABELS',LABELS):table=pilot.summary_table(rows)
    for out in table:
        rs=[r for r in rows if (r['task']['cohort'],r['task']['policy'])==(out['cohort_users'],out['policy'])]
        for metric in ('cpu_s','wall_s'):
            out['simulator_'+metric+'_seed_mean']=statistics.mean(r['timing'][metric] for r in rs)
        for metric in ('forecast_calls','snapshot_count','traffic_changed_choices'):
            out[metric+'_seed_mean']=statistics.mean(r[metric] for r in rs)
    seeds=[]
    for r in rows:
        out=dict(cohort_users=r['task']['cohort'],seed=r['task']['seed'],policy=r['task']['policy'],
                 label=LABELS[r['task']['policy']],completion_gate_passed=pilot.gate(r),
                 transfer_mb=r['summary']['transfer_mb'],memory_defer_attempts=r['summary']['memory_defer_attempts'],
                 simulator_cpu_s=r['timing']['cpu_s'],simulator_wall_s=r['timing']['wall_s'],
                 traffic_changed_choices=r['traffic_changed_choices'])
        for group,metrics in r['groups'].items():out.update({group+'_'+k:v for k,v in metrics.items()})
        seeds.append(out)
    paired=[];indexed={(r['task']['cohort'],r['task']['seed'],r['task']['policy']):r for r in rows}
    metrics=[(g,m,'s') for g in ('cohort','background','all') for m in ('mean_s','max_s')]
    metrics += [('summary','transfer_mb','model_MB'),('summary','memory_defer_attempts','attempts')]
    for n in sorted({r['task']['cohort'] for r in rows}):
        for candidate,baseline in (('traffic','full'),('full','pallas'),('traffic','pallas')):
            pairs=[(indexed[n,s,candidate],indexed[n,s,baseline]) for s in SEEDS]
            for group,metric,unit in metrics:
                get=lambda r:r['summary'][metric] if group=='summary' else r['groups'][group][metric]
                valid=all(pilot.gate(a) and pilot.gate(b) and get(a) is not None and get(b) is not None for a,b in pairs)
                xs=[get(a)-get(b) for a,b in pairs] if valid else []
                low,high=interval(xs,valid)
                am=statistics.mean(get(a) for a,b in pairs) if valid else None
                bm=statistics.mean(get(b) for a,b in pairs) if valid else None
                paired.append(dict(cohort_users=n,comparison=candidate+'-minus-'+baseline,
                    group=group,metric=metric,unit=unit,seeds=len(pairs),completion_gate_passed=valid,
                    candidate_mean=am,baseline_mean=bm,mean_difference=statistics.mean(xs) if valid else None,
                    ci95_low=low,ci95_high=high,percent_change=100*(am/bm-1) if valid and bm else None,
                    candidate_lower_seeds=sum(x<0 for x in xs) if valid else None,
                    equal_seeds=sum(x==0 for x in xs) if valid else None,
                    candidate_higher_seeds=sum(x>0 for x in xs) if valid else None,
                    note='negative favors candidate; pointwise CI, not automatic adoption/noninferiority'))
    return table,seeds,paired


def publish_reports(directory,rows,planned,identity):
    for cohorts in [(n,) for n in COHORTS]+[COHORTS]:
        subset=[r for r in rows if r['task']['cohort'] in cohorts]
        expected=[t for t in planned if t['cohort'] in cohorts]
        if {pilot.base.name(r['task']) for r in subset}!={pilot.base.name(t) for t in expected}:continue
        subset.sort(key=lambda r:(r['task']['cohort'],r['task']['seed'],r['task']['policy']))
        table,seeds,paired=report_tables(subset)
        stem='users_all' if cohorts==COHORTS else 'users_'+str(cohorts[0])
        pilot.base.publish_if_identical(directory/'reports'/(stem+'.json'),dict(manifest_sha256=identity,
            execution_complete=True,runs=len(subset),completion_gate_passed=all(map(pilot.gate,subset)),
            adoption_decision='not made; inspect paired tradeoffs and choose service margins',rows=table))
        for suffix,data in (('',table),('_seeds',seeds),('_paired',paired)):
            publish_csv(directory/'reports'/(stem+suffix+'.csv'),data)
        print('Report: '+str(directory/'reports'/(stem+'.csv')),flush=True)


def execute(directory,planned,selected,manifest,identity):
    pilot.source_check(manifest);pilot.base.publish_if_identical(directory/'manifest.json',manifest)
    for name,sha in manifest['sources'].items():
        dest=directory/'source_snapshots'/name
        if dest.exists():
            if pilot.base.sha(dest)!=sha:raise ValueError('source snapshot mismatch')
        else:pilot.base.publish(dest,(ROOT/name).read_text())
    rows={};paired={}
    with pilot.heartbeat('validating saved runs'):
        for t in planned:
            name=pilot.base.name(t);path=directory/'runs'/(name+'.json')
            if not path.exists():continue
            r=load_record(path,t,identity);accept_pair(r,paired);rows[name]=compact(r)
    print(f'Resume scan: {len(rows)} saved runs validated.',flush=True)
    for i,t in enumerate(selected,1):
        name=pilot.base.name(t)
        if name in rows:print(f'[{i}/{len(selected)}] reuse {name}',flush=True);continue
        pilot.source_check(manifest);print(f'[{i}/{len(selected)}] start {name}',flush=True)
        with pilot.heartbeat(name):r=pilot.seal(run_task(t),identity)
        validate_record(r,t,identity);accept_pair(r,paired);pilot.source_check(manifest)
        pilot.base.publish_if_identical(directory/'runs'/(name+'.json'),r);rows[name]=compact(r)
        g=r['groups']['cohort']
        print(f'  saved: cohort={g["completed"]}/{g["arrivals"]} mean={g["mean_s"]}; '
              f'transfer={r["summary"]["transfer_mb"]:.3f}MB; '
              f'gate={"PASS" if pilot.gate(r) else "REVIEW"}',flush=True)
        del r
        if sum(x['task']['cohort']==t['cohort'] for x in rows.values())==90:
            publish_reports(directory,list(rows.values()),planned,identity)
    pilot.source_check(manifest);publish_reports(directory,list(rows.values()),planned,identity)
    print(f'Complete: {len(selected)} selected runs saved/validated; inspect completion gates before claims.',flush=True)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--users',choices=('8','16','36','all'),default='all')
    ap.add_argument('--execute',action='store_true')
    ap.add_argument('--resume',action='store_true',help='optional: whole saved runs always resume')
    args=ap.parse_args(argv);planned=tasks()
    selected=[t for t in planned if args.users=='all' or t['cohort']==int(args.users)]
    m=make_manifest(planned);identity=pilot.base.digest(m);directory=ROOT/RESULT_ROOT/identity
    print(f'{len(selected)}/270 runs; 8GB (8192 model MB); cohort={args.users} + 2 prior recoveries; seeds=9701..9730',flush=True)
    for key,label in LABELS.items():print(key+' -> '+label)
    print('Results: '+str(directory),flush=True)
    if not args.execute:print('DRY RUN: no simulation or result files. Add --execute to run.');return
    with experiment_lock(directory):execute(directory,planned,selected,m,identity)


if __name__=='__main__':main()
