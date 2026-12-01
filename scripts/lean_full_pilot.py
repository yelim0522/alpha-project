"""Opt-in sequential Full optimizations, 36 development runs; dry-run default.

Original/lean/lazy must have exactly equal raw semantic records (elapsed time
excluded). Traffic is a NEW policy and is assessed separately, not adopted.
"""
import argparse
import json
import platform
import statistics
from pathlib import Path
from unittest.mock import patch

import external_policy_pilot as pilot
from admission_cost_probe import Timing, semantic_digest
from queue_coordinated import QueueCoordinated
from lean_full import LeanFull, LazyFull, TrafficFull

ARMS={'original':QueueCoordinated,'lean':LeanFull,'lazy':LazyFull,'traffic':TrafficFull}
COHORTS=(8,16,36)
SEEDS=(9501,9502,9503)


def seal_measurement(row,identity):
    # Finished-user maps initially use integer keys. Normalize BEFORE hashing:
    # numeric key order (2,10) differs from reloaded JSON string order ('10','2').
    content=json.loads(json.dumps(dict(row,manifest_sha256=identity)))
    return dict(content,record_sha256=pilot.base.digest(content))


def tasks():
    return [dict(stage='lean-full',cohort=n,spread=1.,background=2,slots=8,
                 seed=s,policy='full',dt=.0625,episodes=1,seconds=900)
            for n in COHORTS for s in SEEDS]


def measure(task,arm):
    timing=Timing();policies=[]
    original_run=pilot.run_unified_policy
    def factory(*args):
        p=ARMS[arm]();policies.append(p)
        # Only plan calls are timed: avoid per-tick instrumentation overhead.
        plan=p._plan_target
        def timed(*args,**kwargs):
            with timing.span('plan',dict(t=args[4])):return plan(*args,**kwargs)
        p._plan_target=timed
        return p
    def run(*args,**kwargs):
        with timing.span('simulator'):return original_run(*args,**kwargs)
    with patch.object(pilot,'make_policy',factory),patch.object(pilot,'run_unified_policy',run):
        raw=pilot.run_task(task)
    p=policies[0]
    pilot.validate([pilot.seal(raw,'local')],[task],'local')
    if not pilot.gate(raw):raise AssertionError('completion gate failed')
    row=dict(task=task,arm=arm,semantic_sha256=semantic_digest(raw),
             trace_sha256=raw['trace_sha256'],groups=raw['groups'],summary=raw['summary'],
             timing=dict(timing.totals),plan_calls=timing.plan_calls,
             forecasts=p.forecast_calls,snapshots=getattr(p,'snapshot_count',round(task['seconds']/task['dt'])),
             traffic_records=getattr(p,'traffic_records',[]))
    return raw,row


def summarize(rows):
    result=[]
    for n in COHORTS:
        for arm in ARMS:
            rs=[r for r in rows if r['task']['cohort']==n and r['arm']==arm]
            out=dict(users=n,arm=arm,seeds=len(rs))
            for k in ('cpu_s','wall_s'):
                for segment in ('simulator','plan'):
                    out[segment+'_'+k]=statistics.mean(r['timing'][segment][k] for r in rs)
            for k in ('forecasts','snapshots'):
                out[k]=statistics.mean(r[k] for r in rs)
            for k in ('transfer_mb','memory_defer_attempts','memory_violations'):
                out[k]=statistics.mean(r['summary'][k] for r in rs)
            for group in ('cohort','background','all'):
                for metric in ('mean_s','max_s'):
                    out[group+'_'+metric]=statistics.mean(r['groups'][group][metric] for r in rs)
            out['changed_choices']=sum(x['changed'] for r in rs for x in r['traffic_records'])
            out['plan_wall_max_s']=max(c['wall_s'] for r in rs for c in r['plan_calls'])
            result.append(out)
    return result


def validate_pair(rows):
    by={r['arm']:r for r in rows}
    if len({r['trace_sha256'] for r in rows})!=1:raise AssertionError('inputs differ')
    if len({by[a]['semantic_sha256'] for a in ('original','lean','lazy')})!=1:
        raise AssertionError('stage 1/2 changed semantics; stop')
    for r in by['traffic']['traffic_records']:
        if not r['changed']:continue
        if r['reference_pending'] or r['chosen_pending']:raise AssertionError('pending choice')
        if set(r['reference_finished'])!=set(r['chosen_finished']):raise AssertionError('missing jobs')
        if any(r['chosen_finished'][u]>t+1e-9 for u,t in r['reference_finished'].items()):
            raise AssertionError('forecast guard failed')
        if r['chosen_mb']>=r['reference_mb']-1e-7:raise AssertionError('not less traffic')
        if r['chosen_cost']>r['reference_cost']+by['traffic']['task']['dt']+1e-12:
            raise AssertionError('objective guard failed')


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--execute',action='store_true')
    args=ap.parse_args(argv);planned=tasks();manifest=pilot.make_manifest(planned)
    for name in ('lean_full.py','lean_full_pilot.py','admission_cost_probe.py','test_lean_full.py'):
        path=pilot.ROOT/'scripts'/name;manifest['sources'][str(path.relative_to(pilot.ROOT))]=pilot.base.sha(path)
    manifest.update(schema='lean-full-pilot-v1',labels={a:c.__name__ for a,c in ARMS.items()},
        scope=__doc__,pairing='four arms, identical trace per cohort/seed; rotate order by seed',
        timing='host process CPU/wall; plan subset of simulator, not added to waits; one timing each',
        guard='all known finishes no later; completed sets equal; no pending; J <= reference J + dt; strictly fewer predicted bytes',
        machine=platform.platform(),seeds=list(SEEDS),cohorts=list(COHORTS),
        preservation='no default or final 900 changes; development only; no p99 claim')
    identity=pilot.base.digest(manifest);directory=pilot.ROOT/'sim/results/lean_full_pilot_v1'/identity
    print('36 runs; results: '+str(directory),flush=True)
    if not args.execute:print('DRY RUN: no files or simulation.');return
    pilot.source_check(manifest);pilot.base.publish_if_identical(directory/'manifest.json',manifest)
    for name,sha in manifest['sources'].items():
        dest=directory/'source_snapshots'/name
        if dest.exists():
            if pilot.base.sha(dest)!=sha:raise ValueError('snapshot mismatch')
        else:pilot.base.publish(dest,(pilot.ROOT/name).read_text())
    allrows=[];number=0
    for task in planned:
        arms=list(ARMS);offset=(task['seed']-SEEDS[0])%len(arms);arms=arms[offset:]+arms[:offset]
        paired=[]
        for arm in arms:
            number+=1;pilot.source_check(manifest)
            stem=pilot.base.name(task)+'_'+arm
            dest=directory/'measurements'/(stem+'.json');rawpath=directory/'runs'/(stem+'.json')
            if dest.exists():
                saved=json.loads(dest.read_text());row={k:v for k,v in saved.items() if k!='record_sha256'}
                if pilot.base.digest(row)!=saved['record_sha256'] or row['manifest_sha256']!=identity:
                    raise ValueError('measurement checksum mismatch')
                raw=pilot.load_record(rawpath,task,identity)
                clean={k:v for k,v in raw.items() if k not in ('manifest_sha256','record_sha256')}
                if row['task']!=task or row['arm']!=arm or semantic_digest(clean)!=row['semantic_sha256']:
                    raise ValueError('saved semantic mismatch')
                print(f'[{number}/36] reuse {stem}',flush=True)
            else:
                if rawpath.exists():raise ValueError('partial run preserved; new directory required')
                print(f'[{number}/36] start {stem}',flush=True)
                raw,row=measure(task,arm);pilot.source_check(manifest)
                pilot.base.publish_if_identical(rawpath,pilot.seal(raw,identity))
                saved=seal_measurement(row,identity)
                row={k:v for k,v in saved.items() if k!='record_sha256'}
                pilot.base.publish_if_identical(dest,saved)
                print(f'  CPU={row["timing"]["simulator"]["cpu_s"]:.3f}s bytes={row["summary"]["transfer_mb"]:.3f}MB',flush=True)
            paired.append(row);allrows.append(row)
        validate_pair(paired);print('  PASS: original/lean/lazy exact semantic match',flush=True)
    table=summarize(allrows)
    pilot.base.publish_if_identical(directory/'report.json',dict(manifest_sha256=identity,
        exact_pairs=len(planned),runs=len(allrows),rows=table))
    content=pilot.csv_text(table);dest=directory/'summary.csv'
    if dest.exists():
        if dest.read_text()!=content:raise ValueError('summary changed')
    else:pilot.base.publish(dest,content)
    print('Complete: '+str(dest),flush=True)


if __name__=='__main__':main()
