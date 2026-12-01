"""Step-3 development comparison; dry-run default, immutable automatic resume."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import personal_guard_pilot as previous
from bounded_replan_policy import BoundedReplan, assess, ALLOWANCE, MAX_MOVES, MAX_TRIALS

base, sweep, ROOT = previous.base, previous.sweep, previous.ROOT


def tasks():
    return [dict(t,stage='bounded-replan',policy=p) for t in previous.tasks()
            if t['policy']=='early' for p in ('early','queue-memory','guard','replan')]


def run_task(t):
    if t['policy']=='replan':
        policy = BoundedReplan()
        with patch.object(base,'make_policy',return_value=policy):
            r = sweep.run_task(t)
        r.update(guard_records=[],replan_records=policy.replan_records)
    else:
        r = previous.run_task(t)
        r['replan_records'] = []
    return r


def validate(rows, planned, identity):
    previous.validate(rows,planned,identity)
    for r in rows:
        moves = {}
        if r['task']['policy']!='replan' and r['replan_records']:
            raise ValueError('replan data on control')
        for d in r['replan_records']:
            if len(d['trials'])>MAX_TRIALS or d['extra_forecast_calls']!=len(d['trials'])+1:
                raise ValueError('forecast budget mismatch')
            norm = lambda v:{int(k):x for k,x in v.items()}
            before = dict(finished=norm(d['baseline_finish']))
            for trial in d['trials']:
                check=assess(before,dict(finished=norm(trial['finish'])),
                    norm(d['deadlines']),d['groups'],norm(d['spent_before']),d['dt'])
                if json.loads(json.dumps(check))!=json.loads(json.dumps(trial['check'])):
                    raise ValueError('trial check mismatch')
            change = d['changed']
            if d['status']=='accepted':
                if change is None or not d['degraded_ids']:
                    raise ValueError('invalid acceptance')
                uid=change['uid']
                if uid not in d['eligible_ids'] or uid not in d['retained_ids'] or uid in d['jobs'] or uid in d['new_ids']:
                    raise ValueError('ineligible plan moved')
                if change['before_start']<d['t']+d['dt']-1e-9 or change['after_start']<d['t']-1e-9:
                    raise ValueError('due or past trigger moved')
                check=assess(before,dict(finished=norm(d['selected_finish'])),
                    norm(d['deadlines']),d['groups'],norm(d['spent_before']),d['dt'])
                if not check['ok']:
                    raise ValueError('unsafe acceptance')
                matches=[x for x in d['trials'] if x['uid']==uid and x['start']==change['after_start']]
                if not matches or matches[0]['finish']!=d['selected_finish']:
                    raise ValueError('selected trial mismatch')
                key=(uid,change['session'],change['target'])
                moves[key]=moves.get(key,0)+1
                if moves[key]>MAX_MOVES or change['previous_moves']!=moves[key]-1:
                    raise ValueError('move budget exceeded')
                expected={i:norm(d['spent_before'])[i]+v for i,v in check['harm'].items()}
                if expected!=norm(d['spent_after']) or any(v>ALLOWANCE+1e-9 for v in expected.values()):
                    raise ValueError('cumulative harm accounting mismatch')
            elif change is not None or d['selected_finish']!=d['baseline_finish'] or d['spent_before']!=d['spent_after']:
                raise ValueError('fallback changed state')


def summary_table(rows):
    table=previous.summary_table(rows)
    for out in table:
        rs=[r for r in rows if r['task']['cohort']==out['cohort_users'] and r['task']['policy']==out['policy']]
        ds=[d for r in rs for d in r['replan_records']]
        out.update(replan_batches=len(ds),replan_accepted=sum(d['status']=='accepted' for d in ds),
            replan_failed=sum(d['status']=='no-acceptable-candidate' for d in ds),
            replan_extra_forecast_calls=sum(d['extra_forecast_calls'] for d in ds),
            replan_seconds_seed_mean=sum(d['seconds'] for d in ds)/len(rs))
    return table


def make_manifest(planned):
    m=previous.make_manifest(planned)
    for path in (Path(__file__).resolve(),ROOT/'scripts/bounded_replan_policy.py',ROOT/'scripts/personal_guard_pilot.py'):
        m['sources'][str(path.relative_to(ROOT))]=base.sha(path)
    m.update(schema='bounded-replan-pilot-v1',max_trials=MAX_TRIALS,max_moves=MAX_MOVES,
        labels={'early':'Early','queue-memory':'frozen Full','guard':'step 2 personal guard','replan':'Full + bounded replan'},
        replan='new arrivals + retained forecast degradation >= dt; future retained plans only; one edit per call',
        acceptance='preparation/recovery/all sum and max nonincreasing; total gain >= dt; cumulative positive decision harm <= .25s',
        search='descending predicted wait; now / start-.5 / start+.5 / same-state early; at most 32 trials',
        fallback='keep Full-created new plans and retained plans; log failures',
        limits='local known-work forecasts; unknown arrivals and Full new-plan decisions not bounded; not pure replan ablation; '
               'dt convergence and heldout evaluation pending; planner time excluded from SIT')
    return m


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args(argv)
    planned=tasks();m=make_manifest(planned);identity=base.digest(m)
    directory=ROOT/'sim/results/bounded_replan_pilot_v1'/identity
    print(f'{len(planned)} development runs; {directory}',flush=True)
    if not args.execute:
        print('DRY RUN: no trace, simulation, or result files created.')
        return
    base.publish_if_identical(directory/'manifest.json',m)
    rows=[]
    for i,t in enumerate(planned,1):
        sweep.source_check(m)
        path=directory/'runs'/(base.name(t)+'.json')
        if path.exists():
            r=json.loads(path.read_text());print('reuse '+base.name(t),flush=True)
        else:
            print(f'[{i}/{len(planned)}] start '+base.name(t),flush=True)
            r=run_task(t);r['manifest_sha256']=identity
            validate([r],[t],identity);sweep.source_check(m)
            base.publish(path,json.dumps(r,sort_keys=True,allow_nan=False)+'\n')
        validate([r],[t],identity);rows.append(r)
        g=r['groups']['cohort']
        print(f" mean={g['mean_s']:.4f}; max={g['episode_max_mean_s']:.4f}; replans={sum(d['status']=='accepted' for d in r['replan_records'])}",flush=True)
    validate(rows,planned,identity);sweep.source_check(m)
    report=dict(complete=True,runs=len(rows),rows=summary_table(rows))
    base.publish_if_identical(directory/'report.json',report)
    path=directory/'summary.csv';content=sweep.comparison.csv_text(report['rows'])
    if path.exists():
        if path.read_text()!=content:raise ValueError('CSV differs')
    else:base.publish(path,content)
    print('Complete: '+str(path),flush=True)


if __name__=='__main__':main()
