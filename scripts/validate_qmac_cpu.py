"""Eight default-Q-MAC regression checks against immutable final 900-run records.

All six cohorts plus two known individual-wait regressions. No new policy
performance claim: exact equality excludes timing and implementation metadata.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import external_policy_pilot as pilot
from final_policy_experiment import validate_extra, experiment_lock
from admission_cost_probe import semantic_digest
from fast_qmac import FastRecoveryFull

REFERENCE_ID='6f50f0c12092c515965a5f3c32959b5811e4bec765f2c1ba6fb5315a49f12a50'
REFERENCE=pilot.ROOT/'sim/results/final_policy_evaluation_v2'/REFERENCE_ID
CASES={(n,10001) for n in (4,8,12,16,24,36)} | {(36,10003),(36,10046)}


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--execute',action='store_true');args=ap.parse_args(argv)
    old=json.loads((REFERENCE/'manifest.json').read_text())
    if pilot.base.digest(old)!=REFERENCE_ID:raise ValueError('old manifest corrupt')
    for name,sha in old['sources'].items():
        if pilot.base.sha(REFERENCE/'source_snapshots'/name)!=sha:raise ValueError('old source corrupt')
    tasks=[t for t in old['tasks'] if t['policy']=='full' and (t['cohort'],t['seed']) in CASES]
    assert len(tasks)==8
    m=pilot.make_manifest(tasks)
    for name in ('validate_qmac_cpu.py','final_policy_experiment.py','admission_cost_probe.py'):
        p=pilot.ROOT/'scripts'/name;m['sources'][str(p.relative_to(pilot.ROOT))]=pilot.base.sha(p)
    m.update(schema='qmac-cpu-archive-regression-v1',reference=REFERENCE_ID,
        implementation=FastRecoveryFull.implementation_variant,
        equality='all simulator raw fields except elapsed_s; identity/host timing metadata excluded')
    identity=pilot.base.digest(m);directory=pilot.ROOT/'sim/results/qmac_cpu_regression_v1'/identity
    print('8 archived-case regression runs:',directory,flush=True)
    if not args.execute:print('DRY RUN');return
    with experiment_lock(directory):
        pilot.source_check(m);pilot.base.publish_if_identical(directory/'manifest.json',m)
        for name,sha in m['sources'].items():
            dest=directory/'source_snapshots'/name
            if dest.exists():
                if pilot.base.sha(dest)!=sha:raise ValueError('snapshot mismatch')
            else:pilot.base.publish(dest,(pilot.ROOT/name).read_text())
        results=[]
        for i,t in enumerate(tasks,1):
            pilot.source_check(m);stem=pilot.base.name(t)
            ref=pilot.load_record(REFERENCE/'runs'/(stem+'.json'),t,REFERENCE_ID)
            validate_extra(ref,old['implementations'],old['labels'])
            path=directory/'runs'/(stem+'.json')
            if path.exists():current=pilot.load_record(path,t,identity)
            else:
                print(f'[{i}/8] verify default '+stem,flush=True)
                assert type(pilot.make_policy('full',pilot.config(t))) is FastRecoveryFull
                # Normalize integer keys in per-user recovery forecasts before
                # canonical hashing, exactly as the archived final driver did.
                current=pilot.seal(json.loads(json.dumps(pilot.run_task(t))),identity)
            pilot.validate([current],[t],identity)
            raw={k:v for k,v in current.items() if k not in ('record_sha256','manifest_sha256')}
            extras={'implementation','policy_label','timing','split_forecasts','split_choices',
                    'manifest_sha256','record_sha256'}
            if set(ref)-set(raw)!=extras:raise ValueError('unexpected archived fields')
            if semantic_digest(raw)!=semantic_digest({k:ref[k] for k in raw}):
                raise AssertionError('changed simulation result: '+stem)
            if not pilot.gate(current):raise AssertionError('incomplete regression')
            pilot.source_check(m);pilot.base.publish_if_identical(path,current)
            results.append(dict(cohort=t['cohort'],seed=t['seed'],exact_match=True,
                reference_record_sha256=ref['record_sha256'],current_record_sha256=current['record_sha256']))
            print('PASS exact archived equality',flush=True)
        pilot.base.publish_if_identical(directory/'report.json',dict(exact_matches=len(results),rows=results))
        print('Complete:',directory/'report.json',flush=True)


if __name__=='__main__':main()
