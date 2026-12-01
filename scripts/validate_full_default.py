"""Verify historical CPU-only Full against nine immutable pre-adoption records.

Regression check only, NOT new performance evidence. Never rewrites historical
results. Dry-run default; exact match includes all predictions and resource logs.
"""
import argparse
import json
from unittest.mock import patch
from pathlib import Path

import external_policy_pilot as pilot
from admission_cost_probe import semantic_digest
from compact_forecast import SharedGrowthFull

REFERENCE_ID='d0e1e6c3b235bc604bafa956538adc4555542acb1c51b2c627da3eb334b52398'
REFERENCE=pilot.ROOT/'sim/results/lean_full_pilot_v1'/REFERENCE_ID


def unseal(row):
    return {k:v for k,v in row.items() if k not in ('manifest_sha256','record_sha256')}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args(argv)
    reference_manifest=json.loads((REFERENCE/'manifest.json').read_text())
    if pilot.base.digest(reference_manifest)!=REFERENCE_ID:raise ValueError('reference manifest mismatch')
    for name,sha in reference_manifest['sources'].items():
        if pilot.base.sha(REFERENCE/'source_snapshots'/name)!=sha:
            raise ValueError('reference snapshot mismatch: '+name)
    tasks=reference_manifest['tasks']
    if len(tasks)!=9:raise ValueError('expected nine golden cases')
    manifest=pilot.make_manifest(tasks)
    for name in ('validate_full_default.py','admission_cost_probe.py'):
        p=pilot.ROOT/'scripts'/name
        manifest['sources'][str(p.relative_to(pilot.ROOT))]=pilot.base.sha(p)
    manifest.update(schema='full-default-regression-v1',reference_manifest=REFERENCE_ID,
        labels={'full':'queue-memory-v1, all behavior-preserving CPU optimizations ONLY'},
        scope=__doc__,implementation=SharedGrowthFull.implementation_variant,
        pairing='default factory against archived original Full; 8/16/36, seeds 9501..9503',
        equality='all raw fields except elapsed_s and storage identity must match exactly')
    identity=pilot.base.digest(manifest)
    directory=pilot.ROOT/'sim/results/full_default_regression_v1'/identity
    print('9 default Full regression runs: '+str(directory),flush=True)
    if not args.execute:print('DRY RUN: no simulation/files.');return
    pilot.source_check(manifest)
    pilot.base.publish_if_identical(directory/'manifest.json',manifest)
    for name,sha in manifest['sources'].items():
        dest=directory/'source_snapshots'/name
        if dest.exists():
            if pilot.base.sha(dest)!=sha:raise ValueError('source snapshot mismatch')
        else:pilot.base.publish(dest,(pilot.ROOT/name).read_text())
    results=[]
    for i,task in enumerate(tasks,1):
        pilot.source_check(manifest)
        stem=pilot.base.name(task)
        ref=pilot.load_record(REFERENCE/'runs'/(stem+'_original.json'),task,REFERENCE_ID)
        path=directory/'runs'/(stem+'.json')
        if path.exists():
            print(f'[{i}/9] reuse {stem}',flush=True)
            current=pilot.load_record(path,task,identity)
        else:
            print(f'[{i}/9] start default {stem}',flush=True)
            # Historical equality target excludes the newly adopted recovery rule.
            with patch.object(pilot,'make_policy',lambda *args:SharedGrowthFull()):
                raw=pilot.run_task(task)
            current=pilot.seal(raw,identity)
            pilot.validate([current],[task],identity)
            pilot.source_check(manifest)
            pilot.base.publish_if_identical(path,current)
        equal=semantic_digest(unseal(current))==semantic_digest(unseal(ref))
        if not equal or not pilot.gate(current):raise AssertionError('default changed behavior: '+stem)
        results.append(dict(task=task,exact_match=True,reference_record_sha256=ref['record_sha256'],
            current_record_sha256=current['record_sha256'],
            semantic_sha256=semantic_digest(unseal(current)),
            completed=current['groups']['all']['completed']))
        print('  PASS exact match',flush=True)
    pilot.base.publish_if_identical(directory/'report.json',dict(manifest_sha256=identity,
        cases=results,all_exact=True,total_completed=sum(x['completed'] for x in results)))
    print('Complete: '+str(directory/'report.json'),flush=True)


if __name__=='__main__':main()
