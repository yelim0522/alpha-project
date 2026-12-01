"""Verify archived CPU/recovery pilots and export real CSV, without simulation.

The first pilot exporter JSON-encoded text snapshots and summary.csv. These
original artifacts are preserved. Decode snapshots before SHA verification and
write verified_summary.csv alongside the original JSON-string CSV. Current
pilot drivers use raw text exports; no timing or simulation result is rewritten.
"""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import external_policy_pilot as pilot
from admission_cost_probe import semantic_digest
from final_policy_experiment import publish_csv
from recovery_split_pilot import check


def snapshot_bytes(text, expected):
    raw=text.encode()
    if hashlib.sha256(raw).hexdigest()==expected:return raw,False
    decoded=json.loads(text)
    if not isinstance(decoded,str) or hashlib.sha256(decoded.encode()).hexdigest()!=expected:
        raise ValueError('source snapshot checksum mismatch')
    return decoded.encode(),True


def verify(directory):
    m=json.loads((directory/'manifest.json').read_text());identity=directory.name
    if pilot.base.digest(m)!=identity:raise ValueError('manifest mismatch')
    encoded=0
    for name,sha in m['sources'].items():
        _,was_encoded=snapshot_bytes((directory/'source_snapshots'/name).read_text(),sha)
        encoded+=was_encoded
    cpu=m['schema']=='compact-full-pilot-v1'
    if not cpu and m['schema']!='recovery-split-pilot-v1':raise ValueError('unsupported archive')
    arms=('reference','compact','shared') if cpu else ('control','split')
    rows=[];total=0;pair_deltas=[]
    for task in m['tasks']:
        pair=[]
        for arm in arms:
            r=json.loads((directory/'runs'/(pilot.base.name(task)+'_'+arm+'.json')).read_text())
            if (r['record_sha256']!=pilot.base.digest({k:v for k,v in r.items() if k!='record_sha256'})
                or r['manifest_sha256']!=identity or r['arm']!=arm or r['raw']['task']!=task):
                raise ValueError('record identity/checksum mismatch')
            raw=r['raw'];pilot.validate([pilot.seal(raw,identity)],[task],identity)
            if not pilot.gate(raw):raise AssertionError('completion gate')
            if not cpu:check(raw)
            total+=raw['groups']['all']['completed'];rows.append(r);pair.append(r)
            timing=r['measurement']['timing']
            entries=timing.values() if cpu else [timing]
            if any(not math.isfinite(e[k]) or e[k]<0 for e in entries for k in ('cpu_s','wall_s')):
                raise AssertionError('invalid timings')
        if len({r['raw']['trace_sha256'] for r in pair})!=1:raise AssertionError('unpaired inputs')
        if cpu:
            if len({semantic_digest(r['raw']) for r in pair})!=1:raise AssertionError('changed CPU semantics')
        else:
            a,b=(r['raw'] for r in pair)
            out=dict(users=task['cohort'],seed=task['seed'])
            for g in ('cohort','background','all'):
                for k in ('mean_s','max_s'):
                    out[g+'_'+k+'_delta']=b['groups'][g][k]-a['groups'][g][k]
            for k in ('transfer_mb','unified_gpu_tokens','memory_defer_attempts'):
                out[k+'_delta']=b['summary'][k]-a['summary'][k]
            pair_deltas.append(out)
    table=[]
    for n in (8,16,36):
        for arm in arms:
            rs=[r for r in rows if r['raw']['task']['cohort']==n and r['arm']==arm]
            out=dict(users=n,arm=arm,seeds=len(rs))
            if cpu:
                for segment in ('simulator','plan'):
                    for metric in ('cpu_s','wall_s'):
                        out[segment+'_'+metric]=statistics.mean(r['measurement']['timing'][segment][metric] for r in rs)
                out['max_plan_wall_s']=max(c['wall_s'] for r in rs for c in r['measurement']['plan_calls'])
            else:
                for g in ('cohort','background','all'):
                    for k in ('mean_s','max_s'):
                        out[g+'_'+k]=statistics.mean(r['raw']['groups'][g][k] for r in rs)
                for k in ('transfer_mb','unified_gpu_tokens','memory_defer_attempts','memory_violations'):
                    out[k]=statistics.mean(r['raw']['summary'][k] for r in rs)
                out['cpu_s']=statistics.mean(r['measurement']['timing']['cpu_s'] for r in rs)
                out['split_forecasts']=statistics.mean(r['measurement']['split_forecasts'] for r in rs)
                out['split_choices']=statistics.mean(r['measurement']['split_choices'] for r in rs)
            table.append(out)
    if table!=json.loads((directory/'report.json').read_text())['rows']:
        raise AssertionError('report differs from raw records')
    old=(directory/'summary.csv').read_text()
    if old!=pilot.csv_text(table) and json.loads(old)!=pilot.csv_text(table):
        raise AssertionError('original CSV values differ')
    publish_csv(directory/'verified_summary.csv',table)
    if pair_deltas:publish_csv(directory/'verified_pairs.csv',pair_deltas)
    result=dict(manifest_sha256=identity,runs=len(rows),completed_moves=total,
        cancelled=0,pending=0,memory_violations=0,source_snapshots_verified=len(m['sources']),
        json_encoded_snapshots=encoded,exact_cpu_pairs=9 if cpu else None,
        export_note='Original encoded text preserved; verified_summary.csv is raw CSV.',
        verifier_sha256=pilot.base.sha(Path(__file__).resolve()))
    pilot.base.publish_if_identical(directory/'verification.json',result)
    print(json.dumps(result),flush=True)
    return table


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('directory',type=Path)
    args=ap.parse_args();verify(args.directory)


if __name__=='__main__':main()
