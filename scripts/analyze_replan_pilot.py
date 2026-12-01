"""Validate the completed 15-run pilot and reproduce its compact summary."""
import hashlib
import json
import statistics

from replan_pilot import ROOT, KEYS, policy_spec
from coordination_experiment import csv_text, digest, publish, validate_record
from metrics import percentile


def main():
    directory = ROOT / "sim/results/replan_pilot_v1"
    manifest = json.loads((directory / "manifest.json").read_text())
    identity = manifest["identity"]
    for name, checksum in identity["source_sha256"].items():
        if hashlib.sha256((ROOT / "sim" / name).read_bytes()).hexdigest() != checksum:
            raise ValueError("sim source changed: " + name)
    for field, file in (("replan_pilot_sha256", "replan_pilot.py"),
                        ("day4_driver_sha256", "day4_followup.py")):
        if hashlib.sha256((ROOT / "scripts" / file).read_bytes()).hexdigest() != identity["common_config"][field]:
            raise ValueError("driver changed: " + file)
    rows, evidence, traces, groups = [], {}, {}, {}
    for seed in range(3):
        for key in KEYS:
            run_id = f"u192_s{seed}_{key}"
            path = directory / "runs" / (run_id + ".json")
            raw = path.read_bytes()
            r = json.loads(raw)
            task = r["task"]
            cfg = task["config"]
            expected = dict(id=run_id, config=cfg, policy=policy_spec(key))
            validate_record(r, expected, manifest["fingerprint"])
            if cfg["users"] != 192 or cfg["seed"] != seed:
                raise ValueError("unexpected pilot case")
            if any(cfg[k] != v for k, v in identity["common_config"].items()
                   if k not in ("replan_pilot_sha256", "day4_driver_sha256")):
                raise ValueError("config mismatch")
            if traces.setdefault(seed, r["trace_sha256"]) != r["trace_sha256"]:
                raise ValueError("input traces differ")
            m = r["metrics"]
            sits = r["audit"]["sit_events_s"]
            if abs(statistics.mean(sits) - m["sit_mean_s"]) > 1e-9 or percentile(sits, 99) != m["sit_p99_s"]:
                raise ValueError("raw SIT summary mismatch")
            if key in ("early", "full", "no-suffix"):
                old_path = ROOT / "sim/results/day4_cause_v1/base/runs" / (run_id + ".json")
                old = json.loads(old_path.read_bytes())
                old_metrics = {k: v for k, v in m.items() if not k.startswith("replan_")}
                if old_metrics != old["metrics"] or r["trace_sha256"] != old["trace_sha256"]:
                    raise ValueError("control reproduction mismatch")
                evidence[str(old_path.relative_to(ROOT))] = hashlib.sha256(old_path.read_bytes()).hexdigest()
            elif m["replan_count"] <= 0:
                raise ValueError("replan intervention was never exercised")
            evidence[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
            row = dict(seed=seed, policy=key, **m, **r["audit"]["summary"])
            rows.append(row)
            groups.setdefault(key, []).append(row)
    summary = []
    for key, values in groups.items():
        item = dict(policy=key, seeds=len(values))
        for field in values[0]:
            if field not in ("seed", "policy") and all(isinstance(v[field], (int, float)) for v in values):
                item[field] = statistics.mean(v[field] for v in values)
        summary.append(item)
    evidence["analysis_sha256"] = hashlib.sha256((ROOT / "scripts/analyze_replan_pilot.py").read_bytes()).hexdigest()
    out = directory / "analysis" / digest(evidence)[:12]
    for name, content in (("seeds.csv", csv_text(rows)), ("summary.csv", csv_text(summary)),
                          ("evidence.json", json.dumps(evidence, indent=2, sort_keys=True) + "\n")):
        path = out / name
        if path.exists():
            if path.read_text() != content.replace("\r\n", "\n"):
                raise ValueError("existing report differs")
        else:
            publish(path, content)
    print(f"Verified 15 runs, 9 exact controls, 6 exercised interventions. Report: {out}")
    for row in summary:
        print(json.dumps({k: row[k] for k in ("policy", "sit_mean_s", "sit_p99_s", "prep_rate_pct",
                         "memory_defer_attempts", "replan_count", "replan_later", "replan_earlier")}))
    by_key = {r["policy"]: r for r in summary}
    for left, right in (("replan-full", "full"), ("replan-stream", "no-suffix"),
                        ("replan-full", "early"), ("replan-stream", "early")):
        print(left, "vs", right, "mean/p99 change %:",
              [100 * (by_key[left][f] / by_key[right][f] - 1) for f in ("sit_mean_s", "sit_p99_s")])


if __name__ == "__main__":
    main()
