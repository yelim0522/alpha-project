"""Read stored experiments; generate reproducible Day-4 diagnostic tables.

No simulation. Requires 78 EDF runs, 21 follow-up runs and 36 user-count runs.
The paired-event contributions exactly decompose mean SIT, not p99 or causality.
"""
import bisect
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
from coordination_experiment import csv_text, digest, publish, validate_record
from metrics import percentile


def average(values):
    return statistics.mean(values) if values else None


def event_key(event):
    return tuple(event[k] for k in ("t", "user", "session", "target"))


def event_map(record):
    events = [h for h in record["audit"]["handovers"] if h["mode"] == "migrate"]
    mapped = {event_key(h): h for h in events}
    if len(events) != len(mapped) or len(events) != len(record["audit"]["sit_events_s"]):
        raise ValueError("event matching requires unique, migration-only SIT events")
    return mapped


def admission_index(record):
    result = defaultdict(list)
    for e in record["audit"]["memory_events"]:
        if e["event"] == "admit":
            uid, session, _, target = e["owner"]
            result[uid, session, target].append(e["actual_t"])
    return {k: sorted(v) for k, v in result.items()}


def admitted_at(index, event):
    times = index[event["user"], event["session"], event["target"]]
    # Preparation begins after handovers in a control cycle, so only earlier
    # admissions can supply the current handover.
    pos = bisect.bisect_left(times, event["t"]) - 1
    if pos < 0:
        raise ValueError("prepared handover has no preceding admission")
    return times[pos]


def summarize(record, source):
    metrics, audit, cfg = record["metrics"], record["audit"], record["task"]["config"]
    events = list(event_map(record).values())
    prepared = [h for h in events if h["used_prep"]]
    index = admission_index(record)
    row = dict(source=source, users=cfg["users"], seed=cfg["seed"], policy=record["task"]["policy"]["key"],
               **metrics, **audit["summary"])
    row.update(
        prepared_lead_s=average([h["t"] - admitted_at(index, h) for h in prepared]),
        prepared_prefix_left_tokens=average([h["prefix_remaining"] for h in prepared]),
        prepared_prefix_unfinished_pct=100 * sum(h["prefix_remaining"] > 0 for h in prepared) / len(prepared),
        prepared_unsent_suffix_mb=average([
            max(0, h["suffix_tokens"] * cfg["kv_mb_per_token"] - h["suffix_sent_mb"]) for h in prepared]),
        recovery_tokens_per_event=average([h["recompute_tokens"] for h in events]),
        handover_transfer_mb_per_event=average([h["transfer_mb"] for h in events]),
    )
    return row


def pair_events(early, full, source):
    a, b = event_map(early), event_map(full)
    if a.keys() != b.keys():
        raise ValueError("unmatched events between policies")
    ai, bi = admission_index(early), admission_index(full)
    previous_defer = {
        (e["t"], e["user"], e["session"], e["target"])
        for e in full["audit"]["memory_events"] if e["event"] == "defer"
    }
    cfg = full["task"]["config"]
    groups = defaultdict(list)
    for key in a:
        x, y = a[key], b[key]
        groups[int(x["used_prep"]), int(y["used_prep"])].append((x, y))
    rows = []
    for (e, f), pairs in sorted(groups.items()):
        delta_sum = sum(y["sit_s"] - x["sit_s"] for x, y in pairs)
        delays = [admitted_at(bi, y) - admitted_at(ai, x) for x, y in pairs] if e and f else []
        row = dict(source=source, seed=cfg["seed"], early_prepared=e, full_prepared=f,
                   count=len(pairs), total_events=len(a), delta_sum_s=delta_sum,
                   contribution_to_mean_s=delta_sum / len(a),
                   full_minus_early_start_s=average(delays),
                   full_later_starts=sum(d > 1e-8 for d in delays),
                   full_previous_step_defer_count=sum(
                       (y["t"] - cfg["dt"], y["user"], y["session"], y["target"]) in previous_defer
                       for _, y in pairs),
                   recompute_delta_sum_tokens=sum(y["recompute_tokens"] - x["recompute_tokens"] for x, y in pairs),
                   transfer_delta_sum_mb=sum(y["transfer_mb"] - x["transfer_mb"] for x, y in pairs))
        rows.append(row)
    expected = full["metrics"]["sit_mean_s"] - early["metrics"]["sit_mean_s"]
    if abs(sum(r["contribution_to_mean_s"] for r in rows) - expected) > 1e-9:
        raise ValueError("paired decomposition does not reconcile")
    return rows


def main():
    roots = {"edf": ROOT / "sim/results/edf_diagnosis_v2",
             "base": ROOT / "sim/results/day4_cause_v1/base",
             "capacity": ROOT / "sim/results/day4_cause_v1/capacity",
             "users": ROOT / "sim/results/day4_cause_v1/users"}
    keep, rows = {}, []
    evidence, traces = {}, {}
    for source, directory in roots.items():
        manifest = json.loads((directory / "manifest.json").read_text())
        for name, checksum in manifest["identity"]["source_sha256"].items():
            if hashlib.sha256((ROOT / "sim" / name).read_bytes()).hexdigest() != checksum:
                raise ValueError("source changed: " + name)
        if source != "edf":
            expected_driver = manifest["identity"]["common_config"]["day4_driver_sha256"]
            if hashlib.sha256((ROOT / "scripts/day4_followup.py").read_bytes()).hexdigest() != expected_driver:
                raise ValueError("follow-up driver changed")
        if source == "users":
            expected = manifest["identity"]["common_config"]["day4_users_sha256"]
            if hashlib.sha256((ROOT / "scripts/day4_users.py").read_bytes()).hexdigest() != expected:
                raise ValueError("user-count driver changed")
        keys = list(manifest["identity"]["policies"]) if source != "capacity" else ["early", "full"]
        cases = [(users, seed) for users in ([32, 64, 128] if source == "users" else [192])
                 for seed in range(3)]
        for users, seed in cases:
            for key in keys:
                run_id = f"u{users}_s{seed}_{key}"
                path = directory / "runs" / (run_id + ".json")
                raw = path.read_bytes()
                r = json.loads(raw)
                validate_record(r, r["task"], manifest["fingerprint"])
                if r["task"]["policy"] != manifest["identity"]["policies"][key]:
                    raise ValueError("policy differs from manifest")
                if r["task"]["id"] != run_id:
                    raise ValueError("run id mismatch")
                cfg = r["task"]["config"]
                if cfg["seed"] != seed or cfg["users"] != users:
                    raise ValueError("case mismatch")
                if any(cfg[k] != v for k, v in manifest["identity"]["common_config"].items()
                       if k not in ("day4_driver_sha256", "day4_users_sha256")):
                    raise ValueError("config differs from manifest")
                if traces.setdefault((users, seed), r["trace_sha256"]) != r["trace_sha256"]:
                    raise ValueError("input trace mismatch, including across capacities")
                sits = r["audit"]["sit_events_s"]
                if abs(statistics.mean(sits) - r["metrics"]["sit_mean_s"]) > 1e-9:
                    raise ValueError("raw SIT mean mismatch")
                if percentile(sits, 99) != r["metrics"]["sit_p99_s"]:
                    raise ValueError("raw p99 mismatch")
                evidence[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
                rows.append(summarize(r, source))
                if source in ("base", "capacity") or (source == "edf" and key in (
                        "early_edf_priority", "full_plan-edf_gpu-edf_priority")):
                    keep[source, seed, key] = r
    # Check that the new runner reproduced the stored baseline, without
    # comparing wall-clock observer overhead between simultaneous processes.
    for seed in range(3):
        for new, old in (("early", "early_edf_priority"), ("full", "full_plan-edf_gpu-edf_priority")):
            if keep["base", seed, new]["metrics"] != keep["edf", seed, old]["metrics"]:
                raise ValueError("baseline reproduction mismatch")
    paired = [row for source in ("base", "capacity") for seed in range(3)
              for row in pair_events(keep[source, seed, "early"], keep[source, seed, "full"], source)]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["source"], row["users"], row["policy"]].append(row)
    summary = []
    for (source, users, key), values in sorted(grouped.items()):
        item = dict(source=source, users=users, policy=key, seeds=len(values))
        for field in values[0]:
            if field not in ("source", "policy", "users", "seed") and all(isinstance(r[field], (int, float)) for r in values):
                item[field] = statistics.mean(r[field] for r in values)
        summary.append(item)
    evidence["analysis_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out = ROOT / "sim/results/day4_cause_v1/analysis" / digest(evidence)[:12]
    outputs = {"seeds.csv": csv_text(rows), "summary.csv": csv_text(summary),
               "paired_events.csv": csv_text(paired),
               "evidence.json": json.dumps(evidence, indent=2, sort_keys=True) + "\n"}
    for name, content in outputs.items():
        path = out / name
        if path.exists():
            if path.read_text() != content.replace("\r\n", "\n"):
                raise ValueError("existing analysis differs")
        else:
            publish(path, content)
    print(f"Validated {len(rows)} runs; reproduced 6 baselines; reports: {out}")
    for r in summary:
        if r["source"] != "edf":
            print(r["source"], r["users"], r["policy"],
                  "SIT/p99", round(r["sit_mean_s"], 6), round(r["sit_p99_s"], 6),
                  "prepared%", round(r["prep_rate_pct"], 3),
                  "defer", round(r["memory_defer_attempts"], 1),
                  "lead", round(r["prepared_lead_s"], 3))
    for r in paired:
        print("PAIR", json.dumps(r))


if __name__ == "__main__":
    main()
