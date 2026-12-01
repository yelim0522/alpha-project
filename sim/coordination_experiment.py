"""Prepare/list Day-3 experiments; simulation requires explicit --execute.

From repository root:
  python3 sim/coordination_experiment.py --suite ablation
  python3 sim/coordination_experiment.py --suite ablation --execute
  python3 sim/coordination_experiment.py --suite users --execute --resume

One immutable JSON record is saved after each run. --resume validates settings
and source hashes and reuses matching runs across both suites. No old artifacts
are overwritten. This runner does not perform the Day-5 optimality experiment.
"""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile

from coordination_audit import CoordinationAudit
from coordination_policies import DETAIL, MAIN, make_policy, policy_spec
from run import build_parser as simulation_parser, finalize_cfg
from run import build_servers, precompute_trace, run_policy


ROOT = Path(__file__).resolve().parent
SCHEMA = "coordination-experiment-v1"


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def parser():
    ap = simulation_parser()
    ap.description = __doc__
    ap.formatter_class = argparse.RawDescriptionHelpFormatter
    ap.set_defaults(users=192, seeds=3, memory_mode="reserved")
    ap.add_argument("--suite", choices=("ablation", "users"), default="ablation")
    ap.add_argument("--user-counts", default="32,64,128,192")
    ap.add_argument("--context-min", type=float, default=2000.0)
    ap.add_argument("--context-max", type=float, default=8000.0)
    ap.add_argument("--early-seconds", type=float, default=1.0)
    ap.add_argument("--timing-gap", type=float, default=0.5)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="explicitly run simulations")
    mode.add_argument("--dry-run", action="store_true", help="list only (also the default)")
    ap.add_argument("--resume", action="store_true", help="reuse matching completed runs")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results/coordination_v1")
    return ap


def prepare(args):
    """Validate and describe tasks without generating a trace or running a policy."""
    if args.memory_mode != "reserved":
        raise ValueError("coordination comparison requires --memory-mode reserved")
    if args.controlled or args.ablation or args.alternatives or args.sweep_users:
        raise ValueError("use --suite instead of run.py's controlled/ablation/alternatives/sweep flags")
    if args.pred_candidates != 1 or args.pred_samples != 1:
        raise ValueError("this comparison fixes a single target; hedging is a separate experiment")
    if args.base_seed < 0 or args.seeds < 1 or args.steps < 1 or args.servers < 1:
        raise ValueError("seed must be non-negative; seeds, steps and servers must be positive")
    if not 0 < args.context_min <= args.context_max * 0.7 or not math.isfinite(args.context_max):
        raise ValueError("require 0 < context-min <= 0.7 * context-max (initial trace range)")
    counts = ([args.users] if args.suite == "ablation"
              else [int(s.strip()) for s in args.user_counts.split(",")])
    if not counts or len(set(counts)) != len(counts) or any(n < 1 for n in counts):
        raise ValueError("user counts must be distinct positive integers")
    base_fields = vars(simulation_parser().parse_args([]))
    cfg = argparse.Namespace(**{key: getattr(args, key) for key in base_fields})
    cfg.min_context, cfg.max_context = args.context_min, args.context_max
    finalize_cfg(cfg)
    for key in ("dt", "prefill_speed", "prefill_parallel", "backhaul_bw",
                "kv_mb_per_token", "decode_rate", "speed"):
        if not math.isfinite(getattr(cfg, key)) or getattr(cfg, key) <= 0:
            raise ValueError(key + " must be finite and positive")
    for key in ("activation_serial", "pred_speed_noise", "pred_heading_noise"):
        if not math.isfinite(getattr(cfg, key)) or getattr(cfg, key) < 0:
            raise ValueError(key + " must be finite and non-negative")
    if cfg.group < 1:
        raise ValueError("group must be positive")
    specs = {key: policy_spec(key, args.early_seconds, args.timing_gap) for key in DETAIL}
    keys = DETAIL if args.suite == "ablation" else MAIN
    tasks = []
    for users in counts:
        for seed in range(args.base_seed, args.base_seed + args.seeds):
            settings = dict(vars(cfg), users=users, seed=seed)
            # A run's identity does not depend on how many other seeds are requested.
            settings.pop("base_seed")
            settings.pop("seeds")
            for key in keys:
                tasks.append(dict(id=f"u{users}_s{seed}_{key}", config=settings.copy(),
                                  policy=specs[key]))
    common = dict(vars(cfg))
    for key in ("users", "base_seed", "seeds"):
        common.pop(key)
    return tasks, common, specs


def provenance(common, specs):
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(ROOT.glob("*.py"))}
    workload = common.get("turn_workload")
    identity = dict(schema=SCHEMA, common_config=common, policies=specs,
                    source_sha256=sources, python=sys.version,
                    workload_sha256=hashlib.sha256(Path(workload).read_bytes()).hexdigest()
                                    if workload else None)
    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                           text=True, stderr=subprocess.DEVNULL).strip()
        git_status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT,
                                             text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        git_head, git_status = None, None
    return dict(identity=identity, fingerprint=digest(identity), git_head=git_head,
                git_status=git_status, created_utc=datetime.now(timezone.utc).isoformat(),
                metric_notes={
                    "sit": "migration/settle events only; returns excluded; p99 uses metrics.percentile",
                    "seed_p99": "summary averages per-seed p99; it is not pooled event p99",
                    "streams": "prep_streams_peak excludes analytic handover recovery; peak_streams includes it",
                    "gpu_wait": "sum of unserved eligible prefill tokens / per-request rate; not exact FIFO wait",
                    "memory_wait": "first contiguous defer to admission, conditional on eventual admission",
                    "conversation": "response completion counts unavailable (null) with trace clock",
                    "policy_time": "whole policy.on_step wall time, excludes audit copying and memory service",
                })


def publish(path, text):
    """Publish a complete file exclusively; interrupted writes are not checkpoints."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".pending-", delete=False) as fh:
            name = fh.name
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.link(name, path)  # fail if destination exists; never replace previous runs
    finally:
        if name is not None:
            Path(name).unlink(missing_ok=True)


def publish_json(path, value):
    publish(path, json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def validate_record(record, task, fingerprint):
    if record.get("task") != task or record.get("fingerprint") != fingerprint:
        raise ValueError("checkpoint settings/source mismatch: " + task["id"])
    if record.get("status") != "complete":
        raise ValueError("incomplete checkpoint: " + task["id"])
    validate_metrics(record["metrics"])
    if len(record["audit"]["sit_events_s"]) != record["audit"]["summary"]["sit_event_count"]:
        raise ValueError("checkpoint SIT event count mismatch")
    if task["policy"].get("recovery_counting") == "all-recovery-v2":
        for allocation in record["audit"]["recovery_gpu_allocations"]:
            if (allocation["counting"] != "all-recovery-v2"
                    or allocation["mode"] != task["policy"]["recovery_gpu_mode"]
                    or allocation["counted_recovery_users"] != allocation["gpu_demand_users"]
                    or allocation["v_share"] * allocation["gpu_demand_users"]
                    > allocation["capacity_tokens_s"] + 1e-8):
                raise ValueError("recovery allocation invariant failed")


def validate_metrics(metrics):
    for key, value in metrics.items():
        if isinstance(value, (int, float)) and not math.isfinite(value):
            raise ValueError("non-finite metric: " + key)
    if metrics["memory_violations"] != 0 or metrics["memory_peak_budget_fraction"] > 1 + 1e-9:
        raise ValueError("memory invariant failed")
    if metrics["memory_admissions"] != metrics["memory_releases"]:
        raise ValueError("memory owner leak")
    if metrics["detours"] != 0:
        raise ValueError("detour unexpectedly enabled in core comparison")


def trace_digest(trace):
    h = hashlib.sha256()
    for snapshot, predictions in trace:
        row = dict(snapshot=snapshot,
                   predictions=[(uid, asdict(p)) for uid, p in sorted(predictions.items())])
        h.update(digest(row).encode())
    return h.hexdigest()


def csv_text(rows):
    out = io.StringIO(newline="")
    fields = sorted(set().union(*(row.keys() for row in rows)))
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def report_rows(records):
    rows, groups, by_case = [], {}, {}
    for record in records:
        task = record["task"]
        key, cfg = task["policy"]["key"], task["config"]
        row = dict(users=cfg["users"], seed=cfg["seed"], policy=key,
                   **record["metrics"], **record["audit"]["summary"])
        rows.append(row)
        groups.setdefault((cfg["users"], key), []).append(row)
        by_case[(cfg["users"], cfg["seed"], key)] = row
    summaries, paired = [], []
    for (users, key), values in sorted(groups.items()):
        summary = dict(users=users, policy=key, seeds=len(values))
        for field in values[0]:
            if field in ("users", "seed", "policy"):
                continue
            numbers = [r[field] for r in values]
            if all(isinstance(v, (int, float)) for v in numbers):
                summary[field + "_seed_mean"] = statistics.mean(numbers)
                summary[field + "_seed_sd"] = statistics.stdev(numbers) if len(numbers) > 1 else None
        summaries.append(summary)
    contrasts = [(key, "p1") for key in DETAIL if key != "p1"] + [
        ("p1", "p0"), ("timing", "sticky"), ("timing", "early"),
        ("occupancy", "sticky"), ("social", "occupancy"), ("suffix", "social"),
        ("full", "suffix"), ("full", "timing"), ("full", "no-occupancy"),
        ("full", "no-social"), ("full", "no-suffix"),
    ]
    for users, seed in sorted({(row["users"], row["seed"]) for row in rows}):
        for key, reference in contrasts:
            row, base = by_case.get((users, seed, key)), by_case.get((users, seed, reference))
            if row is None or base is None:
                continue
            comparison = dict(users=users, seed=seed, policy=key, reference=reference)
            for metric in ("sit_mean_s", "sit_p99_s", "prep_streams_peak", "memory_defer_attempts",
                           "memory_unused_reserved_mb_s"):
                comparison[metric + "_delta"] = row[metric] - base[metric]
                comparison[metric + "_ratio"] = row[metric] / base[metric] if base[metric] != 0 else None
            paired.append(comparison)
    return rows, summaries, paired


def execute(args, tasks, common, specs, *, policy_factory=None, report_builder=None):
    policy_factory = policy_factory or make_policy
    report_builder = report_builder or report_rows
    out = args.output_dir.resolve()
    manifest = provenance(common, specs)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        if not args.resume:
            raise ValueError("output already exists; use --resume or a new --output-dir")
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["identity"] != manifest["identity"]:
            raise ValueError("resume refused: code/config/Python changed; choose a new output directory")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("output directory is nonempty without a matching manifest")
        publish_json(manifest_path, manifest)
    records = []
    # Reuse a single trace for all policies at each user-count/seed pair.
    trace, servers, case, trace_hash = None, None, None, None
    expected_hashes = {}
    for index, task in enumerate(tasks, 1):
        path = out / "runs" / (task["id"] + ".json")
        cfg = argparse.Namespace(**task["config"])
        pair = (cfg.users, cfg.seed)
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            validate_record(record, task, manifest["fingerprint"])
            print(f"[{index}/{len(tasks)}] reuse {task['id']}", flush=True)
        else:
            if pair != case:
                print(f"Prepare shared trace: users={cfg.users}, seed={cfg.seed}", flush=True)
                servers = build_servers(cfg, random.Random(cfg.seed + 999))
                trace = precompute_trace(cfg, servers)
                trace_hash = trace_digest(trace)
                case = pair
            print(f"[{index}/{len(tasks)}] start {task['id']}", flush=True)
            policy = policy_factory(task["policy"]["key"], args.early_seconds, args.timing_gap)
            audit = CoordinationAudit()
            result = run_policy(policy, cfg, servers, trace, observer=audit)
            validate_metrics(result)
            result["timing_spacing_fallbacks"] = getattr(policy, "spacing_fallbacks", 0)
            result["timing_spacing_shifts"] = getattr(policy, "spacing_shifts", 0)
            record = dict(status="complete", task=task, fingerprint=manifest["fingerprint"],
                          trace_sha256=trace_hash, metrics=result, audit=audit.export(),
                          git_head=manifest["git_head"], git_status=manifest["git_status"],
                          completed_utc=datetime.now(timezone.utc).isoformat())
            validate_record(record, task, manifest["fingerprint"])
            if pair in expected_hashes and expected_hashes[pair] != trace_hash:
                raise ValueError("paired trace mismatch: " + task["id"])
            publish_json(path, record)
            print(f"  saved: SIT={result['sit_mean_s']:.4f}s, p99={result['sit_p99_s']:.4f}s", flush=True)
        expected = expected_hashes.setdefault(pair, record["trace_sha256"])
        if expected != record["trace_sha256"]:
            raise ValueError("paired trace mismatch: " + task["id"])
        # Keep raw events on disk rather than retaining every policy's event
        # history in memory during the 36/48-run batches.
        checksum = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1024 * 1024), b""):
                checksum.update(block)
        records.append(dict(task=record["task"], metrics=record["metrics"],
                            audit=dict(summary=record["audit"]["summary"]),
                            checkpoint_sha256=checksum.hexdigest()))
    # Immutable reports, identified by the selected task list and checkpoint content.
    report_id = digest(dict(tasks=tasks, records=records))[:12]
    report_dir = out / "reports" / (args.suite + "_" + report_id)
    rows, summaries, paired = report_builder(records)
    for name, data in (("seeds.csv", rows), ("summary.csv", summaries), ("paired.csv", paired)):
        path = report_dir / name
        content = csv_text(data)
        if path.exists():
            if path.read_text(encoding="utf-8") != content.replace("\r\n", "\n"):
                raise ValueError("report content mismatch: " + str(path))
        else:
            publish(path, content)
    print(f"Complete: {len(records)} matched runs. Reports: {report_dir}", flush=True)


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    try:
        tasks, common, specs = prepare(args)
        print(f"suite={args.suite}; {len(tasks)} runs; seeds={args.seeds}; "
              f"context={args.context_min:g}..{args.context_max:g}; memory=reserved")
        print(f"clock={args.conversation_clock}; steps={args.steps}; dt={args.dt}; "
              f"early={args.early_seconds}s; timing-gap={args.timing_gap}s")
        for task in tasks:
            print(f"  {task['id']}: {task['policy']['name']}")
        if not args.execute:
            print("DRY RUN: no trace, simulation, or result files created. Add --execute to run.")
            return 0
        execute(args, tasks, common, specs)
    except (ValueError, OSError, KeyError) as exc:
        ap.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
