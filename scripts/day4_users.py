"""Corrected user-count experiment; fixed EDF and priority recovery for all.

32/64/128 users x four policies x three seeds = 36 new runs. The matched
192-user records already exist in edf_diagnosis_v2 and are reused in analysis.
This is a fair common-scheduler control, not a reproduction of original Pallas.
"""
import hashlib
from pathlib import Path

from day4_followup import ROOT, make_policy, policy_spec
import coordination_experiment as experiment

KEYS = ("p1", "early", "timing", "full")


def main(argv=None):
    parser = experiment.parser()
    parser.description = __doc__
    parser.set_defaults(suite="users", user_counts="32,64,128",
                        output_dir=ROOT / "sim/results/day4_cause_v1/users")
    args = parser.parse_args(argv)
    if args.suite != "users":
        parser.error("use the users suite")
    tasks, common, _ = experiment.prepare(args)
    specs = {key: policy_spec(key, args.early_seconds, args.timing_gap) for key in KEYS}
    for task in tasks:
        task["policy"] = specs[task["policy"]["key"]]
    common["day4_driver_sha256"] = hashlib.sha256((ROOT / "scripts/day4_followup.py").read_bytes()).hexdigest()
    common["day4_users_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(f"Day4 corrected users: {len(tasks)} runs; common EDF + priority + all-recovery-v2")
    if not args.execute:
        print("DRY RUN: no simulation or result files created. Add --execute.")
        return 0
    args.suite = "day4-users"
    experiment.execute(args, tasks, common, specs, policy_factory=make_policy)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
