"""Unified command-line interface for AutoResearch vNext.

Subcommands:
  init            Initialize `.autoresearch/` state from a project spec JSON
  job start|list|status|prune|_run   Async detached job management with mutex & idempotency
  snapshot        Compile `graph.json` and `<100` line `NEXT_RESEARCH_PACKET.md`
  verify-submit   Run clean-Git, frozen-file SHA-256, and quota pre-flight checks
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

from .job_runner import JobSupervisor
from .ledger import ExperimentLedger
from .security import (
    check_submission_quota,
    require_clean_git_snapshot,
    verify_frozen_files,
)


def _cmd_init(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8")) if args.spec else {"project_name": root.name}
    ledger = ExperimentLedger(root)
    ledger.ensure_initialized(spec=spec)
    snap = ledger.build_snapshot()
    print(json.dumps({
        "initialized": str(ledger.state_dir),
        "packet": str(ledger.packet_path),
        "project": snap["project"],
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_snapshot(args: argparse.Namespace) -> int:
    ledger = ExperimentLedger(Path(args.root))
    snap = ledger.build_snapshot()
    if args.json:
        print(json.dumps(snap, ensure_ascii=False, indent=2))
    else:
        print(ledger.packet_path.read_text(encoding="utf-8"))
    return 0


def _cmd_verify_submit(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    ledger = ExperimentLedger(root)
    spec = ledger.load_spec()

    git_snap = require_clean_git_snapshot(root)
    frozen = spec.get("frozen_files", {})
    violations = verify_frozen_files(root, frozen)
    if violations:
        print(json.dumps({"ok": False, "reason": "frozen_files_changed", "violations": violations}, indent=2))
        return 2

    q = check_submission_quota(
        daily_used=args.daily_used,
        daily_cap=int(spec.get("daily_submission_cap", 5)),
        total_used=args.total_used,
        total_cap=spec.get("formal_submission_budget_total"),
        active_gpu_slots=args.active_gpu_slots,
        max_gpu_slots=int(spec.get("max_concurrent_gpu_slots", 2)),
        free_gpu_seconds=args.free_gpu_seconds,
        min_gpu_seconds_required=args.min_gpu_seconds,
    )
    out = {
        "ok": q.allowed,
        "git_commit": git_snap.commit_sha,
        "git_branch": git_snap.branch,
        "frozen_files_checked": len(frozen),
        "quota_reason": q.reason,
        "fallback_mode": q.fallback_mode,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if q.allowed else 3


def _cmd_job(args: argparse.Namespace, trailing_cmd: List[str]) -> int:
    sup = JobSupervisor(Path(args.root))
    act = args.job_action
    if act == "_run":
        rec = sup.run_registered(args.id)
        return 0 if rec.get("status") == "succeeded" else 1
    if act == "start":
        res = sup.start(
            job_id=args.id,
            resource=args.resource,
            command=trailing_cmd,
            title=args.title,
            timeout_seconds=args.timeout,
            exp_id=args.exp_id,
            detached=not args.sync,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if act == "status":
        rec = sup.get(args.id)
        print(json.dumps(rec, ensure_ascii=False, indent=2))
        return 0 if rec is not None else 1
    if act == "list":
        print(json.dumps(sup.list_jobs(), ensure_ascii=False, indent=2))
        return 0
    if act == "prune":
        removed = sup.prune_old_logs(keep_days=args.keep_days)
        print(json.dumps({"pruned_logs": removed}, indent=2))
        return 0
    return 1


def main(argv: Optional[List[str]] = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        cut = raw.index("--")
        head, tail = raw[:cut], raw[cut + 1:]
    else:
        head, tail = raw, []

    parser = argparse.ArgumentParser(prog="autoresearch", description="AutoResearch vNext Unified CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize project state")
    p_init.add_argument("--root", default=".")
    p_init.add_argument("--spec", default=None)

    p_snap = sub.add_parser("snapshot", help="Compile graph.json and NEXT_RESEARCH_PACKET.md")
    p_snap.add_argument("--root", default=".")
    p_snap.add_argument("--json", action="store_true")

    p_ver = sub.add_parser("verify-submit", help="Pre-flight clean-Git, frozen-file & quota check")
    p_ver.add_argument("--root", default=".")
    p_ver.add_argument("--daily-used", type=int, default=0)
    p_ver.add_argument("--total-used", type=int, default=0)
    p_ver.add_argument("--active-gpu-slots", type=int, default=0)
    p_ver.add_argument("--free-gpu-seconds", type=float, default=None)
    p_ver.add_argument("--min-gpu-seconds", type=float, default=0.0)

    p_job = sub.add_parser("job", help="Manage detached background jobs")
    p_job.add_argument("job_action", choices=("start", "status", "list", "prune", "_run"))
    p_job.add_argument("--root", default=".")
    p_job.add_argument("--id", default="")
    p_job.add_argument("--resource", default="")
    p_job.add_argument("--title", default="background-job")
    p_job.add_argument("--exp-id", default=None)
    p_job.add_argument("--timeout", type=int, default=7200)
    p_job.add_argument("--sync", action="store_true")
    p_job.add_argument("--keep-days", type=int, default=7)

    args = parser.parse_args(head)
    if args.cmd == "init":
        return _cmd_init(args)
    if args.cmd == "snapshot":
        return _cmd_snapshot(args)
    if args.cmd == "verify-submit":
        return _cmd_verify_submit(args)
    if args.cmd == "job":
        return _cmd_job(args, tail)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
