"""Unified command-line interface for AutoResearch vNext.

Subcommands:
  init            Initialize `.autoresearch/` state from a project spec JSON
  job start|list|status|prune|_run   Async detached job management with mutex, idempotency & watcher guard
  snapshot        Compile `graph.json` and `<100` line `NEXT_RESEARCH_PACKET.md`
  admit           Check hard stagnation cut and pending-audit backpressure before launching a run
  bench           Run Field Benchmark v1 (6 KPIs + 2 anti-gaming traps) over a time window
  verify-submit   Run clean-Git, frozen-file SHA-256, and quota pre-flight checks
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

from .bench import render_benchmark_markdown, run_field_benchmark
from .job_runner import JobSupervisor
from .ledger import ExperimentLedger, check_candidate_against_frontier
from .models import Proposal
from .rsi_daemon import EventDrivenRSIDaemon, ScientistProposal
from .security import (
    check_submission_quota,
    require_clean_git_snapshot,
    sha256_file,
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

    warnings: List[str] = []
    daily_used = args.daily_used
    if daily_used is None:
        daily_used = 0
        warnings.append("daily_used_not_supplied_defaulted_to_0")
    if args.candidate_score is None and spec.get("frontier_target"):
        warnings.append("candidate_score_not_supplied_frontier_guard_skipped")

    exp_check = None
    if args.exp_id:
        recs = {r.exp_id: r for r in ledger.load_records()}
        rec = recs.get(args.exp_id)
        if rec is None:
            print(json.dumps({"ok": False, "reason": "exp_id_not_found", "exp_id": args.exp_id}, indent=2))
            return 7
        if rec.status != "COMPLETED":
            print(json.dumps({"ok": False, "reason": f"exp_not_completed:{rec.status}", "exp_id": args.exp_id}, indent=2))
            return 7
        if rec.git_commit and not git_snap.commit_sha.startswith(rec.git_commit) and not rec.git_commit.startswith(git_snap.commit_sha):
            print(json.dumps({
                "ok": False,
                "reason": "exp_git_commit_mismatch",
                "exp_id": args.exp_id,
                "exp_commit": rec.git_commit,
                "head_commit": git_snap.commit_sha,
            }, indent=2))
            return 7
        exp_check = {"exp_id": rec.exp_id, "status": rec.status, "git_commit": rec.git_commit}

    artifact_check = None
    if args.artifact:
        art_p = Path(args.artifact)
        if not art_p.is_absolute():
            art_p = (root / art_p).resolve()
        if not art_p.is_file():
            print(json.dumps({"ok": False, "reason": "artifact_missing", "artifact": str(art_p)}, indent=2))
            return 8
        artifact_check = {
            "path": str(art_p),
            "bytes": art_p.stat().st_size,
            "sha256": sha256_file(art_p),
        }

    q = check_submission_quota(
        daily_used=daily_used,
        daily_cap=int(spec.get("daily_submission_cap", 5)),
        total_used=args.total_used,
        total_cap=spec.get("formal_submission_budget_total"),
        active_gpu_slots=args.active_gpu_slots,
        max_gpu_slots=int(spec.get("max_concurrent_gpu_slots", 2)),
        free_gpu_seconds=args.free_gpu_seconds,
        min_gpu_seconds_required=args.min_gpu_seconds,
    )
    f_guard = check_candidate_against_frontier(args.candidate_score, spec)
    allowed = q.allowed and bool(f_guard["allowed"])
    out = {
        "ok": allowed,
        "git_commit": git_snap.commit_sha,
        "git_branch": git_snap.branch,
        "frozen_files_checked": len(frozen),
        "exp_check": exp_check,
        "artifact_check": artifact_check,
        "quota_reason": q.reason,
        "frontier_guard": f_guard,
        "fallback_mode": q.fallback_mode,
        "warnings": warnings,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if not f_guard["allowed"]:
        return 6
    return 0 if q.allowed else 3


def _cmd_admit(args: argparse.Namespace) -> int:
    ledger = ExperimentLedger(Path(args.root))
    prop = Proposal(
        proposal_id=args.proposal_id or f"admit-{args.branch}",
        title=args.title,
        branch=args.branch,
        parent_exp_id=args.parent,
        change_class=args.change_class,
    )
    res = ledger.admit_proposal(prop)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["admitted"] else 4


def _cmd_bench(args: argparse.Namespace) -> int:
    usage_paths = [Path(p) for p in (args.usage_file or [])]
    report = run_field_benchmark(
        Path(args.root),
        window_hours=args.window_hours,
        usage_paths=usage_paths,
        output_tokens_m=args.output_tokens_m,
        chat_turns=args.chat_turns,
        avg_message_chars=args.avg_msg_chars,
        days_to_deadline=args.days_to_deadline,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(render_benchmark_markdown(report))
    return 0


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
            job_kind=args.job_kind,
            allow_watcher=args.allow_watcher,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        action = res.get("action")
        if action == "blocked_watcher_job":
            return 5
        if action == "blocked_resource_busy":
            return 3
        if action == "spawn_failed":
            return 1
        if action == "completed_sync" and (res.get("job") or {}).get("status") != "succeeded":
            return 1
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


def _cmd_rsi(args: argparse.Namespace, trailing_cmd: List[str]) -> int:
    root = Path(args.root).resolve()
    cfg_path = Path(args.config) if args.config else (root / ".rsi_daemon/config.json")
    act = args.rsi_action
    if act == "status":
        st_p = root / ".rsi_daemon/rsi_daemon_status.json"
        if st_p.is_file():
            print(st_p.read_text(encoding="utf-8"))
            return 0
        print(json.dumps({"ok": False, "error": "rsi_daemon_status.json not found"}, indent=2))
        return 1
    if act == "set-sota":
        if args.score is None:
            print(json.dumps({"ok": False, "error": "missing --score"}, indent=2))
            return 2
        ov = EventDrivenRSIDaemon.write_sota_override(
            root,
            score=float(args.score),
            label=args.label or "open_source_sota",
            source_url=args.source_url or "",
            mutation_variants=args.mutation_variants,
        )
        print(json.dumps({"ok": True, "sota_override": ov}, ensure_ascii=False, indent=2))
        return 0
    if act == "enqueue":
        if not trailing_cmd:
            print(json.dumps({"ok": False, "error": "missing command after --"}, indent=2))
            return 2
        deps = [d.strip() for item in (args.depends_on or []) for d in item.split(",") if d.strip()]
        prop = ScientistProposal(
            proposal_id=args.proposal_id or f"sci-{int(args.timeout)}-{args.lineage}",
            lineage_id=args.lineage,
            family=args.family or args.lineage,
            hypothesis=args.hypothesis,
            command=trailing_cmd,
            timeout_seconds=args.timeout,
            track=args.track,
            depends_on=deps,
        )
        qlen = EventDrivenRSIDaemon.enqueue_proposal_file(root, prop)
        print(json.dumps({"ok": True, "queued": qlen, "proposal_id": prop.proposal_id, "track": prop.track}, ensure_ascii=False, indent=2))
        return 0
    if not cfg_path.is_file():
        print(json.dumps({"ok": False, "error": f"config not found: {cfg_path}"}, indent=2))
        return 2
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    daemon = EventDrivenRSIDaemon(root, cfg)
    if act == "step":
        res = daemon.run_one_wave()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if act == "run":
        daemon.run_forever(max_waves=args.max_waves)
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

    p_admit = sub.add_parser("admit", help="Check hard stagnation cut & audit backpressure before a run")
    p_admit.add_argument("--root", default=".")
    p_admit.add_argument("--branch", required=True)
    p_admit.add_argument("--change-class", default="mechanism_adjustment")
    p_admit.add_argument("--proposal-id", default="")
    p_admit.add_argument("--title", default="candidate")
    p_admit.add_argument("--parent", default=None)

    p_bench = sub.add_parser("bench", help="Run Field Benchmark v1 (6 KPIs + 2 anti-gaming traps)")
    p_bench.add_argument("--root", default=".")
    p_bench.add_argument("--window-hours", type=float, default=12.0)
    p_bench.add_argument("--usage-file", action="append", default=[])
    p_bench.add_argument("--output-tokens-m", type=float, default=None)
    p_bench.add_argument("--chat-turns", type=int, default=None)
    p_bench.add_argument("--avg-msg-chars", type=float, default=None)
    p_bench.add_argument("--days-to-deadline", type=float, default=None)
    p_bench.add_argument("--json", action="store_true")

    p_ver = sub.add_parser("verify-submit", help="Pre-flight clean-Git, frozen-file, artifact & quota check")
    p_ver.add_argument("--root", default=".")
    p_ver.add_argument("--daily-used", type=int, default=None)
    p_ver.add_argument("--total-used", type=int, default=0)
    p_ver.add_argument("--active-gpu-slots", type=int, default=0)
    p_ver.add_argument("--free-gpu-seconds", type=float, default=None)
    p_ver.add_argument("--min-gpu-seconds", type=float, default=0.0)
    p_ver.add_argument("--candidate-score", type=float, default=None, help="Optional local verified score checked against frontier_target")
    p_ver.add_argument("--exp-id", default=None, help="Optional experiment ID verified as COMPLETED on current HEAD commit")
    p_ver.add_argument("--artifact", default=None, help="Optional submission artifact path to verify existence & SHA-256")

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
    p_job.add_argument("--job-kind", choices=("compute", "test", "watcher", "io"), default=None)
    p_job.add_argument("--allow-watcher", action="store_true")

    p_rsi = sub.add_parser("rsi", help="Event-driven RSI daemon & evolutionary archive")
    p_rsi.add_argument("rsi_action", choices=("run", "step", "enqueue", "set-sota", "status"))
    p_rsi.add_argument("--root", default=".")
    p_rsi.add_argument("--config", default=None)
    p_rsi.add_argument("--max-waves", type=int, default=None)
    p_rsi.add_argument("--lineage", default="scientist_custom")
    p_rsi.add_argument("--family", default="")
    p_rsi.add_argument("--proposal-id", default="")
    p_rsi.add_argument("--hypothesis", default="")
    p_rsi.add_argument("--timeout", type=int, default=1800)
    p_rsi.add_argument("--track", choices=("native", "sota_fork"), default="native")
    p_rsi.add_argument("--depends-on", action="append", default=[], help="Prerequisite lineage ID(s), e.g. sota_S0_repro")
    p_rsi.add_argument("--score", type=float, default=None)
    p_rsi.add_argument("--label", default="open_source_sota")
    p_rsi.add_argument("--source-url", default="")
    p_rsi.add_argument("--mutation-variants", type=int, default=3)

    args = parser.parse_args(head)
    if args.cmd == "init":
        return _cmd_init(args)
    if args.cmd == "snapshot":
        return _cmd_snapshot(args)
    if args.cmd == "admit":
        return _cmd_admit(args)
    if args.cmd == "bench":
        return _cmd_bench(args)
    if args.cmd == "verify-submit":
        return _cmd_verify_submit(args)
    if args.cmd == "job":
        return _cmd_job(args, tail)
    if args.cmd == "rsi":
        return _cmd_rsi(args, tail)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
