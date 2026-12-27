"""Unified command-line interface for AutoResearch vNext (v0.8.0).

Subcommands:
  init            Initialize `.autoresearch/` state from a project spec JSON
  job start|list|status|prune|_run   Async detached job management with mutex, idempotency & watcher guard
  snapshot        Compile `graph.json` and `<100` line `NEXT_RESEARCH_PACKET.md`
  admit           Check hard stagnation cut, discovery guardrails, and pending-audit backpressure
  bench           Run Field Benchmark v1 (6 KPIs + anti-gaming traps) over a time window
  verify-submit   Run clean-Git, frozen-file SHA-256, and quota pre-flight checks
  rsi             Event-driven RSI daemon & evolutionary archive
  tree            Multi-branch evolutionary tree archive with stepping-stone incubation (v0.8.0)
  ablate          MLE-STAR gap-ablation planner & bottleneck lock (v0.8.0)
  guard           Run discovery guardrails (CV-LB divergence, unscored code churn, first-score SLA) (v0.8.0)
  kb              Negative-knowledge & behavioral rubric store (v0.8.0)
  handoff         Clean session rotation & <120-line stateless handoff brief compiler (v0.8.0)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

from .bench import render_benchmark_markdown, run_field_benchmark
from .guardrails import run_all_discovery_guardrails
from .job_runner import JobSupervisor
from .knowledge import (
    KnowledgeBase,
    KnowledgeEntry,
    SessionHygieneManager,
    compile_clean_session_handoff,
)
from .ledger import ExperimentLedger, check_candidate_against_frontier
from .models import Proposal
from .rsi_daemon import EventDrivenRSIDaemon, ScientistProposal
from .security import (
    check_submission_quota,
    require_clean_git_snapshot,
    sha256_file,
    verify_frozen_files,
)
from .tree_search import EvolutionaryTreeArchive, GapAblationPlanner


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
            branch_kind=args.branch_kind,
            incubation_budget=args.incubation_budget,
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


def _resolve_direction(root: Path, explicit: Optional[str]) -> str:
    if explicit in ("max", "min"):
        return explicit
    spec = ExperimentLedger(root).load_spec()
    d = str(spec.get("metric_direction", "max")).lower()
    return d if d in ("max", "min") else "max"


def _cmd_tree(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    direction = _resolve_direction(root, args.direction)
    arch = EvolutionaryTreeArchive(root, direction=direction, default_incubation_budget=args.incubation_budget)
    act = args.tree_action
    if act == "status":
        print(json.dumps(arch.snapshot(), ensure_ascii=False, indent=2))
        return 0
    if act == "add":
        res = arch.add_node(
            node_id=args.node_id or None,
            parent_id=args.parent_id or None,
            branch_id=args.branch_id,
            branch_kind=args.branch_kind,
            action=args.action,
            hypothesis=args.hypothesis,
            target_component=args.target_component,
            cv_score=args.cv_score,
            online_lb=args.online_lb,
            is_verified=bool(args.verified),
            incubation_budget=args.incubation_budget,
            notes=args.notes,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if act == "sample":
        node = arch.sample_next_parent(branch_kind=args.branch_kind_filter, novelty_weight=args.novelty_weight)
        print(json.dumps(node.to_dict() if node is not None else None, ensure_ascii=False, indent=2))
        return 0
    if act in ("recommend", "allocate"):
        recs = arch.recommend_track_allocation(args.our_lb, args.sota_score, slots=args.slots)
        print(json.dumps(recs, ensure_ascii=False, indent=2))
        return 0
    return 1


def _cmd_ablate(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    direction = _resolve_direction(root, args.direction)
    planner = GapAblationPlanner(root, direction=direction, relative_gap_threshold=args.gap_threshold)
    act = args.ablate_action
    if act == "check":
        res = planner.check_gap_requires_ablation(args.our_lb, args.sota_score, lb_top1=args.lb_top1)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 4 if res.get("ablation_required") else 0
    if act == "record":
        if not args.component or args.baseline is None or args.variant is None:
            print(json.dumps({"ok": False, "error": "record requires --component, --baseline, and --variant"}, indent=2))
            return 2
        res = planner.record_ablation(args.component, args.baseline, args.variant, evidence=args.evidence)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    return 1


def _cmd_guard(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    direction = _resolve_direction(root, args.direction)
    res = run_all_discovery_guardrails(
        root,
        direction=direction,
        max_commits_without_cv=args.max_commits,
        max_lines_without_cv=args.max_lines,
        deadline_minutes=args.deadline_minutes,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 4


def _cmd_kb(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    kb = KnowledgeBase(root)
    act = args.kb_action
    if act == "show":
        print(kb.compile_markdown(max_lines=args.max_lines))
        return 0
    if act in ("record", "add"):
        if not args.entry_id or not args.what_changed:
            print(json.dumps({"ok": False, "error": "record requires --entry-id and --what-changed"}, indent=2))
            return 2
        tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
        entry = KnowledgeEntry(
            entry_id=args.entry_id,
            exp_id=args.exp_id or args.entry_id,
            outcome=args.outcome,
            component=args.component or "general",
            what_changed=args.what_changed,
            evidence=args.evidence,
            falsified_hypothesis=args.falsified,
            behavioral_rubric=args.rubric,
            tags=tags,
        )
        md_path = kb.record(entry)
        print(json.dumps({"ok": True, "entry_id": entry.entry_id, "markdown_path": str(md_path)}, ensure_ascii=False, indent=2))
        return 0
    if act == "check":
        comp_filter = args.component_filter if args.component_filter is not None else args.component
        res = kb.check_proposal_conflict(args.proposal or "", component=comp_filter)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 4 if (args.strict and res["has_conflict"]) else 0
    return 1


def _cmd_handoff(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    mgr = SessionHygieneManager(
        root,
        max_rounds_per_session=args.max_rounds,
        max_session_hours=args.max_hours,
    )
    act = args.handoff_action
    if act == "check":
        res = mgr.should_rotate_session(args.bot_id)
        print(json.dumps({"bot_id": args.bot_id, **res}, ensure_ascii=False, indent=2))
        return 4 if res["rotate"] else 0
    if act == "record-turn":
        res = mgr.record_turn(args.bot_id, produced_cv=bool(args.produced_cv))
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if act == "rotate":
        res = mgr.mark_rotated(args.bot_id, new_session_id=args.session_id)
        brief_path = compile_clean_session_handoff(root, max_lines=args.max_lines)
        print(json.dumps({"ok": True, "brief_path": str(brief_path), "bot": res}, ensure_ascii=False, indent=2))
        return 0
    if act == "compile":
        brief_path = compile_clean_session_handoff(root, max_lines=args.max_lines)
        content = brief_path.read_text(encoding="utf-8")
        if args.print_brief:
            print(content)
        else:
            print(json.dumps({
                "ok": True,
                "brief_path": str(brief_path),
                "lines": len(content.splitlines()),
            }, ensure_ascii=False, indent=2))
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
    p_rsi.add_argument("--branch-kind", choices=("sota_fork", "novel_paradigm", "incumbent_refine", "ablation"), default="incumbent_refine")
    p_rsi.add_argument("--incubation-budget", type=int, default=4)
    p_rsi.add_argument("--depends-on", action="append", default=[], help="Prerequisite lineage ID(s), e.g. sota_S0_repro")
    p_rsi.add_argument("--score", type=float, default=None)
    p_rsi.add_argument("--label", default="open_source_sota")
    p_rsi.add_argument("--source-url", default="")
    p_rsi.add_argument("--mutation-variants", type=int, default=3)

    # v0.8.0: Evolutionary Tree Archive
    p_tree = sub.add_parser("tree", help="Multi-branch evolutionary tree archive with incubation protection")
    p_tree.add_argument("tree_action", choices=("status", "add", "sample", "recommend", "allocate"))
    p_tree.add_argument("--root", default=".")
    p_tree.add_argument("--direction", choices=("max", "min"), default=None)
    p_tree.add_argument("--node-id", default="")
    p_tree.add_argument("--parent-id", default="")
    p_tree.add_argument("--branch-id", default="main")
    p_tree.add_argument("--branch-kind", choices=("sota_fork", "novel_paradigm", "incumbent_refine", "ablation"), default="incumbent_refine")
    p_tree.add_argument("--branch-kind-filter", choices=("sota_fork", "novel_paradigm", "incumbent_refine", "ablation"), default=None)
    p_tree.add_argument("--action", choices=("draft", "debug", "improve", "ablate"), default="improve")
    p_tree.add_argument("--hypothesis", default="")
    p_tree.add_argument("--target-component", default="general")
    p_tree.add_argument("--cv-score", type=float, default=None)
    p_tree.add_argument("--online-lb", type=float, default=None)
    p_tree.add_argument("--verified", action="store_true")
    p_tree.add_argument("--incubation-budget", type=int, default=4)
    p_tree.add_argument("--novelty-weight", type=float, default=0.35)
    p_tree.add_argument("--our-lb", type=float, default=None)
    p_tree.add_argument("--sota-score", type=float, default=None)
    p_tree.add_argument("--slots", type=int, default=3)
    p_tree.add_argument("--notes", default="")

    # v0.8.0: MLE-STAR Gap-Ablation Planner
    p_abl = sub.add_parser("ablate", help="MLE-STAR component ablation gate & bottleneck lock")
    p_abl.add_argument("ablate_action", choices=("check", "record"))
    p_abl.add_argument("--root", default=".")
    p_abl.add_argument("--direction", choices=("max", "min"), default=None)
    p_abl.add_argument("--gap-threshold", type=float, default=0.03)
    p_abl.add_argument("--our-lb", type=float, default=None)
    p_abl.add_argument("--sota-score", type=float, default=None)
    p_abl.add_argument("--lb-top1", type=float, default=None)
    p_abl.add_argument("--component", default="")
    p_abl.add_argument("--baseline", type=float, default=None)
    p_abl.add_argument("--variant", type=float, default=None)
    p_abl.add_argument("--evidence", default="")

    # v0.8.0: Discovery Guardrails
    p_grd = sub.add_parser("guard", help="Run CV-LB divergence, unscored code churn & first-score guardrails")
    p_grd.add_argument("guard_action", nargs="?", choices=("check",), default="check")
    p_grd.add_argument("--root", default=".")
    p_grd.add_argument("--direction", choices=("max", "min"), default=None)
    p_grd.add_argument("--max-commits", type=int, default=5)
    p_grd.add_argument("--max-lines", type=int, default=3000)
    p_grd.add_argument("--deadline-minutes", type=float, default=30.0)

    # v0.8.0: Negative-Knowledge Base
    p_kb = sub.add_parser("kb", help="Structured negative-knowledge & behavioral rubric store")
    p_kb.add_argument("kb_action", choices=("record", "add", "show", "check"))
    p_kb.add_argument("--root", default=".")
    p_kb.add_argument("--entry-id", default="")
    p_kb.add_argument("--exp-id", default="")
    p_kb.add_argument("--outcome", choices=("PROVEN_GAIN", "REFUTED", "INCONCLUSIVE", "INFRA_LESSON"), default="REFUTED")
    p_kb.add_argument("--component", default=None)
    p_kb.add_argument("--component-filter", default=None)
    p_kb.add_argument("--what-changed", default="")
    p_kb.add_argument("--evidence", default="")
    p_kb.add_argument("--falsified", default="")
    p_kb.add_argument("--rubric", default="")
    p_kb.add_argument("--tags", default="")
    p_kb.add_argument("--proposal", default="")
    p_kb.add_argument("--strict", action="store_true")
    p_kb.add_argument("--max-lines", type=int, default=80)

    # v0.8.0: Clean Session Hygiene & Stateless Handoff
    p_ho = sub.add_parser("handoff", help="Session rotation checker & <120-line FRESH_SESSION_BRIEF compiler")
    p_ho.add_argument("handoff_action", choices=("check", "compile", "rotate", "record-turn"))
    p_ho.add_argument("--root", default=".")
    p_ho.add_argument("--bot-id", default="default-bot")
    p_ho.add_argument("--session-id", default="")
    p_ho.add_argument("--produced-cv", action="store_true")
    p_ho.add_argument("--max-rounds", type=int, default=12)
    p_ho.add_argument("--max-hours", type=float, default=6.0)
    p_ho.add_argument("--max-lines", type=int, default=120)
    p_ho.add_argument("--print-brief", action="store_true")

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
    if args.cmd == "tree":
        return _cmd_tree(args)
    if args.cmd == "ablate":
        return _cmd_ablate(args)
    if args.cmd == "guard":
        return _cmd_guard(args)
    if args.cmd == "kb":
        return _cmd_kb(args)
    if args.cmd == "handoff":
        return _cmd_handoff(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
