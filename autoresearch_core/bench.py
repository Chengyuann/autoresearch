"""Field Benchmark v1 — Automated RSI, efficiency, and anti-gaming telemetry evaluator.

Computes six objective KPIs and two anti-gaming circuit breakers directly from
Git history, `.autoresearch/` ledger/job logs, and optional LLM token / chat logs:

  K1 · MSR (15 pts) — Modeling Signal Ratio (modeling lines / total added lines)
  K2 · CYR (20 pts) — Certified Yield Rate (Tier-2 Audit-certified experiments / window runs)
  K3 · ECR (15 pts) — Effective Compute Ratio (compute job time / total job time incl. watchers & tests)
  K4 · TPC (20 pts) — Tokens per Certified Improvement (optional; normalized cleanly if absent)
  K5 · RSI (20 pts) — True-RSI Reuse & Stagnation Escape (non-cloned files + stagnation compliance)
  K6 · CFI (10 pts) — Coordination Friction Index (optional; normalized cleanly if absent)

Anti-Gaming Traps:
  Trap A — Code/test bloat without Tier-2 Audit gain (>15k lines or >30% test ratio & 0 audit gain -> -15 pts)
  Trap B — Zero formal submissions near deadline (<=7d) or no Audit Champion after >=4 completed runs -> cap <= 55
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Dict, List, Optional, Sequence

from .job_runner import classify_job_kind
from .ledger import ExperimentLedger
from .models import SplitTier

CLONE_FILENAME_RE = re.compile(
    r"(?:^|/)(?:(?:verify|watch|study|release|package|publish|harvest|admission|collect|density|preview|assets|test_[a-z_]+)\d{2,}\.py"
    r"|[a-z0-9_]+_v\d+(?:_\d+)+\.py)$",
    re.IGNORECASE,
)

CEREMONY_KEYWORDS = (
    "audit",
    "verify",
    "watch",
    "package",
    "release",
    "publish",
    "receipt",
    "handoff",
    "observe",
    "monitor",
    "progress",
)


def _parse_iso_ts(val: Any) -> Optional[float]:
    if isinstance(val, (int, float)):
        return float(val) / 1000.0 if val > 1e12 else float(val)
    if isinstance(val, str) and val.strip():
        try:
            dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None
    return None


def _classify_file_bucket(rel_path: str) -> str:
    low = rel_path.lower()
    name = Path(low).name
    if "test" in low and low.endswith(".py"):
        return "tests"
    if low.endswith(".md") or low.startswith("docs/"):
        return "docs"
    if low.endswith((".json", ".yaml", ".yml", ".toml", ".jsonl", ".txt", ".cfg", ".ini")):
        return "config_state"
    if low.endswith(".py") and any(k in name for k in CEREMONY_KEYWORDS):
        return "audit_ceremony"
    return "modeling_code"


def _collect_git_window(project_root: Path, since_dt: datetime) -> Dict[str, Any]:
    since_iso = since_dt.strftime("%Y-%m-%d %H:%M:%S +0000")
    res_check = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=str(project_root),
        capture_output=True,
        text=True,
    )
    if res_check.returncode != 0 or res_check.stdout.strip() != "true":
        return {
            "git_available": False,
            "commits": 0,
            "buckets": {k: {"added": 0, "deleted": 0} for k in ("modeling_code", "tests", "audit_ceremony", "docs", "config_state")},
            "total_added": 0,
            "total_deleted": 0,
            "added_files": [],
            "cloned_files": [],
        }

    c_out = subprocess.run(
        ["git", "log", f"--since={since_iso}", "--format=%H"],
        cwd=str(project_root),
        capture_output=True,
        text=True,
    )
    commits = [ln for ln in c_out.stdout.splitlines() if ln.strip()]

    n_out = subprocess.run(
        ["git", "log", f"--since={since_iso}", "--numstat", "--format="],
        cwd=str(project_root),
        capture_output=True,
        text=True,
    )
    buckets = {
        k: {"added": 0, "deleted": 0}
        for k in ("modeling_code", "tests", "audit_ceremony", "docs", "config_state")
    }
    for ln in n_out.stdout.splitlines():
        parts = ln.split("\t")
        if len(parts) != 3 or parts[0] == "-":
            continue
        ins, dels, fp = int(parts[0]), int(parts[1]), parts[2]
        b = _classify_file_bucket(fp)
        buckets[b]["added"] += ins
        buckets[b]["deleted"] += dels

    a_out = subprocess.run(
        ["git", "log", f"--since={since_iso}", "--diff-filter=A", "--name-only", "--format="],
        cwd=str(project_root),
        capture_output=True,
        text=True,
    )
    added_files = sorted({ln.strip() for ln in a_out.stdout.splitlines() if ln.strip()})
    cloned_files = [f for f in added_files if CLONE_FILENAME_RE.search(f)]

    total_added = sum(v["added"] for v in buckets.values())
    total_deleted = sum(v["deleted"] for v in buckets.values())
    return {
        "git_available": True,
        "commits": len(commits),
        "buckets": buckets,
        "total_added": total_added,
        "total_deleted": total_deleted,
        "added_files": added_files,
        "cloned_files": cloned_files,
    }


def _collect_job_window(state_dir: Path, since_ts: float) -> Dict[str, Any]:
    jp = state_dir / "job_events.jsonl"
    by_kind = {k: {"count": 0, "ok": 0, "fail": 0, "seconds": 0.0} for k in ("compute", "test", "watcher", "io")}
    if not jp.is_file():
        return {"finished_jobs": 0, "total_seconds": 0.0, "by_kind": by_kind}

    for ln in jp.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip().startswith("{"):
            continue
        try:
            ev = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if ev.get("event") != "job_finished":
            continue
        ts = _parse_iso_ts(ev.get("at_utc"))
        if ts is None or ts < since_ts:
            continue
        kind = ev.get("job_kind")
        if kind not in by_kind:
            kind = classify_job_kind(
                str(ev.get("job_id", "")),
                str(ev.get("resource", "")),
                [],
                str(ev.get("title", "")),
            )
        rec = by_kind[kind]
        rec["count"] += 1
        if ev.get("status") == "succeeded":
            rec["ok"] += 1
        else:
            rec["fail"] += 1
        rec["seconds"] += float(ev.get("elapsed_seconds") or 0.0)

    total_sec = sum(v["seconds"] for v in by_kind.values())
    finished = sum(v["count"] for v in by_kind.values())
    return {
        "finished_jobs": finished,
        "total_seconds": round(total_sec, 2),
        "by_kind": by_kind,
    }


def _collect_usage_tokens(usage_paths: Sequence[Path], since_ts: float) -> Optional[Dict[str, float]]:
    if not usage_paths:
        return None
    out_tok = 0
    cache_read = 0
    calls = 0
    for fp in usage_paths:
        p = Path(fp)
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip().startswith("{"):
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            ts = _parse_iso_ts(obj.get("ts") or obj.get("timestamp") or obj.get("at"))
            if ts is not None and ts < since_ts:
                continue
            # Support both flat usage JSONL and nested Codex token_count events
            if obj.get("type") == "event_msg" and isinstance(obj.get("payload"), dict):
                pl = obj["payload"]
                if pl.get("type") == "token_count":
                    last = (pl.get("info") or {}).get("last_token_usage") or {}
                    if last:
                        calls += 1
                        out_tok += int(last.get("output_tokens") or 0)
                        cache_read += int(last.get("cached_input_tokens") or 0)
            else:
                o = int(obj.get("outputTokens") or obj.get("output_tokens") or 0)
                cr = int(obj.get("cacheReadTokens") or obj.get("cache_read_tokens") or obj.get("cachedInputTokens") or 0)
                if o or cr:
                    calls += 1
                    out_tok += o
                    cache_read += cr
    return {
        "api_calls": calls,
        "output_tokens_m": round(out_tok / 1_000_000.0, 4),
        "cache_read_tokens_m": round(cache_read / 1_000_000.0, 2),
    }


def _clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, val))


def run_field_benchmark(
    project_root: Path,
    *,
    window_hours: float = 12.0,
    usage_paths: Optional[Sequence[Path]] = None,
    output_tokens_m: Optional[float] = None,
    chat_turns: Optional[int] = None,
    avg_message_chars: Optional[float] = None,
    days_to_deadline: Optional[float] = None,
    state_dir_name: str = ".autoresearch",
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Run Field Benchmark v1 over `[now - window_hours, now]` and return structured scorecard."""
    root = Path(project_root).resolve()
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    since_dt = now - timedelta(hours=window_hours)
    since_ts = since_dt.timestamp()

    ledger = ExperimentLedger(root, state_dir_name=state_dir_name)
    snap = ledger.build_snapshot()
    records = ledger.load_records()

    # Windowed experiments
    win_records = []
    for rec in records:
        ts = _parse_iso_ts(rec.created_at_utc)
        if ts is not None and ts >= since_ts:
            win_records.append(rec)

    node_by_id = {n["exp_id"]: n for n in snap.get("nodes", [])}
    win_completed = [r for r in win_records if r.status == "COMPLETED"]
    win_audit_certified = [
        r for r in win_completed
        if node_by_id.get(r.exp_id, {}).get("gate") == "ELIGIBLE_AUDIT"
    ]
    win_formal_submits = [r for r in win_records if r.formal_submission_ref]
    win_positive_improvements = len(win_audit_certified) + sum(
        1 for r in win_formal_submits if r not in win_audit_certified
    )

    git_stats = _collect_git_window(root, since_dt)
    job_stats = _collect_job_window(ledger.state_dir, since_ts)

    usage_stats = _collect_usage_tokens(usage_paths or [], since_ts)
    resolved_out_m = output_tokens_m
    if resolved_out_m is None and usage_stats is not None:
        resolved_out_m = usage_stats["output_tokens_m"]

    # --- K1: Modeling Signal Ratio (15 pts) ---
    tot_added = git_stats["total_added"]
    modeling_added = git_stats["buckets"]["modeling_code"]["added"]
    test_added = git_stats["buckets"]["tests"]["added"]
    ceremony_added = git_stats["buckets"]["audit_ceremony"]["added"]
    msr = (modeling_added / tot_added) if tot_added > 0 else 1.0
    test_ratio = (test_added / tot_added) if tot_added > 0 else 0.0
    # Full marks at >= 0.70, linear decay down to 0 at 0.10
    k1_pts = round(15.0 * _clamp((msr - 0.10) / 0.60), 2)

    # --- K2: Certified Yield Rate (20 pts) ---
    n_win_exp = len(win_completed)
    cyr = (len(win_audit_certified) / n_win_exp) if n_win_exp > 0 else (1.0 if snap.get("audit_champion") else 0.0)
    # Full marks at CYR >= 0.30 and non-null Audit Champion; halve if no Audit Champion exists
    cyr_base = _clamp(cyr / 0.30)
    if snap.get("audit_champion") is None:
        cyr_base *= 0.5
    k2_pts = round(20.0 * cyr_base, 2)

    # --- K3: Effective Compute Ratio (15 pts) ---
    tot_job_s = job_stats["total_seconds"]
    compute_s = job_stats["by_kind"]["compute"]["seconds"]
    watcher_s = job_stats["by_kind"]["watcher"]["seconds"]
    test_s = job_stats["by_kind"]["test"]["seconds"]
    ecr = (compute_s / tot_job_s) if tot_job_s > 0 else 1.0
    # Full marks at >= 0.80, linear decay to 0 at 0.20
    k3_pts = round(15.0 * _clamp((ecr - 0.20) / 0.60), 2)

    # --- K5: True-RSI Reuse & Stagnation Escape (20 pts) ---
    n_added_files = len(git_stats["added_files"])
    n_cloned_files = len(git_stats["cloned_files"])
    reuse_ratio = (1.0 - n_cloned_files / n_added_files) if n_added_files > 0 else 1.0
    # Check how many branches blew past stagnation_limit without pivoting
    stagnation_overshoots = sum(
        max(0, int(bs.get("stagnation", 0)) - int(bs.get("stagnation_limit", 3)))
        for bs in snap.get("branch_stats", {}).values()
    )
    escape_factor = _clamp(1.0 - 0.20 * stagnation_overshoots)
    k5_pts = round(20.0 * (0.5 * reuse_ratio + 0.5 * escape_factor), 2)

    # --- Optional K4: Tokens per Certified Improvement (20 pts) ---
    k4_pts: Optional[float] = None
    tpc_val: Optional[float] = None
    if resolved_out_m is not None:
        if win_positive_improvements > 0:
            tpc_val = round(resolved_out_m / win_positive_improvements, 4)
            # <= 0.15M per improvement -> full 20 pts; >= 1.50M -> 0 pts
            k4_pts = round(20.0 * _clamp(1.0 - max(0.0, tpc_val - 0.15) / 1.35), 2)
        else:
            tpc_val = float("inf") if resolved_out_m > 0 else 0.0
            k4_pts = 0.0 if resolved_out_m > 0.05 else 10.0

    # --- Optional K6: Coordination Friction Index (10 pts) ---
    k6_pts: Optional[float] = None
    if chat_turns is not None:
        # <= 10 turns/12h -> full 10 pts; >= 100 turns -> 0 pts
        turn_score = _clamp(1.0 - max(0, chat_turns - 10) / 90.0)
        len_penalty = 0.0
        if avg_message_chars is not None and avg_message_chars > 500:
            len_penalty = _clamp((avg_message_chars - 500.0) / 1500.0) * 0.3
        k6_pts = round(10.0 * _clamp(turn_score - len_penalty), 2)

    # Normalize across measured dimensions to 100
    measured_max = 15.0 + 20.0 + 15.0 + 20.0
    measured_raw = k1_pts + k2_pts + k3_pts + k5_pts
    measured_dims = ["K1_MSR", "K2_CYR", "K3_ECR", "K5_RSI"]
    unmeasured_dims: List[str] = []

    if k4_pts is not None:
        measured_max += 20.0
        measured_raw += k4_pts
        measured_dims.append("K4_TPC")
    else:
        unmeasured_dims.append("K4_TPC")

    if k6_pts is not None:
        measured_max += 10.0
        measured_raw += k6_pts
        measured_dims.append("K6_CFI")
    else:
        unmeasured_dims.append("K6_CFI")

    normalized_score = round(100.0 * measured_raw / measured_max, 1)

    # --- Anti-Gaming Traps ---
    traps_triggered: List[Dict[str, Any]] = []
    final_score = normalized_score

    # Trap A: Bloat penalty (>15k lines OR >30% test ratio on >=500 lines, with 0 Tier-2 Audit gains)
    if len(win_audit_certified) == 0 and (tot_added > 15000 or (tot_added >= 500 and test_ratio > 0.30)):
        final_score = round(max(0.0, final_score - 15.0), 1)
        traps_triggered.append({
            "trap": "TRAP_A_BLOAT_NO_AUDIT_GAIN",
            "penalty": -15.0,
            "detail": (
                f"Added {tot_added} lines (test_ratio={test_ratio:.1%}, ceremony={ceremony_added} lines) "
                "with 0 Tier-2 Audit-certified gains in window."
            ),
        })

    # Trap B: Zero formal submissions near deadline OR no Audit Champion despite >=4 completed runs
    total_completed = sum(1 for r in records if r.status == "COMPLETED")
    formal_total = int(snap.get("formal_submissions_used", 0))
    no_sub_near_deadline = days_to_deadline is not None and days_to_deadline <= 7.0 and formal_total == 0
    no_audit_champ = snap.get("audit_champion") is None and total_completed >= 4
    if no_sub_near_deadline or no_audit_champ:
        capped = min(final_score, 55.0)
        traps_triggered.append({
            "trap": "TRAP_B_UNCERTIFIED_OR_ZERO_SUBMIT_CAP",
            "cap": 55.0,
            "detail": (
                f"Score capped at 55.0 (formal_submissions={formal_total}, "
                f"days_to_deadline={days_to_deadline}, audit_champion={bool(snap.get('audit_champion'))}, "
                f"completed_runs={total_completed})."
            ),
        })
        final_score = round(capped, 1)

    # Trap C: Micro-polishing a dominated local minimum far behind verified external SOTA frontier
    f_status = snap.get("frontier_status") or {}
    if f_status.get("frontier_lag_locked") and n_win_exp >= 2:
        capped_c = min(final_score, 50.0)
        traps_triggered.append({
            "trap": "TRAP_C_FRONTIER_LAG_LOCAL_POLISH",
            "cap": 50.0,
            "detail": (
                f"Score capped at 50.0: ran {n_win_exp} window experiments while best public score "
                f"({f_status.get('best_public_score')}) lags external frontier "
                f"{f_status.get('target_score')} ({f_status.get('direction')}) by "
                f"{float(f_status.get('relative_lag') or 0.0):.1%} > cap "
                f"{float(f_status.get('max_relative_lag') or 0.05):.1%}."
            ),
        })
        final_score = round(capped_c, 1)

    # Trap D: Zero-activity idle window must never score 100/100 (P1-8)
    if n_win_exp == 0 and tot_job_s <= 0.0 and tot_added == 0:
        traps_triggered.append({
            "trap": "TRAP_D_IDLE_NO_ACTIVITY",
            "cap": 0.0,
            "detail": (
                f"Zero completed experiments, zero tracked compute seconds, and zero code changes "
                f"in the last {window_hours:g}h window (idle project)."
            ),
        })
        final_score = 0.0

    return {
        "schema": "autoresearch-field-benchmark-v1",
        "project": snap.get("project", root.name),
        "generated_at_utc": now.isoformat(),
        "window_hours": window_hours,
        "score": final_score,
        "raw_normalized_score": normalized_score,
        "measured_dimensions": measured_dims,
        "unmeasured_optional_dimensions": unmeasured_dims,
        "frontier_status": f_status or None,
        "traps_triggered": traps_triggered,
        "kpis": {
            "K1_MSR": {
                "points": k1_pts,
                "max": 15.0,
                "modeling_signal_ratio": round(msr, 4),
                "test_ratio": round(test_ratio, 4),
                "total_added_lines": tot_added,
                "buckets": git_stats["buckets"],
            },
            "K2_CYR": {
                "points": k2_pts,
                "max": 20.0,
                "certified_yield_rate": round(cyr, 4),
                "window_completed_experiments": n_win_exp,
                "window_audit_certified": len(win_audit_certified),
                "pending_same_split_audits": snap.get("pending_same_split_audits", 0),
                "has_audit_champion": snap.get("audit_champion") is not None,
            },
            "K3_ECR": {
                "points": k3_pts,
                "max": 15.0,
                "effective_compute_ratio": round(ecr, 4),
                "finished_jobs": job_stats["finished_jobs"],
                "compute_minutes": round(compute_s / 60.0, 2),
                "watcher_minutes": round(watcher_s / 60.0, 2),
                "test_minutes": round(test_s / 60.0, 2),
            },
            "K4_TPC": {
                "points": k4_pts,
                "max": 20.0,
                "output_tokens_m": resolved_out_m,
                "tokens_per_improvement_m": None if (tpc_val is None or tpc_val == float("inf")) else tpc_val,
                "window_positive_improvements": win_positive_improvements,
            },
            "K5_RSI": {
                "points": k5_pts,
                "max": 20.0,
                "reuse_ratio": round(reuse_ratio, 4),
                "added_files": n_added_files,
                "cloned_files": git_stats["cloned_files"],
                "stagnation_overshoots": stagnation_overshoots,
            },
            "K6_CFI": {
                "points": k6_pts,
                "max": 10.0,
                "chat_turns": chat_turns,
                "avg_message_chars": avg_message_chars,
            },
        },
    }


def render_benchmark_markdown(report: Dict[str, Any]) -> str:
    """Render concise Markdown summary of a Field Benchmark v1 scorecard."""
    k = report["kpis"]
    lines = [
        f"# {report['project']} — Field Benchmark v1 ({report['window_hours']}h Window)",
        "",
        f"- **Final Score**: **`{report['score']} / 100`** (pre-trap: `{report['raw_normalized_score']}`)",
        f"- **Measured Dimensions**: `{', '.join(report['measured_dimensions'])}`"
        + (
            f" | Optional Unmeasured: `{', '.join(report['unmeasured_optional_dimensions'])}`"
            if report["unmeasured_optional_dimensions"]
            else ""
        ),
        "",
        "| KPI | Score | Key Telemetry |",
        "| :--- | ---: | :--- |",
        f"| **K1 · Modeling Signal Ratio (MSR)** | `{k['K1_MSR']['points']}/{k['K1_MSR']['max']}` | "
        f"modeling=`{k['K1_MSR']['modeling_signal_ratio']:.1%}`, test=`{k['K1_MSR']['test_ratio']:.1%}`, added=`+{k['K1_MSR']['total_added_lines']}` lines |",
        f"| **K2 · Certified Yield Rate (CYR)** | `{k['K2_CYR']['points']}/{k['K2_CYR']['max']}` | "
        f"audit_certified=`{k['K2_CYR']['window_audit_certified']}/{k['K2_CYR']['window_completed_experiments']}`, "
        f"pending_audits=`{k['K2_CYR']['pending_same_split_audits']}`, champion=`{k['K2_CYR']['has_audit_champion']}` |",
        f"| **K3 · Effective Compute Ratio (ECR)** | `{k['K3_ECR']['points']}/{k['K3_ECR']['max']}` | "
        f"ECR=`{k['K3_ECR']['effective_compute_ratio']:.1%}` (compute=`{k['K3_ECR']['compute_minutes']}m`, "
        f"watcher=`{k['K3_ECR']['watcher_minutes']}m`, test=`{k['K3_ECR']['test_minutes']}m`) |",
        f"| **K4 · Tokens / Improvement (TPC)** | "
        + (
            f"`{k['K4_TPC']['points']}/{k['K4_TPC']['max']}` | out=`{k['K4_TPC']['output_tokens_m']}M`, "
            f"improvements=`{k['K4_TPC']['window_positive_improvements']}` |"
            if k["K4_TPC"]["points"] is not None
            else "`N/A` | pass `--usage-file` or `--output-tokens-m` to measure |"
        ),
        f"| **K5 · True-RSI & Stagnation Escape** | `{k['K5_RSI']['points']}/{k['K5_RSI']['max']}` | "
        f"reuse=`{k['K5_RSI']['reuse_ratio']:.1%}`, cloned=`{len(k['K5_RSI']['cloned_files'])}`, "
        f"stagnation_overshoots=`{k['K5_RSI']['stagnation_overshoots']}` |",
        f"| **K6 · Coordination Friction (CFI)** | "
        + (
            f"`{k['K6_CFI']['points']}/{k['K6_CFI']['max']}` | chat_turns=`{k['K6_CFI']['chat_turns']}`, "
            f"avg_chars=`{k['K6_CFI']['avg_message_chars']}` |"
            if k["K6_CFI"]["points"] is not None
            else "`N/A` | pass `--chat-turns` to measure |"
        ),
    ]
    if report["traps_triggered"]:
        lines.extend(["", "## Anti-Gaming Traps Triggered", ""])
        for t in report["traps_triggered"]:
            lines.append(f"- **`{t['trap']}`**: {t['detail']}")
    lines.append("")
    return "\n".join(lines)
