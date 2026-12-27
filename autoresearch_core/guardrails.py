"""Production discovery guardrails for AutoResearch v0.8.0 (Decisions #3B and #5).

Pure Python 3.9+ standard-library circuit breakers that prevent silent wasted loops:
1. CV-LB Divergence Breaker (`check_cv_lb_divergence`):
   - Detects validation-split leakage / covariate shift via absolute+relative CV-LB gap,
     Spearman rank correlation, and consecutive CV-up / LB-flat stalled submit streaks.
2. Unscored Code-Churn Breaker (`check_code_without_cv_guard`):
   - Blocks runaway coding without running verified Full-CV (`>= max_commits_without_cv`
     commits or `>= max_lines_without_cv` added lines since the latest verified Full-CV).
3. Time-to-First-Score Watchdog (`check_time_to_first_score`):
   - Flags projects that exceed `deadline_minutes` from earliest git commit or
     `.autoresearch/project_spec.json` creation without logging a single verified CV score.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

ALLOWED_CHURN_RECOVERY_CLASSES: List[str] = [
    "baseline_score_run",
    "audit_certification",
    "validation_recalibration",
]


def _to_finite_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _parse_timestamp(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        if not math.isfinite(num):
            return None
        return num / 1000.0 if num > 1e12 else num
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None
    return None


def _format_utc_iso(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _load_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _dedupe_event_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collapse append-only event rows to latest state per `exp_id` in appearance order."""
    by_id: Dict[str, Dict[str, Any]] = {}
    order: List[Tuple[str, Optional[Dict[str, Any]]]] = []
    for idx, row in enumerate(rows):
        eid = row.get("exp_id")
        if isinstance(eid, str) and eid:
            if eid not in by_id:
                order.append((eid, None))
            by_id[eid] = row
        else:
            order.append((f"__anon_{idx}", row))
    out: List[Dict[str, Any]] = []
    for key, anon in order:
        if anon is not None:
            out.append(anon)
        else:
            out.append(by_id[key])
    return out


def _extract_event_local_cv(row: Dict[str, Any]) -> Optional[float]:
    splits = row.get("splits")
    if isinstance(splits, dict):
        for tier_name in ("audit", "lockbox", "explore", "full_cv", "cv"):
            sp = splits.get(tier_name)
            if not isinstance(sp, dict):
                continue
            if "complete" in sp and sp.get("complete") is not True:
                continue
            score = _to_finite_float(sp.get("mean_score"))
            if score is not None:
                return score
        for sp in splits.values():
            if not isinstance(sp, dict):
                continue
            if "complete" in sp and sp.get("complete") is not True:
                continue
            score = _to_finite_float(sp.get("mean_score"))
            if score is not None:
                return score
    for key in ("local_cv", "cv_score", "candidate_score", "mean_score", "score"):
        score = _to_finite_float(row.get(key))
        if score is not None:
            return score
    return None


def _extract_event_online_lb(row: Dict[str, Any]) -> Optional[float]:
    for key in ("formal_public_score", "online_lb", "lb_score", "public_score", "lb"):
        score = _to_finite_float(row.get(key))
        if score is not None:
            return score
    return None


def _extract_row_timestamp(row: Dict[str, Any]) -> Optional[float]:
    for key in ("at_utc", "created_at_utc", "timestamp", "completed_at_utc", "ts"):
        ts = _parse_timestamp(row.get(key))
        if ts is not None:
            return ts
    return None


def _collect_verified_cv_timestamps(project_root: Path) -> List[float]:
    """Return sorted epoch timestamps of verified Full-CV scores across both ledgers."""
    root = Path(project_root).resolve()
    timestamps: List[float] = []

    events_path = root / ".autoresearch" / "events.jsonl"
    if events_path.is_file():
        file_mtime = events_path.stat().st_mtime
        for row in _dedupe_event_rows(_load_jsonl_rows(events_path)):
            status = row.get("status")
            if status is not None and str(status).upper() != "COMPLETED":
                continue
            if row.get("verified") is False or row.get("is_full_cv") is False:
                continue
            if row.get("error"):
                continue
            if _extract_event_local_cv(row) is None:
                continue
            ts = _extract_row_timestamp(row)
            timestamps.append(ts if ts is not None else file_mtime)

    cv_ledger_path = root / ".rsi_daemon" / "cv_ledger.jsonl"
    if cv_ledger_path.is_file():
        file_mtime = cv_ledger_path.stat().st_mtime
        for row in _load_jsonl_rows(cv_ledger_path):
            if row.get("verified") is not True or row.get("is_full_cv") is not True:
                continue
            if row.get("error"):
                continue
            if _to_finite_float(row.get("candidate_score")) is None:
                continue
            ts = _extract_row_timestamp(row)
            timestamps.append(ts if ts is not None else file_mtime)

    timestamps.sort()
    return timestamps


def _average_ranks(values: Sequence[float]) -> List[float]:
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + (j - 1)) + 1.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def _spearman_rank_correlation(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    n = len(rx)
    mx = sum(rx) / n
    my = sum(ry) / n
    dx = [a - mx for a in rx]
    dy = [b - my for b in ry]
    var_x = sum(a * a for a in dx)
    var_y = sum(b * b for b in dy)
    if var_x <= 0.0 and var_y <= 0.0:
        return None
    if var_x <= 0.0 or var_y <= 0.0:
        return 0.0
    rho = sum(a * b for a, b in zip(dx, dy)) / math.sqrt(var_x * var_y)
    return round(max(-1.0, min(1.0, rho)), 6)


def _extract_pair(item: Any) -> Optional[Tuple[float, float]]:
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        cv = _to_finite_float(item[0])
        lb = _to_finite_float(item[1])
        if cv is not None and lb is not None:
            return (cv, lb)
        return None
    if isinstance(item, dict):
        cv = None
        for key in ("local_cv", "cv", "cv_score", "audit_score", "candidate_score"):
            cv = _to_finite_float(item.get(key))
            if cv is not None:
                break
        lb = None
        for key in ("online_lb", "lb", "lb_score", "formal_public_score", "public_score"):
            lb = _to_finite_float(item.get(key))
            if lb is not None:
                break
        if cv is not None and lb is not None:
            return (cv, lb)
    return None


def extract_cv_lb_pairs_from_ledger(project_root: Path) -> List[Dict[str, Any]]:
    """Extract chronological `(local_cv, online_lb)` pairs from `.autoresearch/events.jsonl`."""
    root = Path(project_root).resolve()
    events_path = root / ".autoresearch" / "events.jsonl"
    if not events_path.is_file():
        return []
    pairs: List[Dict[str, Any]] = []
    for row in _dedupe_event_rows(_load_jsonl_rows(events_path)):
        status = row.get("status")
        if status is not None and str(status).upper() != "COMPLETED":
            continue
        cv = _extract_event_local_cv(row)
        lb = _extract_event_online_lb(row)
        if cv is None or lb is None:
            continue
        pairs.append(
            {
                "exp_id": row.get("exp_id"),
                "at_utc": row.get("created_at_utc") or row.get("at_utc") or row.get("timestamp"),
                "local_cv": cv,
                "online_lb": lb,
            }
        )
    return pairs


def check_cv_lb_divergence(
    paired_points: Sequence[Any],
    *,
    direction: str = "max",
    max_abs_gap: float = 0.05,
    max_rel_gap: float = 0.05,
    max_stalled_high_cv_submits: int = 2,
) -> Dict[str, Any]:
    """Detect local CV vs online LB divergence and validation-split miscalibration.

    Accepts chronological sequences of `(local_cv, online_lb)` tuples or dicts.
    Trips `BLOCKED_CV_LB_DIVERGENCE` with `RECALIBRATE_VALIDATION_SPLIT` when:
      (a) `(abs_gap > max_abs_gap and rel_gap > max_rel_gap)` AND
          (`stalled_high_cv_streak >= max_stalled_high_cv_submits` or `spearman_rho < 0.2`), OR
      (b) `stalled_high_cv_streak >= max_stalled_high_cv_submits + 1`, OR
      (c) `abs_gap > max_abs_gap and rel_gap >= 2 * max_rel_gap` (severe gap even on 1-2 points).
    """
    if direction not in ("max", "min"):
        raise ValueError(f"Unsupported direction: {direction}")

    pairs: List[Tuple[float, float]] = []
    for item in paired_points or ():
        parsed = _extract_pair(item)
        if parsed is not None:
            pairs.append(parsed)

    if not pairs:
        return {
            "diverged": False,
            "warning": False,
            "status": "OK",
            "recommended_action": "NONE",
            "direction": direction,
            "n_pairs": 0,
            "latest_local_cv": None,
            "latest_online_lb": None,
            "abs_gap": None,
            "rel_gap": None,
            "spearman_rho": None,
            "stalled_high_cv_streak": 0,
            "reasons": [],
        }

    latest_cv, latest_lb = pairs[-1]
    abs_gap = abs(latest_cv - latest_lb)
    rel_gap = abs_gap / max(abs(latest_lb), 1e-9)

    cvs = [p[0] for p in pairs]
    lbs = [p[1] for p in pairs]
    spearman_rho = _spearman_rank_correlation(cvs, lbs) if len(pairs) >= 3 else None

    stalled_streak = 0
    for idx in range(len(pairs) - 1, 0, -1):
        prev_cv, prev_lb = pairs[idx - 1]
        curr_cv, curr_lb = pairs[idx]
        if direction == "max":
            cv_improved = (curr_cv - prev_cv) > 1e-12
            lb_improved = (curr_lb - prev_lb) > 1e-12
        else:
            cv_improved = (prev_cv - curr_cv) > 1e-12
            lb_improved = (prev_lb - curr_lb) > 1e-12
        if cv_improved and not lb_improved:
            stalled_streak += 1
        else:
            break

    gap_exceeded = bool(abs_gap > max_abs_gap and rel_gap > max_rel_gap)
    severe_gap = bool(abs_gap > max_abs_gap and rel_gap >= 2.0 * max_rel_gap)

    reasons: List[str] = []
    if gap_exceeded and (
        stalled_streak >= max_stalled_high_cv_submits
        or (spearman_rho is not None and spearman_rho < 0.2)
    ):
        reasons.append(
            f"gap_and_decorrelation(abs_gap={abs_gap:.4f}, rel_gap={rel_gap:.2%}, "
            f"streak={stalled_streak}, spearman_rho={spearman_rho})"
        )
    if stalled_streak >= max_stalled_high_cv_submits + 1:
        reasons.append(
            f"stalled_high_cv_streak({stalled_streak} >= {max_stalled_high_cv_submits + 1})"
        )
    if severe_gap:
        reasons.append(
            f"severe_cv_lb_gap(abs_gap={abs_gap:.4f} > {max_abs_gap}, "
            f"rel_gap={rel_gap:.2%} >= {2.0 * max_rel_gap:.0%})"
        )

    diverged = len(reasons) > 0
    warning = bool(diverged or gap_exceeded)

    if diverged:
        status = "BLOCKED_CV_LB_DIVERGENCE"
        recommended_action = "RECALIBRATE_VALIDATION_SPLIT"
    elif warning:
        status = "WARNING_CV_LB_GAP"
        recommended_action = "AUDIT_VALIDATION_SPLIT"
        reasons.append(
            f"elevated_cv_lb_gap(abs_gap={abs_gap:.4f} > {max_abs_gap}, "
            f"rel_gap={rel_gap:.2%} > {max_rel_gap:.0%})"
        )
    else:
        status = "OK"
        recommended_action = "NONE"

    return {
        "diverged": diverged,
        "warning": warning,
        "status": status,
        "recommended_action": recommended_action,
        "direction": direction,
        "n_pairs": len(pairs),
        "latest_local_cv": round(latest_cv, 6),
        "latest_online_lb": round(latest_lb, 6),
        "abs_gap": round(abs_gap, 6),
        "rel_gap": round(rel_gap, 6),
        "spearman_rho": spearman_rho,
        "stalled_high_cv_streak": stalled_streak,
        "reasons": reasons,
    }


def _is_git_work_tree(project_root: Path) -> bool:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=10,
        )
        return res.returncode == 0 and res.stdout.strip() == "true"
    except (OSError, subprocess.SubprocessError):
        return False


def _git_earliest_commit_ts(project_root: Path) -> Optional[float]:
    if not _is_git_work_tree(project_root):
        return None
    try:
        res = subprocess.run(
            ["git", "log", "--format=%ct\x1f%at"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    earliest: Optional[float] = None
    for line in res.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("\x1f")
        for raw in parts:
            try:
                val = float(raw)
            except ValueError:
                continue
            if earliest is None or val < earliest:
                earliest = val
    return earliest


def check_code_without_cv_guard(
    project_root: Path,
    *,
    max_commits_without_cv: int = 5,
    max_lines_without_cv: int = 3000,
) -> Dict[str, Any]:
    """Block unscored code churn since the latest verified Full-CV timestamp.

    Inspects both `<root>/.autoresearch/events.jsonl` and `<root>/.rsi_daemon/cv_ledger.jsonl`
    for the most recent verified Full-CV score, then counts git commits, added lines, and
    per-author commit counts strictly after that timestamp (or across all commits if 0 CVs).
    """
    root = Path(project_root).resolve()
    cv_timestamps = _collect_verified_cv_timestamps(root)
    latest_cv_ts: Optional[float] = cv_timestamps[-1] if cv_timestamps else None

    git_available = _is_git_work_tree(root)
    commits_since_cv = 0
    added_lines_since_cv = 0
    by_author: Dict[str, int] = {}

    if git_available:
        cmd = ["git", "log", "--format=__COMMIT__%H\x1f%ct\x1f%an", "--numstat"]
        if latest_cv_ts is not None:
            since_dt = datetime.fromtimestamp(max(0.0, latest_cv_ts - 60.0), tz=timezone.utc)
            cmd.append(f"--since={since_dt.strftime('%Y-%m-%d %H:%M:%S +0000')}")
        try:
            res = subprocess.run(
                cmd,
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=20,
            )
        except (OSError, subprocess.SubprocessError):
            res = None

        if res is not None and res.returncode == 0:
            include_current = False
            for line in res.stdout.splitlines():
                if line.startswith("__COMMIT__"):
                    payload = line[len("__COMMIT__") :]
                    parts = payload.split("\x1f", 2)
                    if len(parts) < 3:
                        include_current = False
                        continue
                    try:
                        commit_ts = float(parts[1])
                    except ValueError:
                        include_current = False
                        continue
                    author = parts[2].strip() or "unknown"
                    if latest_cv_ts is None or commit_ts > latest_cv_ts:
                        include_current = True
                        commits_since_cv += 1
                        by_author[author] = by_author.get(author, 0) + 1
                    else:
                        include_current = False
                elif include_current and "\t" in line:
                    cols = line.split("\t")
                    if len(cols) >= 3 and cols[0].isdigit():
                        added_lines_since_cv += int(cols[0])

    blocked = bool(
        commits_since_cv >= max_commits_without_cv
        or added_lines_since_cv >= max_lines_without_cv
    )

    if blocked:
        status = "BLOCKED_UNSCORED_CODE_CHURN"
        reason = (
            f"Unscored code churn exceeded threshold: commits_since_cv={commits_since_cv} "
            f"(limit={max_commits_without_cv}), added_lines_since_cv={added_lines_since_cv} "
            f"(limit={max_lines_without_cv}). Run a verified Full-CV baseline before more edits."
        )
        allowed: Optional[List[str]] = list(ALLOWED_CHURN_RECOVERY_CLASSES)
    else:
        status = "OK"
        reason = (
            f"Within unscored churn budget (commits_since_cv={commits_since_cv}/"
            f"{max_commits_without_cv}, added_lines_since_cv={added_lines_since_cv}/"
            f"{max_lines_without_cv})"
        )
        allowed = None

    return {
        "blocked": blocked,
        "status": status,
        "git_available": git_available,
        "has_verified_cv": latest_cv_ts is not None,
        "latest_cv_at_utc": _format_utc_iso(latest_cv_ts),
        "commits_since_cv": commits_since_cv,
        "added_lines_since_cv": added_lines_since_cv,
        "by_author": by_author,
        "max_commits_without_cv": max_commits_without_cv,
        "max_lines_without_cv": max_lines_without_cv,
        "allowed_change_classes": allowed,
        "reason": reason,
    }


def check_time_to_first_score(
    project_root: Path,
    *,
    deadline_minutes: float = 30.0,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Ensure a project records its first verified CV score within `deadline_minutes`."""
    root = Path(project_root).resolve()
    now = float(now_ts) if now_ts is not None else time.time()
    cv_timestamps = _collect_verified_cv_timestamps(root)

    if cv_timestamps:
        return {
            "has_first_score": True,
            "overdue": False,
            "status": "OK",
            "verified_cv_count": len(cv_timestamps),
            "earliest_cv_at_utc": _format_utc_iso(cv_timestamps[0]),
            "elapsed_minutes": 0.0,
            "deadline_minutes": float(deadline_minutes),
            "action": "NONE",
        }

    candidates: List[Tuple[float, str]] = []
    earliest_git = _git_earliest_commit_ts(root)
    if earliest_git is not None:
        candidates.append((earliest_git, "earliest_git_commit"))

    spec_path = root / ".autoresearch" / "project_spec.json"
    if spec_path.is_file():
        candidates.append((spec_path.stat().st_mtime, "project_spec_mtime"))

    if not candidates:
        return {
            "has_first_score": False,
            "overdue": False,
            "status": "PENDING_FIRST_SCORE",
            "verified_cv_count": 0,
            "elapsed_minutes": 0.0,
            "deadline_minutes": float(deadline_minutes),
            "start_source": None,
            "action": "NONE",
        }

    start_ts, start_source = min(candidates, key=lambda pair: pair[0])
    elapsed_minutes = round(max(0.0, (now - start_ts) / 60.0), 2)
    overdue = bool(elapsed_minutes > float(deadline_minutes))

    if overdue:
        return {
            "has_first_score": False,
            "overdue": True,
            "status": "FIRST_SCORE_OVERDUE",
            "verified_cv_count": 0,
            "elapsed_minutes": elapsed_minutes,
            "deadline_minutes": float(deadline_minutes),
            "start_source": start_source,
            "action": "RUN_MINIMAL_END_TO_END_BASELINE_NOW",
        }

    return {
        "has_first_score": False,
        "overdue": False,
        "status": "PENDING_FIRST_SCORE",
        "verified_cv_count": 0,
        "elapsed_minutes": elapsed_minutes,
        "deadline_minutes": float(deadline_minutes),
        "start_source": start_source,
        "action": "NONE",
    }


def run_all_discovery_guardrails(
    project_root: Path,
    *,
    direction: str = "max",
    paired_points: Optional[Sequence[Any]] = None,
    max_commits_without_cv: int = 5,
    max_lines_without_cv: int = 3000,
    deadline_minutes: float = 30.0,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Run all three discovery guardrails and return a unified readiness verdict."""
    root = Path(project_root).resolve()
    pairs = (
        extract_cv_lb_pairs_from_ledger(root)
        if paired_points is None
        else paired_points
    )
    cv_lb = check_cv_lb_divergence(pairs, direction=direction)
    code_churn = check_code_without_cv_guard(
        root,
        max_commits_without_cv=max_commits_without_cv,
        max_lines_without_cv=max_lines_without_cv,
    )
    first_score = check_time_to_first_score(
        root,
        deadline_minutes=deadline_minutes,
        now_ts=now_ts,
    )

    blocking_reasons: List[str] = []
    if cv_lb["diverged"]:
        blocking_reasons.append(cv_lb["status"])
    if code_churn["blocked"]:
        blocking_reasons.append(code_churn["status"])
    if first_score["overdue"]:
        blocking_reasons.append(first_score["status"])

    return {
        "ok": len(blocking_reasons) == 0,
        "blocking_reasons": blocking_reasons,
        "cv_lb_divergence": cv_lb,
        "code_churn": code_churn,
        "first_score": first_score,
    }
