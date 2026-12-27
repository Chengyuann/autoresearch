"""Tests for AutoResearch v0.8.0 Decisions #3 and #5:
- Double-Checked Acceptance (`double_checked_acceptance` in `autoresearch_core.evaluator`)
- CV-LB Divergence Breaker (`check_cv_lb_divergence`, `extract_cv_lb_pairs_from_ledger`)
- Unscored Code-Churn Guard (`check_code_without_cv_guard`)
- Time-to-First-Score Watchdog (`check_time_to_first_score`)
- Unified runner (`run_all_discovery_guardrails`)
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import random
import subprocess
import time

import pytest

from autoresearch_core.evaluator import double_checked_acceptance
from autoresearch_core.guardrails import (
    check_code_without_cv_guard,
    check_cv_lb_divergence,
    check_time_to_first_score,
    extract_cv_lb_pairs_from_ledger,
    run_all_discovery_guardrails,
)
from autoresearch_core.ledger import ExperimentLedger
from autoresearch_core.models import ExperimentRecord, SplitResult, SplitTier


def _git(cwd: Path, *args: str, env: dict | None = None) -> None:
    subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _init_git_repo(repo: Path, author_name: str = "Alice", author_email: str = "alice@example.com") -> None:
    _git(repo, "init")
    _git(repo, "config", "user.name", author_name)
    _git(repo, "config", "user.email", author_email)


# ---------------------------------------------------------------------------
# 1. Decision #3A: Double-Checked Acceptance (arXiv:2612.35155)
# ---------------------------------------------------------------------------


def test_double_checked_acceptance_catches_winners_curse_on_noisy_candidates():
    """10 noisy candidates on 20 tasks: lucky pooled winner fails cross-half check."""
    parent = {
        f"t_{i:02d}": {"domain": "d0" if i < 10 else "d1", "score": 0.50}
        for i in range(20)
    }

    # Build 10 zero-mean noise candidates whose half-A winners fail on half-B.
    rng = random.Random(2026)
    candidates = {}
    for k in range(10):
        # Construct explicitly anti-correlated noise across random halves or pure Gaussian noise
        # Verify with fixed seed 2026 that pooled_best_gain > 0 while unbiased_cross_gain <= 0.
        per_task = {}
        for i in range(20):
            dom = "d0" if i < 10 else "d1"
            per_task[f"t_{i:02d}"] = {"domain": dom, "score": 0.50 + rng.gauss(0.0, 0.12)}
        candidates[f"noisy_{k}"] = per_task

    res_cons = double_checked_acceptance(candidates, parent, direction="max", mode="consensus", seed=42)
    assert res_cons["accepted"] is False
    assert res_cons["winner_id"] is None
    assert res_cons["winner_a"] != res_cons["winner_b"]
    assert res_cons["cross_gain_a"] < 0.0
    assert res_cons["cross_gain_b"] < 0.0
    assert res_cons["pooled_best_gain"] > 1e-6
    assert res_cons["unbiased_cross_gain"] <= 1e-6
    assert res_cons["confirmation_bias_estimate"] > 0.0
    assert res_cons["winner_curse_detected"] is True
    assert res_cons["n_common_tasks"] == 20
    # Must be cleanly JSON-serializable
    json.dumps(res_cons)

    # Even looser argmax mode must reject when unbiased_cross_gain <= 0
    res_arg = double_checked_acceptance(candidates, parent, direction="max", mode="argmax", seed=42)
    assert res_arg["accepted"] is False
    assert res_arg["winner_id"] is None
    assert res_arg["winner_curse_detected"] is True


def test_double_checked_acceptance_accepts_true_signal_consensus_argmax_and_min():
    parent = {
        f"t_{i:02d}": {"domain": "alf" if i < 10 else "ws", "score": 0.50}
        for i in range(20)
    }
    rng = random.Random(7)
    candidates = {}
    for k in range(5):
        candidates[f"noise_{k}"] = {
            tid: {"domain": row["domain"], "score": row["score"] + rng.gauss(0.0, 0.03)}
            for tid, row in parent.items()
        }
    # True signal improves consistently across both domains
    candidates["true_signal"] = {
        tid: {"domain": row["domain"], "score": row["score"] + 0.18 + rng.gauss(0.0, 0.01)}
        for tid, row in parent.items()
    }

    res_cons = double_checked_acceptance(candidates, parent, direction="max", mode="consensus", seed=42)
    assert res_cons["accepted"] is True
    assert res_cons["winner_id"] == "true_signal"
    assert res_cons["winner_a"] == "true_signal"
    assert res_cons["winner_b"] == "true_signal"
    assert res_cons["cross_gain_a"] > 0.10
    assert res_cons["cross_gain_b"] > 0.10
    assert res_cons["unbiased_cross_gain"] > 0.10
    assert res_cons["winner_curse_detected"] is False

    res_arg = double_checked_acceptance(candidates, parent, direction="max", mode="argmax", seed=42)
    assert res_arg["accepted"] is True
    assert res_arg["winner_id"] == "true_signal"

    # Direction="min": lower score is better
    parent_min = {
        f"t_{i:02d}": {"domain": "d0" if i < 10 else "d1", "score": 100.0}
        for i in range(20)
    }
    cands_min = {
        "worse": {tid: {"domain": r["domain"], "score": 105.0} for tid, r in parent_min.items()},
        "better_min": {tid: {"domain": r["domain"], "score": 88.0} for tid, r in parent_min.items()},
    }
    res_min = double_checked_acceptance(cands_min, parent_min, direction="min", mode="consensus", seed=11)
    assert res_min["accepted"] is True
    assert res_min["winner_id"] == "better_min"
    assert res_min["unbiased_cross_gain"] == pytest.approx(12.0, abs=1e-6)
    assert res_min["winner_curse_detected"] is False


def test_double_checked_acceptance_argmax_vs_consensus_and_edge_cases():
    # Insufficient common tasks (< 2)
    parent_small = {"t_0": {"domain": "a", "score": 0.5}}
    cands_small = {"c1": {"t_0": {"domain": "a", "score": 0.9}}}
    res_small = double_checked_acceptance(cands_small, parent_small)
    assert res_small["accepted"] is False
    assert res_small["winner_id"] is None
    assert res_small["reason"] == "insufficient_common_tasks"
    assert res_small["n_common_tasks"] == 1

    # Two real-signal candidates that narrowly win opposite halves -> consensus rejects, argmax accepts
    parent = {f"t_{i:02d}": {"domain": "d0", "score": 0.50} for i in range(20)}
    # Determine exact split for seed=42 by checking deterministic shuffle
    rng = random.Random(42)
    tids = sorted(parent.keys())
    rng.shuffle(tids)
    half_a = set(tids[:10])
    cands_split = {
        "cand_a": {
            tid: {"domain": "d0", "score": 0.72 if tid in half_a else 0.65}
            for tid in parent
        },
        "cand_b": {
            tid: {"domain": "d0", "score": 0.62 if tid in half_a else 0.70}
            for tid in parent
        },
    }
    res_cons = double_checked_acceptance(cands_split, parent, mode="consensus", seed=42)
    assert res_cons["winner_a"] == "cand_a"
    assert res_cons["winner_b"] == "cand_b"
    assert res_cons["accepted"] is False

    res_arg = double_checked_acceptance(cands_split, parent, mode="argmax", seed=42)
    assert res_arg["accepted"] is True
    # cand_a has cross_gain_a = 0.15 on half_b vs cand_b cross_gain_b = 0.12 on half_a
    assert res_arg["winner_id"] == "cand_a"
    assert res_arg["unbiased_cross_gain"] > 0.10

    # Domain weights control stratified mean gain
    parent_dw = {
        **{f"a_{i}": {"domain": "dom_a", "score": 0.50} for i in range(6)},
        **{f"b_{i}": {"domain": "dom_b", "score": 0.50} for i in range(6)},
    }
    cands_dw = {
        "a_specialist": {
            **{f"a_{i}": {"domain": "dom_a", "score": 0.90} for i in range(6)},
            **{f"b_{i}": {"domain": "dom_b", "score": 0.45} for i in range(6)},
        },
        "b_specialist": {
            **{f"a_{i}": {"domain": "dom_a", "score": 0.45} for i in range(6)},
            **{f"b_{i}": {"domain": "dom_b", "score": 0.80} for i in range(6)},
        },
    }
    res_dw_b = double_checked_acceptance(
        cands_dw, parent_dw, mode="consensus", seed=42, domain_weights={"dom_a": 0.1, "dom_b": 0.9}
    )
    assert res_dw_b["accepted"] is True
    assert res_dw_b["winner_id"] == "b_specialist"
    assert res_dw_b["unbiased_cross_gain"] == pytest.approx(0.1 * (-0.05) + 0.9 * 0.30, abs=1e-6)


# ---------------------------------------------------------------------------
# 2. Decision #3B: CV-LB Divergence Breaker
# ---------------------------------------------------------------------------


def test_cv_lb_divergence_reproduces_ntl_jiajia_and_passes_aligned_trajectory():
    # NTL jiajia incident: 0.8771 local CV vs 0.778 online LB -> 12.7% relative gap!
    res_ntl = check_cv_lb_divergence([(0.8771, 0.778)], direction="max")
    assert res_ntl["diverged"] is True
    assert res_ntl["warning"] is True
    assert res_ntl["status"] == "BLOCKED_CV_LB_DIVERGENCE"
    assert res_ntl["recommended_action"] == "RECALIBRATE_VALIDATION_SPLIT"
    assert res_ntl["abs_gap"] == pytest.approx(0.0991, abs=1e-4)
    assert res_ntl["rel_gap"] >= 0.12
    assert res_ntl["spearman_rho"] is None

    # Aligned trajectory: 0.78 -> 0.79 -> 0.80 vs 0.77 -> 0.78 -> 0.79
    aligned = [
        {"local_cv": 0.78, "online_lb": 0.77},
        {"local_cv": 0.79, "online_lb": 0.78},
        {"local_cv": 0.80, "online_lb": 0.79},
    ]
    res_ok = check_cv_lb_divergence(aligned, direction="max")
    assert res_ok["diverged"] is False
    assert res_ok["warning"] is False
    assert res_ok["status"] == "OK"
    assert res_ok["spearman_rho"] == pytest.approx(1.0, abs=1e-6)
    assert res_ok["stalled_high_cv_streak"] == 0


def test_cv_lb_divergence_rules_a_b_warning_and_min_direction():
    # Rule (b): small gap (< 5%) but 3 consecutive CV-up / LB-flat-or-regressed submits
    stalled_3 = [
        (0.800, 0.795),
        (0.810, 0.795),
        (0.820, 0.794),
        (0.830, 0.794),
    ]
    res_b = check_cv_lb_divergence(stalled_3, direction="max")
    assert res_b["diverged"] is True
    assert res_b["status"] == "BLOCKED_CV_LB_DIVERGENCE"
    assert res_b["stalled_high_cv_streak"] == 3

    # Rule (a): moderate gap (5%-10%) + low Spearman correlation
    decorrelated = [
        (0.81, 0.78),
        (0.83, 0.77),
        (0.84, 0.77),
    ]
    res_a = check_cv_lb_divergence(decorrelated, direction="max")
    assert res_a["diverged"] is True
    assert res_a["status"] == "BLOCKED_CV_LB_DIVERGENCE"
    assert res_a["spearman_rho"] is not None and res_a["spearman_rho"] < 0.2

    # Warning-only on 1 point with moderate 6.5% gap (between 5% and 10%)
    res_warn = check_cv_lb_divergence([(0.852, 0.800)], direction="max")
    assert res_warn["diverged"] is False
    assert res_warn["warning"] is True
    assert res_warn["status"] == "WARNING_CV_LB_GAP"

    # Direction="min": aligned lower-is-better passes; CV-down / LB-flat x3 blocks
    res_min_ok = check_cv_lb_divergence([(1.00, 1.02), (0.95, 0.97), (0.90, 0.92)], direction="min")
    assert res_min_ok["diverged"] is False
    assert res_min_ok["spearman_rho"] == pytest.approx(1.0, abs=1e-6)

    res_min_bad = check_cv_lb_divergence(
        [(1.00, 1.01), (0.99, 1.01), (0.98, 1.02), (0.97, 1.02)],
        direction="min",
    )
    assert res_min_bad["diverged"] is True
    assert res_min_bad["stalled_high_cv_streak"] == 3


def test_extract_cv_lb_pairs_from_ledger(tmp_path: Path):
    ledger = ExperimentLedger(tmp_path)
    ledger.ensure_initialized(spec={"project_name": "cv-lb-extract"})
    now = datetime.now(timezone.utc)
    ledger.append_record(
        ExperimentRecord(
            exp_id="e1",
            created_at_utc=(now - timedelta(hours=2)).isoformat(),
            branch="b1",
            formal_public_score=0.778,
            splits={
                SplitTier.AUDIT.value: SplitResult(tier="audit", complete=True, mean_score=0.8771).to_dict()
            },
        )
    )
    pairs = extract_cv_lb_pairs_from_ledger(tmp_path)
    assert len(pairs) == 1
    assert pairs[0]["local_cv"] == pytest.approx(0.8771)
    assert pairs[0]["online_lb"] == pytest.approx(0.778)
    verdict = check_cv_lb_divergence(pairs)
    assert verdict["status"] == "BLOCKED_CV_LB_DIVERGENCE"


# ---------------------------------------------------------------------------
# 3. Decision #5A: Code-Without-CV Churn Guard
# ---------------------------------------------------------------------------


def test_code_without_cv_guard_blocks_6_commits_then_clears_after_verified_cv(tmp_path: Path):
    _init_git_repo(tmp_path, author_name="Alice", author_email="alice@example.com")
    (tmp_path / ".gitignore").write_text(".autoresearch/\n.rsi_daemon/\n", encoding="utf-8")

    for i in range(6):
        author = "Alice" if i < 4 else "Bob"
        _git(tmp_path, "config", "user.name", author)
        (tmp_path / f"mod_{i}.py").write_text(f"VAL_{i} = {i}\n", encoding="utf-8")
        _git(tmp_path, "add", ".")
        _git(tmp_path, "commit", "-m", f"commit {i}")

    blocked = check_code_without_cv_guard(tmp_path)
    assert blocked["blocked"] is True
    assert blocked["status"] == "BLOCKED_UNSCORED_CODE_CHURN"
    assert blocked["git_available"] is True
    assert blocked["has_verified_cv"] is False
    assert blocked["commits_since_cv"] == 6
    assert blocked["by_author"] == {"Alice": 4, "Bob": 2}
    assert blocked["allowed_change_classes"] == [
        "baseline_score_run",
        "audit_certification",
        "validation_recalibration",
    ]

    # Logging an unverified RUNNING record must NOT clear the guard
    ledger = ExperimentLedger(tmp_path)
    ledger.ensure_initialized(spec={"project_name": "churn-test"})
    ledger.append_record(
        ExperimentRecord(
            exp_id="exp_running",
            created_at_utc=(datetime.now(timezone.utc) + timedelta(seconds=2)).isoformat(),
            branch="b1",
            status="RUNNING",
        )
    )
    still_blocked = check_code_without_cv_guard(tmp_path)
    assert still_blocked["blocked"] is True

    # Appending a verified Full-CV event strictly after those commits clears the guard!
    ledger.append_record(
        ExperimentRecord(
            exp_id="exp_cv_1",
            created_at_utc=(datetime.now(timezone.utc) + timedelta(seconds=5)).isoformat(),
            branch="b1",
            status="COMPLETED",
            splits={
                SplitTier.AUDIT.value: SplitResult(tier="audit", complete=True, mean_score=0.81).to_dict(),
            },
        )
    )
    cleared = check_code_without_cv_guard(tmp_path)
    assert cleared["blocked"] is False
    assert cleared["status"] == "OK"
    assert cleared["has_verified_cv"] is True
    assert cleared["commits_since_cv"] == 0
    assert cleared["added_lines_since_cv"] == 0


def test_code_without_cv_guard_line_threshold_and_non_git_dir(tmp_path: Path):
    # Non-git directory handled gracefully
    non_git = tmp_path / "plain_dir"
    non_git.mkdir()
    res_plain = check_code_without_cv_guard(non_git)
    assert res_plain["git_available"] is False
    assert res_plain["blocked"] is False
    assert res_plain["status"] == "OK"

    # Single huge commit exceeding 3000 lines triggers BLOCKED_UNSCORED_CODE_CHURN
    repo = tmp_path / "big_commit_repo"
    repo.mkdir()
    _init_git_repo(repo)
    (repo / "huge.py").write_text("\n".join(f"x_{i} = {i}" for i in range(3100)) + "\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "huge unscored dump")

    res_big = check_code_without_cv_guard(repo, max_commits_without_cv=5, max_lines_without_cv=3000)
    assert res_big["blocked"] is True
    assert res_big["status"] == "BLOCKED_UNSCORED_CODE_CHURN"
    assert res_big["commits_since_cv"] == 1
    assert res_big["added_lines_since_cv"] >= 3100


# ---------------------------------------------------------------------------
# 4. Decision #5B: Time-to-First-Score Watchdog & Unified Runner
# ---------------------------------------------------------------------------


def test_time_to_first_score_flags_overdue_after_45_min_and_clears_on_first_cv(tmp_path: Path):
    _init_git_repo(tmp_path)
    (tmp_path / "baseline.py").write_text("print('init')\n", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "initial commit")

    now = time.time()
    # Within 10 minutes -> not overdue yet
    pending = check_time_to_first_score(tmp_path, deadline_minutes=30.0, now_ts=now + 10 * 60)
    assert pending["has_first_score"] is False
    assert pending["overdue"] is False

    # After 45 minutes with 0 scores -> FIRST_SCORE_OVERDUE
    overdue = check_time_to_first_score(tmp_path, deadline_minutes=30.0, now_ts=now + 45 * 60)
    assert overdue["has_first_score"] is False
    assert overdue["overdue"] is True
    assert overdue["status"] == "FIRST_SCORE_OVERDUE"
    assert overdue["elapsed_minutes"] >= 44.5
    assert overdue["action"] == "RUN_MINIMAL_END_TO_END_BASELINE_NOW"

    # Log 1 verified CV score into .rsi_daemon/cv_ledger.jsonl -> clears!
    rsi_dir = tmp_path / ".rsi_daemon"
    rsi_dir.mkdir(parents=True, exist_ok=True)
    (rsi_dir / "cv_ledger.jsonl").write_text(
        json.dumps(
            {
                "at_utc": datetime.now(timezone.utc).isoformat(),
                "candidate_score": 0.79,
                "is_full_cv": True,
                "verified": True,
                "error": "",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cleared = check_time_to_first_score(tmp_path, deadline_minutes=30.0, now_ts=now + 45 * 60)
    assert cleared["has_first_score"] is True
    assert cleared["overdue"] is False
    assert cleared["status"] == "OK"


def test_time_to_first_score_uses_project_spec_mtime_without_git(tmp_path: Path):
    ar_dir = tmp_path / ".autoresearch"
    ar_dir.mkdir(parents=True, exist_ok=True)
    spec_path = ar_dir / "project_spec.json"
    spec_path.write_text(json.dumps({"project_name": "no-git-proj"}), encoding="utf-8")
    old_ts = time.time() - 45 * 60
    os.utime(spec_path, (old_ts, old_ts))

    res = check_time_to_first_score(tmp_path, deadline_minutes=30.0)
    assert res["has_first_score"] is False
    assert res["overdue"] is True
    assert res["status"] == "FIRST_SCORE_OVERDUE"
    assert res["elapsed_minutes"] >= 44.5


def test_run_all_discovery_guardrails_aggregates_all_three_breakers(tmp_path: Path):
    _init_git_repo(tmp_path)
    (tmp_path / ".gitignore").write_text(".autoresearch/\n", encoding="utf-8")
    for i in range(6):
        (tmp_path / f"f_{i}.py").write_text(f"a = {i}\n", encoding="utf-8")
        _git(tmp_path, "add", ".")
        _git(tmp_path, "commit", "-m", f"c{i}")

    now = time.time()
    bad = run_all_discovery_guardrails(
        tmp_path,
        direction="max",
        paired_points=[(0.8771, 0.778)],
        now_ts=now + 45 * 60,
    )
    assert bad["ok"] is False
    assert set(bad["blocking_reasons"]) == {
        "BLOCKED_CV_LB_DIVERGENCE",
        "BLOCKED_UNSCORED_CODE_CHURN",
        "FIRST_SCORE_OVERDUE",
    }

    # Log verified CV with aligned LB -> all three guardrails turn green
    ledger = ExperimentLedger(tmp_path)
    ledger.ensure_initialized(spec={"project_name": "unified-ok"})
    ledger.append_record(
        ExperimentRecord(
            exp_id="aligned_1",
            created_at_utc=(datetime.now(timezone.utc) + timedelta(seconds=5)).isoformat(),
            branch="b1",
            formal_public_score=0.79,
            splits={
                SplitTier.AUDIT.value: SplitResult(tier="audit", complete=True, mean_score=0.80).to_dict(),
            },
        )
    )
    good = run_all_discovery_guardrails(tmp_path, direction="max", now_ts=now + 45 * 60)
    assert good["ok"] is True
    assert good["blocking_reasons"] == []
    assert good["cv_lb_divergence"]["status"] == "OK"
    assert good["code_churn"]["status"] == "OK"
    assert good["first_score"]["status"] == "OK"
