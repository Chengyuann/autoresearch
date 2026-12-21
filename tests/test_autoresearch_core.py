"""Comprehensive unit & regression tests for AutoResearch vNext.

Explicitly covers every critical invariant and bug uncovered across the three
production frameworks during multi-model review.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from autoresearch_core.diff_replay import (
    EpisodeReplayInput,
    LiveEpisodeOutcome,
    behavior_digest,
    plan_domain_diff,
    verify_canaries_and_merge,
)
from autoresearch_core.evaluator import (
    audit_python_source,
    evaluate_promotion_gate,
    select_audit_champion,
    stratified_paired_bootstrap,
)
from autoresearch_core.job_runner import JobSupervisor
from autoresearch_core.ledger import ExperimentLedger
from autoresearch_core.models import (
    ExperimentRecord,
    FailureClass,
    Proposal,
    SplitResult,
    SplitTier,
)
from autoresearch_core.security import (
    anonymize_task_id,
    check_submission_quota,
    require_clean_git_snapshot,
    scan_sensitive_payload,
    seal_artifact_manifest,
    sha256_file,
    verify_frozen_files,
)


def _make_per_task(scores_by_domain):
    out = {}
    for dom, vals in scores_by_domain.items():
        for idx, s in enumerate(vals):
            out[f"{dom}_{idx}"] = {"domain": dom, "score": float(s)}
    return out


# ---------------------------------------------------------------------------
# 1. Regression tests for W-1: Strict same-tier comparison & Audit champion
# ---------------------------------------------------------------------------


def test_same_tier_gate_blocks_regressed_child_even_when_parent_has_harder_audit():
    """Regression test: blocks a child that regresses on explore even if parent has a harder audit.

    Parent v6_0 has explore=0.8603 and harder audit=0.8281.
    Child v6_6 regresses on explore (0.8536, +0/-2) with +15 AST branches and no audit.
    Strict same-tier comparison MUST compare explore vs explore and BLOCK v6_6.
    """
    parent_tasks = _make_per_task({"alf": [1.0] * 10, "ws": [0.9] * 10, "hp": [0.6809] * 10})
    child_tasks = _make_per_task({"alf": [1.0] * 10, "ws": [0.9] * 8 + [0.8, 0.8], "hp": [0.6809] * 10})

    parent = ExperimentRecord(
        exp_id="v6_0",
        created_at_utc="2026-12-20T14:00:00+00:00",
        branch="b1",
        ast_branches=100,
        splits={
            SplitTier.EXPLORE.value: SplitResult(
                tier="explore", complete=True, mean_score=0.8603, cross_domain_std=0.10, per_task=parent_tasks
            ).to_dict(),
            SplitTier.AUDIT.value: SplitResult(
                tier="audit", complete=True, mean_score=0.8281, cross_domain_std=0.11
            ).to_dict(),
        },
    )
    child = ExperimentRecord(
        exp_id="v6_6",
        created_at_utc="2026-12-21T07:00:00+00:00",
        branch="b1",
        parent_exp_id="v6_0",
        ast_branches=115,
        splits={
            SplitTier.EXPLORE.value: SplitResult(
                tier="explore", complete=True, mean_score=0.8536, cross_domain_std=0.10, per_task=child_tasks
            ).to_dict(),
        },
    )

    res = evaluate_promotion_gate(child, parent)
    assert res["compared_tier"] == "explore"
    assert res["gate"] == "BLOCKED_FLAT_OR_REGRESSED_COMPLEXITY"
    assert res["delta_ast_branches"] == 15


def test_audit_champion_never_beaten_by_unaudited_high_explore_node():
    """Reproduces v6_1 (explore=0.8714, no audit) vs v6_7 (audit=0.8312)."""
    v6_0 = ExperimentRecord(
        exp_id="v6_0",
        created_at_utc="2026-12-20T14:00:00+00:00",
        branch="b1",
        ast_branches=100,
        splits={
            SplitTier.EXPLORE.value: SplitResult(tier="explore", complete=True, mean_score=0.8603, cross_domain_std=0.10).to_dict(),
            SplitTier.AUDIT.value: SplitResult(tier="audit", complete=True, mean_score=0.8281, cross_domain_std=0.11).to_dict(),
        },
    )
    v6_1 = ExperimentRecord(
        exp_id="v6_1",
        created_at_utc="2026-12-20T16:00:00+00:00",
        branch="b1",
        parent_exp_id="v6_0",
        ast_branches=120,
        splits={
            SplitTier.EXPLORE.value: SplitResult(tier="explore", complete=True, mean_score=0.8714, cross_domain_std=0.09).to_dict(),
        },
    )
    v6_7 = ExperimentRecord(
        exp_id="v6_7",
        created_at_utc="2026-12-21T09:00:00+00:00",
        branch="b1",
        parent_exp_id="v6_0",
        ast_branches=113,
        splits={
            SplitTier.EXPLORE.value: SplitResult(tier="explore", complete=True, mean_score=0.8603, cross_domain_std=0.10).to_dict(),
            SplitTier.AUDIT.value: SplitResult(tier="audit", complete=True, mean_score=0.8312, cross_domain_std=0.10).to_dict(),
        },
    )

    records = [v6_0, v6_1, v6_7]
    by_id = {r.exp_id: r for r in records}
    gates = {r.exp_id: evaluate_promotion_gate(r, by_id.get(r.parent_exp_id)) for r in records}

    assert gates["v6_1"]["gate"] == "ELIGIBLE_EXPLORE_ONLY"
    assert gates["v6_7"]["gate"] == "ELIGIBLE_AUDIT"

    champ = select_audit_champion(records, gates)
    assert champ is not None
    assert champ.exp_id == "v6_7"


def test_missing_common_split_returns_pending_same_split_audit():
    parent = ExperimentRecord(
        exp_id="p",
        created_at_utc="2026-12-20T00:00:00+00:00",
        branch="b1",
        splits={SplitTier.AUDIT.value: SplitResult(tier="audit", complete=True, mean_score=0.80).to_dict()},
    )
    child = ExperimentRecord(
        exp_id="c",
        created_at_utc="2026-12-21T00:00:00+00:00",
        branch="b1",
        parent_exp_id="p",
        splits={SplitTier.EXPLORE.value: SplitResult(tier="explore", complete=True, mean_score=0.90).to_dict()},
    )
    res = evaluate_promotion_gate(child, parent)
    assert res["gate"] == "PENDING_SAME_SPLIT_AUDIT"
    assert res["compared_tier"] is None


# ---------------------------------------------------------------------------
# 2. Regression tests for W-5 & W-6: Stratified bootstrap & true AST stripping
# ---------------------------------------------------------------------------


def test_stratified_paired_bootstrap_preserves_equal_domain_weights():
    # Domain A has 30 tasks (+0.30 gain); Domains B and C have 60 tasks each (0.00 gain).
    # Equal-domain weighted delta must be (0.30 + 0 + 0) / 3 = +0.10, NOT pooled +0.06.
    parent = _make_per_task({"alf": [0.5] * 30, "ws": [0.8] * 60, "hp": [0.7] * 60})
    cand = _make_per_task({"alf": [0.8] * 30, "ws": [0.8] * 60, "hp": [0.7] * 60})
    res = stratified_paired_bootstrap(cand, parent, n_boot=500, seed=7)
    assert res is not None
    assert abs(res["weighted_delta"] - 0.10) < 1e-6
    assert res["ci95_low"] > 0.09


def test_ast_audit_strips_docstrings_and_detects_real_code_patterns():
    parent_src = '''"""Module mentioning banned_keyword only in docstring."""
def run(x):
    """Also mentions banned_keyword in docstring."""
    if x > 0:
        return "common phrase"
    return "fallback"
'''
    child_clean = '''"""Module mentioning banned_keyword only in docstring."""
def run(x):
    """Docstring banned_keyword ignored."""
    if x > 0 and x < 10:
        return "common phrase"
    return "rare_overfit_phrase"
'''
    child_dirty = '''def run(x):
    if "banned_keyword" in str(x):
        return "hack"
    return "ok"
'''
    corpus = "common phrase " * 10 + "rare_overfit_phrase " * 2

    res_clean = audit_python_source(
        child_clean,
        parent_src=parent_src,
        narrow_patterns=[r"\bbanned_keyword\b"],
        public_corpus_blob=corpus,
        min_corpus_support=5,
    )
    assert res_clean["parse_ok"] is True
    assert res_clean["narrow_pattern_hits"] == 0
    assert res_clean["delta_ast_branches"] == 1
    assert res_clean["low_support_literals"] == 1

    res_dirty = audit_python_source(child_dirty, narrow_patterns=[r"\bbanned_keyword\b"])
    assert res_dirty["narrow_pattern_hits"] == 1


# ---------------------------------------------------------------------------
# 3. Regression tests for W-6: Mandatory source-change Canary + trace digest
# ---------------------------------------------------------------------------


def test_diff_replay_forces_canary_on_source_change_and_catches_trace_drift():
    episodes = [
        EpisodeReplayInput(
            task_id=f"t{i}",
            domain="ws",
            parent_clean=True,
            parent_score=1.0,
            parent_behavior_digest=behavior_digest([f"step0_{i}", "finish"]),
            recorded_outputs=[f"g0_{i}"],
        )
        for i in range(6)
    ]
    # Zero diverged tasks in Stage-0, yet source SHA changed -> Canary MUST still be scheduled!
    plan = plan_domain_diff(
        domain="ws",
        episodes=episodes,
        parent_replay_fn=lambda tid: [f"g0_{tid[1:]}"],
        cand_replay_fn=lambda tid: [f"g0_{tid[1:]}"],
        parent_source_sha="sha_old",
        cand_source_sha="sha_new",
        canary_count=2,
        seed=1,
    )
    assert plan.diverged == []
    assert len(plan.canary_tasks) == 2

    # Suppose one Canary gets the SAME numeric score (1.0) but a DIFFERENT behavior digest -> MUST invalidate!
    ep_map = {e.task_id: e for e in episodes}
    live = {}
    for idx, tid in enumerate(plan.canary_tasks):
        dig = ep_map[tid].parent_behavior_digest if idx == 0 else "drifted_digest_99"
        live[tid] = LiveEpisodeOutcome(task_id=tid, domain="ws", score=1.0, behavior_digest=dig)

    fallback_called = []

    def fallback_runner(tids):
        fallback_called.extend(tids)
        return {
            t: LiveEpisodeOutcome(task_id=t, domain="ws", score=0.5, behavior_digest="new_trace")
            for t in tids
        }

    merged = verify_canaries_and_merge(
        plan=plan,
        parent_episodes=ep_map,
        live_outcomes=live,
        fallback_full_runner=fallback_runner,
    )
    assert merged["inheritance_valid"] is False
    assert merged["eval_mode"] == "full_fallback_after_canary_drift"
    assert len(fallback_called) == 4
    assert len(merged["scores"]) == 6


# ---------------------------------------------------------------------------
# 4. JobSupervisor tests: mutex, idempotency, timeout, failure classification
# ---------------------------------------------------------------------------


def test_job_supervisor_idempotency_mutex_and_classification(tmp_path: Path):
    sup = JobSupervisor(tmp_path)

    # 1) Sync success + idempotent second call
    r1 = sup.start(
        job_id="job-ok-1",
        resource="cpu-pool",
        command=[sys.executable, "-c", "print('hello ok')"],
        detached=False,
    )
    assert r1["action"] == "completed_sync"
    assert r1["job"]["status"] == "succeeded"
    assert r1["job"]["failure_class"] == FailureClass.NONE.value

    r1_again = sup.start(
        job_id="job-ok-1",
        resource="cpu-pool",
        command=[sys.executable, "-c", "print('should not run')"],
        detached=False,
    )
    assert r1_again["action"] == "existing_idempotent"

    # 2) Resource mutex blocks second live job on same resource
    sleeper = sup.start(
        job_id="job-live-1",
        resource="gpu-0",
        command=[sys.executable, "-c", "import time; time.sleep(3)"],
        timeout_seconds=10,
        detached=True,
    )
    assert sleeper["action"] == "started"
    time.sleep(0.15)
    blocked = sup.start(
        job_id="job-live-2",
        resource="gpu-0",
        command=[sys.executable, "-c", "print('dup')"],
        detached=True,
    )
    assert blocked["action"] == "blocked_resource_busy"
    assert blocked["active_job_id"] == "job-live-1"

    # 3) Timeout -> TRANSIENT_INFRA
    to_res = sup.start(
        job_id="job-timeout",
        resource="cpu-to",
        command=[sys.executable, "-c", "import time; time.sleep(5)"],
        timeout_seconds=1,
        detached=False,
    )
    assert to_res["job"]["status"] == "timed_out"
    assert to_res["job"]["failure_class"] == FailureClass.TRANSIENT_INFRA.value

    # 4) Syntax / KeyError -> CODE_OR_CONTRACT
    code_err = sup.start(
        job_id="job-code-err",
        resource="cpu-err",
        command=[sys.executable, "-c", "raise KeyError('missing_col')"],
        detached=False,
    )
    assert code_err["job"]["status"] == "failed"
    assert code_err["job"]["failure_class"] == FailureClass.CODE_OR_CONTRACT.value

    # 5) Automatic job_events.jsonl emitted
    events = [json.loads(ln) for ln in sup.events_path.read_text().splitlines() if ln.strip()]
    assert any(e["job_id"] == "job-code-err" and e["failure_class"] == "CODE_OR_CONTRACT" for e in events)


# ---------------------------------------------------------------------------
# 5. Ledger tests: UCB, stagnation, proposal_id dedupe, stale expiry, <100 lines
# ---------------------------------------------------------------------------


def test_ledger_ucb_stagnation_proposals_stale_and_packet(tmp_path: Path):
    spec = {
        "project_name": "demo-rsi",
        "formal_submission_budget_total": 5,
        "first_submit_after_audits": 2,
        "stale_in_flight_hours": 24,
        "ucb": {"exploration_weight": 0.05, "cost_penalty_per_hour": 0.01},
        "branches": {
            "b1_cpu": {"description": "CPU branch", "stagnation_limit": 2, "novelty_prior": 0.02},
            "b2_neural": {"description": "Neural branch", "stagnation_limit": 2, "novelty_prior": 0.04},
        },
    }
    ledger = ExperimentLedger(tmp_path)
    ledger.ensure_initialized(spec=spec)

    # Stagnate b1_cpu across 3 runs (1st sets best, 2nd & 3rd fail to improve)
    for idx, sc in enumerate([0.70, 0.70, 0.69], start=1):
        ledger.append_record(
            ExperimentRecord(
                exp_id=f"exp_cpu_{idx}",
                proposal_id=f"prop_{idx}",
                created_at_utc="2026-12-20T10:00:00+00:00",
                branch="b1_cpu",
                parent_exp_id=None if idx == 1 else f"exp_cpu_{idx - 1}",
                git_commit="abc12345" * 5,
                ast_branches=50,
                splits={
                    SplitTier.EXPLORE.value: SplitResult(tier="explore", complete=True, mean_score=sc + 0.03, domain_scores={"a": 1.0, "b": 0.6}).to_dict(),
                    SplitTier.AUDIT.value: SplitResult(tier="audit", complete=True, mean_score=sc, domain_scores={"a": 1.0, "b": sc - 0.1}).to_dict(),
                },
            )
        )

    # Add a 2nd audit-eligible node on b2_neural to trigger milestone warning (0/5 formal used)
    ledger.append_record(
        ExperimentRecord(
            exp_id="exp_nn_1",
            created_at_utc="2026-12-21T01:00:00+00:00",
            branch="b2_neural",
            git_commit="def67890" * 5,
            ast_branches=60,
            splits={
                SplitTier.EXPLORE.value: SplitResult(tier="explore", complete=True, mean_score=0.78, domain_scores={"a": 1.0, "b": 0.56}).to_dict(),
                SplitTier.AUDIT.value: SplitResult(tier="audit", complete=True, mean_score=0.75, domain_scores={"a": 1.0, "b": 0.50}).to_dict(),
            },
        )
    )

    # Add a stale RUNNING record from 72 hours ago -> must auto-expire to STALE_INCOMPLETE
    old_ts = (datetime.now(timezone.utc) - timedelta(hours=72)).isoformat()
    ledger.append_record(
        ExperimentRecord(
            exp_id="exp_zombie",
            created_at_utc=old_ts,
            branch="b1_cpu",
            status="RUNNING",
        )
    )

    # Proposals: prop_1 already completed -> MUST be filtered out; b2_neural should outrank stagnated b1_cpu
    ledger.save_proposals([
        Proposal(proposal_id="prop_1", title="Done proposal", branch="b1_cpu", parent_exp_id=None),
        Proposal(proposal_id="prop_cpu_next", title="More CPU tuning", branch="b1_cpu", parent_exp_id="exp_cpu_1", target_domain="b", expected_gain=0.02, estimated_hours=0.5),
        Proposal(proposal_id="prop_nn_next", title="Neural reranker", branch="b2_neural", parent_exp_id="exp_nn_1", target_domain="b", expected_gain=0.02, estimated_hours=0.5),
    ])

    snap = ledger.build_snapshot()
    assert snap["audit_champion"]["exp_id"] == "exp_nn_1"
    assert snap["branch_stats"]["b1_cpu"]["stagnated"] is True
    assert snap["branch_stats"]["b2_neural"]["stagnated"] is False
    assert snap["in_flight"] == []  # zombie expired!
    zombie_node = next(n for n in snap["nodes"] if n["exp_id"] == "exp_zombie")
    assert zombie_node["status"] == "STALE_INCOMPLETE"
    assert snap["milestone_warning"] is not None

    queued_ids = [p["proposal_id"] for p in snap["ranked_proposals"]]
    assert "prop_1" not in queued_ids
    assert queued_ids[0] == "prop_nn_next"

    packet_lines = ledger.packet_path.read_text(encoding="utf-8").splitlines()
    assert len(packet_lines) < 100


# ---------------------------------------------------------------------------
# 6. Security & CLI end-to-end checks
# ---------------------------------------------------------------------------


def test_security_controls_and_cli_verify_submit(tmp_path: Path):
    # Initialize a clean Git repo
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)

    eval_file = tmp_path / "eval.py"
    eval_file.write_text("SCORE = 1.0\n", encoding="utf-8")
    frozen_sha = sha256_file(eval_file)

    spec_file = tmp_path / "spec.json"
    spec_file.write_text(
        json.dumps({
            "project_name": "cli-test",
            "daily_submission_cap": 5,
            "formal_submission_budget_total": 5,
            "max_concurrent_gpu_slots": 2,
            "frozen_files": {"eval.py": frozen_sha},
        }),
        encoding="utf-8",
    )

    # Random salt anonymization produces distinct hashes across runs
    a1, s1 = anonymize_task_id("task_123")
    a2, s2 = anonymize_task_id("task_123")
    assert s1 != s2 and a1 != a2

    # Sensitive payload scanner catches secret keys and PEM blocks
    leaks = scan_sensitive_payload({"ok": 1, "nested": {"api_key": "sk-123"}})
    assert len(leaks) == 1

    # Quota fallback when GPU is exhausted
    q_gpu_out = check_submission_quota(
        daily_used=1, daily_cap=5, total_used=1, total_cap=5,
        active_gpu_slots=2, max_gpu_slots=2,
    )
    assert q_gpu_out.allowed is False
    assert q_gpu_out.fallback_mode == "cpu_orthogonal_branch"

    # Seal manifest succeeds on clean file
    manifest = seal_artifact_manifest(tmp_path, ["eval.py"])
    assert manifest["files"]["eval.py"]["sha256"] == frozen_sha

    # Commit repo and run CLI init + snapshot + verify-submit
    gitignore = tmp_path / ".gitignore"
    gitignore.write_text(".autoresearch/\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, stdout=subprocess.DEVNULL)

    snap = require_clean_git_snapshot(tmp_path)
    assert snap.is_clean and snap.commit_sha

    rc_init = subprocess.run(
        [sys.executable, "-m", "autoresearch_core.cli", "init", "--root", str(tmp_path), "--spec", str(spec_file)],
        capture_output=True, text=True,
    )
    assert rc_init.returncode == 0

    rc_ver = subprocess.run(
        [sys.executable, "-m", "autoresearch_core.cli", "verify-submit", "--root", str(tmp_path)],
        capture_output=True, text=True,
    )
    assert rc_ver.returncode == 0, rc_ver.stdout + rc_ver.stderr

    # Tamper with frozen file -> verify_frozen_files detects immediately
    eval_file.write_text("SCORE = 9.9\n", encoding="utf-8")
    assert len(verify_frozen_files(tmp_path, {"eval.py": frozen_sha})) == 1
    with pytest.raises(RuntimeError):
        require_clean_git_snapshot(tmp_path)
