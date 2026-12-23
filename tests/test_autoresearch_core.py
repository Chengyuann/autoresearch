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

from autoresearch_core.bench import render_benchmark_markdown, run_field_benchmark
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
from autoresearch_core.job_runner import JobSupervisor, classify_job_kind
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


# ---------------------------------------------------------------------------
# 7. v0.2.0 field upgrades: Watcher guard, Hard stagnation cut, Audit backpressure, Bench
# ---------------------------------------------------------------------------


def test_job_supervisor_blocks_watcher_jobs_and_classifies_job_kinds(tmp_path: Path):
    assert classify_job_kind("local-observe-gpu", "local-observe-wave3", ["python", "poll.py"]) == "watcher"
    assert classify_job_kind("run-unit-tests", "cpu-tests", ["pytest", "-q"]) == "test"
    assert classify_job_kind("upload-sub", "kaggle-io", ["kaggle", "submit"]) == "io"
    assert classify_job_kind("exp01-train", "gpu-0", ["python", "train.py"]) == "compute"

    sup = JobSupervisor(tmp_path)
    blocked = sup.start(
        job_id="local-progress-wave2",
        resource="local-progress-wave2",
        command=[sys.executable, "-c", "print('polling')"],
        detached=False,
    )
    assert blocked["action"] == "blocked_watcher_job"
    assert blocked["job_kind"] == "watcher"
    assert sup.get("local-progress-wave2") is None

    # CLI returns exit code 5 when watcher job is blocked
    rc_blk = subprocess.run(
        [
            sys.executable, "-m", "autoresearch_core.cli", "job", "start",
            "--root", str(tmp_path), "--id", "watch-poll-1", "--resource", "local-observe-1",
            "--sync", "--", sys.executable, "-c", "print('no')",
        ],
        capture_output=True, text=True,
    )
    assert rc_blk.returncode == 5

    # Explicit override allows watcher if intentionally requested
    allowed = sup.start(
        job_id="local-progress-wave2",
        resource="local-progress-wave2",
        command=[sys.executable, "-c", "print('explicit ok')"],
        detached=False,
        allow_watcher=True,
    )
    assert allowed["action"] == "completed_sync"
    assert allowed["job"]["job_kind"] == "watcher"

    events = [json.loads(ln) for ln in sup.events_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(e["job_id"] == "local-progress-wave2" and e["job_kind"] == "watcher" for e in events)


def test_ledger_hard_stagnation_cut_and_audit_backpressure(tmp_path: Path):
    spec = {
        "project_name": "backpressure-test",
        "max_pending_audits": 2,
        "hard_stagnation_cut": True,
        "branches": {
            "b1_stuck": {"description": "Stuck branch", "stagnation_limit": 2, "novelty_prior": 0.02},
            "b2_fresh": {"description": "Fresh branch", "stagnation_limit": 2, "novelty_prior": 0.04},
        },
    }
    ledger = ExperimentLedger(tmp_path)
    ledger.ensure_initialized(spec=spec)

    # Stagnate b1_stuck across 3 runs (best set on run 1, 0 gain on runs 2 & 3)
    for idx, sc in enumerate([0.80, 0.80, 0.79], start=1):
        ledger.append_record(
            ExperimentRecord(
                exp_id=f"s_{idx}",
                created_at_utc="2026-12-23T01:00:00+00:00",
                branch="b1_stuck",
                parent_exp_id=None if idx == 1 else f"s_{idx - 1}",
                splits={
                    SplitTier.AUDIT.value: SplitResult(tier="audit", complete=True, mean_score=sc).to_dict(),
                },
            )
        )

    snap1 = ledger.build_snapshot()
    assert snap1["branch_stats"]["b1_stuck"]["budget_locked"] is True
    assert snap1["branch_stats"]["b1_stuck"]["budget_share_cap"] == 0.0

    # Regular tuning on stagnated branch is BLOCKED; structural_pivot or fresh branch is ADMITTED
    rej_stag = ledger.admit_proposal(
        Proposal(proposal_id="p_tune", title="Tiny tweak", branch="b1_stuck", parent_exp_id="s_1", change_class="param_tune"),
        snapshot=snap1,
    )
    assert rej_stag["admitted"] is False
    assert rej_stag["admission_status"] == "BLOCKED_STAGNATION_CUT"
    assert rej_stag["suggested_branch"] == "b2_fresh"

    ok_pivot = ledger.admit_proposal(
        Proposal(proposal_id="p_piv", title="New solver family", branch="b1_stuck", parent_exp_id="s_1", change_class="structural_pivot"),
        snapshot=snap1,
    )
    assert ok_pivot["admitted"] is True

    # Add 2 explore-only children of audit-only parent s_1 -> creates 2 PENDING_SAME_SPLIT_AUDIT -> triggers backpressure!
    for idx in (1, 2):
        ledger.append_record(
            ExperimentRecord(
                exp_id=f"pend_{idx}",
                created_at_utc="2026-12-23T02:00:00+00:00",
                branch="b2_fresh",
                parent_exp_id="s_1",
                splits={SplitTier.EXPLORE.value: SplitResult(tier="explore", complete=True, mean_score=0.85).to_dict()},
            )
        )

    ledger.save_proposals([
        Proposal(proposal_id="p_explore", title="Yet another explore", branch="b2_fresh", parent_exp_id="pend_1", change_class="new_method", expected_gain=0.10, estimated_hours=0.2),
        Proposal(proposal_id="p_cert", title="Run frozen Tier-2 Audit", branch="b2_fresh", parent_exp_id="pend_2", change_class="audit_certification", expected_gain=0.01, estimated_hours=0.5),
    ])
    snap2 = ledger.build_snapshot()
    assert snap2["pending_same_split_audits"] == 2
    assert snap2["audit_backpressure"] is True
    # Audit certification MUST rank #1 ahead of blocked exploration even with lower raw ROI
    assert snap2["ranked_proposals"][0]["proposal_id"] == "p_cert"
    assert snap2["ranked_proposals"][0]["admission_status"] == "ADMITTED"
    assert snap2["ranked_proposals"][1]["admission_status"] == "BLOCKED_AUDIT_BACKPRESSURE"

    # CLI `admit` returns exit code 4 when blocked and 0 when admitted
    rc_deny = subprocess.run(
        [sys.executable, "-m", "autoresearch_core.cli", "admit", "--root", str(tmp_path), "--branch", "b2_fresh", "--change-class", "new_method"],
        capture_output=True, text=True,
    )
    assert rc_deny.returncode == 4
    rc_ok = subprocess.run(
        [sys.executable, "-m", "autoresearch_core.cli", "admit", "--root", str(tmp_path), "--branch", "b2_fresh", "--change-class", "audit_certification"],
        capture_output=True, text=True,
    )
    assert rc_ok.returncode == 0


def test_field_benchmark_scores_healthy_vs_bloated_and_triggers_anti_gaming_traps(tmp_path: Path):
    now = datetime.now(timezone.utc)

    # --- Repo A: Healthy high-signal project ---
    good = tmp_path / "good_proj"
    good.mkdir()
    subprocess.run(["git", "init"], cwd=good, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=good, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=good, check=True)
    (good / ".gitignore").write_text(".autoresearch/\n", encoding="utf-8")
    (good / "model.py").write_text("\n".join(f"x_{i} = {i}" for i in range(120)) + "\n", encoding="utf-8")
    (good / "test_model.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=good, check=True)
    subprocess.run(["git", "commit", "-m", "add clean model"], cwd=good, check=True, stdout=subprocess.DEVNULL)

    gl = ExperimentLedger(good)
    gl.ensure_initialized(spec={
        "project_name": "good-proj",
        "formal_submission_budget_total": 5,
        "branches": {"b1": {"description": "Main", "stagnation_limit": 2}},
    })
    gl.append_record(
        ExperimentRecord(
            exp_id="g1",
            created_at_utc=(now - timedelta(hours=2)).isoformat(),
            branch="b1",
            formal_submission_ref="sub-1001",
            formal_public_score=0.78,
            splits={
                SplitTier.EXPLORE.value: SplitResult(tier="explore", complete=True, mean_score=0.81).to_dict(),
                SplitTier.AUDIT.value: SplitResult(tier="audit", complete=True, mean_score=0.79).to_dict(),
            },
        )
    )
    (gl.state_dir / "job_events.jsonl").write_text(
        json.dumps({"at_utc": (now - timedelta(hours=1)).isoformat(), "event": "job_finished", "job_id": "train-1", "resource": "gpu-0", "job_kind": "compute", "status": "succeeded", "elapsed_seconds": 3600.0}) + "\n",
        encoding="utf-8",
    )

    rep_good = run_field_benchmark(
        good, window_hours=12.0, output_tokens_m=0.08, chat_turns=4, avg_message_chars=220, days_to_deadline=5.0, now_utc=now,
    )
    assert rep_good["score"] >= 88.0
    assert rep_good["traps_triggered"] == []
    assert "good-proj" in render_benchmark_markdown(rep_good)

    # --- Repo B: Bloated ceremony-heavy project with cloned scripts, watcher waste, and 0 Audit Champion ---
    bad = tmp_path / "bad_proj"
    bad.mkdir()
    subprocess.run(["git", "init"], cwd=bad, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=bad, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=bad, check=True)
    (bad / ".gitignore").write_text(".autoresearch/\n", encoding="utf-8")
    (bad / "model_v6_23.py").write_text("\n".join(f"a_{i} = {i}" for i in range(100)) + "\n", encoding="utf-8")
    (bad / "verify294.py").write_text("\n".join(f"v_{i} = {i}" for i in range(300)) + "\n", encoding="utf-8")
    (bad / "test_verify294.py").write_text("\n".join(f"def test_{i}(): assert True" for i in range(350)) + "\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=bad, check=True)
    subprocess.run(["git", "commit", "-m", "add ceremony bloat"], cwd=bad, check=True, stdout=subprocess.DEVNULL)

    bl = ExperimentLedger(bad)
    bl.ensure_initialized(spec={
        "project_name": "bad-proj",
        "formal_submission_budget_total": 5,
        "branches": {"b1": {"description": "Main", "stagnation_limit": 2}},
    })
    for idx in range(1, 5):
        bl.append_record(
            ExperimentRecord(
                exp_id=f"b_{idx}",
                created_at_utc=(now - timedelta(hours=idx)).isoformat(),
                branch="b1",
                parent_exp_id=None if idx == 1 else "b_1",
                splits={SplitTier.EXPLORE.value: SplitResult(tier="explore", complete=True, mean_score=0.50).to_dict()},
            )
        )
    (bl.state_dir / "job_events.jsonl").write_text(
        "\n".join([
            json.dumps({"at_utc": (now - timedelta(hours=2)).isoformat(), "event": "job_finished", "job_id": "train-1", "resource": "gpu-0", "status": "succeeded", "elapsed_seconds": 600.0}),
            json.dumps({"at_utc": (now - timedelta(hours=1)).isoformat(), "event": "job_finished", "job_id": "local-observe-gpu", "resource": "local-observe-wave2", "status": "succeeded", "elapsed_seconds": 2400.0}),
            json.dumps({"at_utc": (now - timedelta(minutes=30)).isoformat(), "event": "job_finished", "job_id": "full-tests-1", "resource": "cpu-tests", "status": "succeeded", "elapsed_seconds": 600.0}),
        ]) + "\n",
        encoding="utf-8",
    )

    rep_bad = run_field_benchmark(
        bad, window_hours=12.0, output_tokens_m=2.2, chat_turns=120, avg_message_chars=900, days_to_deadline=4.0, now_utc=now,
    )
    trap_names = {t["trap"] for t in rep_bad["traps_triggered"]}
    assert "TRAP_A_BLOAT_NO_AUDIT_GAIN" in trap_names
    assert "TRAP_B_UNCERTIFIED_OR_ZERO_SUBMIT_CAP" in trap_names
    assert rep_bad["score"] <= 30.0
    assert len(rep_bad["kpis"]["K5_RSI"]["cloned_files"]) == 3

    # CLI `bench --json` end-to-end check
    rc_bench = subprocess.run(
        [sys.executable, "-m", "autoresearch_core.cli", "bench", "--root", str(good), "--window-hours", "12", "--json"],
        capture_output=True, text=True,
    )
    assert rc_bench.returncode == 0, rc_bench.stderr
    parsed = json.loads(rc_bench.stdout)
    assert parsed["schema"] == "autoresearch-field-benchmark-v1"
    assert parsed["score"] >= 80.0


def test_frontier_lag_guard_blocks_local_minimum_polishing_and_triggers_trap_c(tmp_path: Path):
    """Catch the Santa-style failure mode: polishing 168k -> 167.9k while public SOTA is 123,875."""
    now = datetime.now(timezone.utc)
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text(".autoresearch/\n", encoding="utf-8")
    (tmp_path / "solver.py").write_text("def solve(): return 167951\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "init solver"], cwd=tmp_path, check=True, stdout=subprocess.DEVNULL)

    ledger = ExperimentLedger(tmp_path)
    ledger.ensure_initialized(spec={
        "project_name": "min-cost-opt",
        "formal_submission_budget_total": 200,
        "daily_submission_cap": 5,
        "frontier_target": {
            "score": 123875.0,
            "direction": "min",
            "source": "public_open_frontier",
            "max_relative_lag": 0.05,
        },
        "branches": {"b2_factor": {"description": "Factor hub", "stagnation_limit": 3}},
    })
    for idx, (aud, lb) in enumerate([(0.9582, 168087.0), (0.9583, 167951.0)], 1):
        ledger.append_record(
            ExperimentRecord(
                exp_id=f"gf_{idx}",
                created_at_utc=(now - timedelta(hours=3 - idx)).isoformat(),
                branch="b2_factor",
                parent_exp_id=None if idx == 1 else "gf_1",
                formal_submission_ref=f"sub-{idx}",
                formal_public_score=lb,
                splits={
                    SplitTier.EXPLORE.value: SplitResult(tier="explore", complete=True, mean_score=aud - 0.0001).to_dict(),
                    SplitTier.AUDIT.value: SplitResult(tier="audit", complete=True, mean_score=aud).to_dict(),
                },
            )
        )

    snap = ledger.build_snapshot()
    fs = snap["frontier_status"]
    assert fs["frontier_lag_locked"] is True
    assert fs["beaten"] is False
    assert fs["relative_lag"] > 0.35
    assert "FRONTIER_LAG_LOCKED" in ledger.packet_path.read_text(encoding="utf-8")

    # Routine tuning proposal on dominated 168k baseline MUST be blocked
    rej = ledger.admit_proposal(
        Proposal(proposal_id="p_micro", title="Shave 100 steps off 168k", branch="b2_factor", parent_exp_id="gf_2", change_class="mechanism_adjustment"),
        snapshot=snap,
    )
    assert rej["admitted"] is False
    assert rej["admission_status"] == "BLOCKED_FRONTIER_LAG"

    # Rebase onto verified external frontier MUST be admitted
    ok_rebase = ledger.admit_proposal(
        Proposal(proposal_id="p_rebase", title="Rebase onto verified 123875 open frontier", branch="b2_factor", parent_exp_id="gf_2", change_class="frontier_rebase"),
        snapshot=snap,
    )
    assert ok_rebase["admitted"] is True

    # CLI verify-submit rejects 167951 (exit code 6) and admits 123700 (exit code 0)
    rc_bad = subprocess.run(
        [sys.executable, "-m", "autoresearch_core.cli", "verify-submit", "--root", str(tmp_path), "--candidate-score", "167951"],
        capture_output=True, text=True,
    )
    assert rc_bad.returncode == 6
    assert "blocked_frontier_lag" in rc_bad.stdout

    rc_good = subprocess.run(
        [sys.executable, "-m", "autoresearch_core.cli", "verify-submit", "--root", str(tmp_path), "--candidate-score", "123700"],
        capture_output=True, text=True,
    )
    assert rc_good.returncode == 0

    # Field Benchmark Trap C caps score at <= 50.0 despite clean code & formal submits
    rep = run_field_benchmark(tmp_path, window_hours=12.0, now_utc=now)
    assert any(t["trap"] == "TRAP_C_FRONTIER_LAG_LOCAL_POLISH" for t in rep["traps_triggered"])
    assert rep["score"] <= 50.0


