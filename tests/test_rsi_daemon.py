"""Unit & regression tests for EventDrivenRSIDaemon, EvolutionaryArchive, and v0.6.0 audit fixes."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from autoresearch_core import bench, diff_replay, evaluator, models
from autoresearch_core.cli import main as cli_main
from autoresearch_core.rsi_daemon import (
    EventDrivenRSIDaemon,
    EvolutionaryArchive,
    LineageSpec,
    ScientistProposal,
)


def _worker_cmd(score, *, verified: bool = True, is_full_cv: bool = True, improved=None):
    code = (
        "import json, os, pathlib; "
        f"payload = {{'candidate_score': {score!r}, 'verified': {verified!r}, "
        f"'is_full_cv': {is_full_cv!r}, 'improved_items': {list(improved or [])!r}, "
        "'worker_host': 'test-node', 'notes': 'synthetic wave'}; "
        "pathlib.Path(os.environ['RSI_RESULT_JSON']).write_text(json.dumps(payload), encoding='utf-8')"
    )
    return [sys.executable, "-c", code]


def test_archive_ucb_cooldown_retirement_and_parent_reset(tmp_path: Path) -> None:
    """P0-2: Lineages retire for current parent after max_zero_gain_per_parent instead of spinning 666 times,
    and automatically un-retire the moment parent frontier improves."""
    arch = EvolutionaryArchive(
        tmp_path,
        project_name="santa-test",
        direction="min",
        zero_gain_strike_limit=1,
        cooldown_waves=2,
        max_zero_gain_per_parent=2,
        initial_best_score=100.0,
    )
    specs = [
        LineageSpec(lineage_id="op_a", family="fam_a", command=["true"]),
        LineageSpec(lineage_id="op_b", family="fam_b", command=["true"]),
    ]

    # Exhaust both op_a and op_b on parent=100.0 (2 zero-gain waves each)
    for idx, lid in enumerate(("op_a", "op_b", "op_a", "op_b"), 1):
        arch.record_outcome(
            wave_id=f"w{idx}", lineage_id=lid, family="fam",
            candidate_score=100.0, is_full_cv=True, verified=True, elapsed_s=1.0, seed=idx,
        )
    assert arch.lineages["op_a"].status == "RETIRED_FOR_PARENT"
    assert arch.lineages["op_b"].status == "RETIRED_FOR_PARENT"

    # Both retired -> MUST return (None, True, True) so daemon asks Scientist to pivot instead of spinning!
    chosen, all_cd, all_ret = arch.select_next_lineage(specs)
    assert chosen is None and all_cd is True and all_ret is True

    # Peer or scientist advances frontier to 95.0 -> BOTH lineages auto-unretire for the new parent!
    assert arch.sync_external_best(95.0) is True
    assert arch.lineages["op_a"].status == "ACTIVE"
    assert arch.lineages["op_b"].status == "ACTIVE"
    chosen2, _, all_ret2 = arch.select_next_lineage(specs)
    assert chosen2 is not None and all_ret2 is False


def test_daemon_promotes_winning_proposal_and_unifies_ledger(tmp_path: Path) -> None:
    """P0-1 & P0-3 & P1-5: Winning scientist proposal gets promoted into persistent self.lineages,
    waves mirror into .autoresearch/events.jsonl, and wave numbers stay strictly monotonic across restarts."""
    (tmp_path / ".autoresearch").mkdir(parents=True)
    signals = []
    cfg = {
        "project_name": "santa-rsi",
        "direction": "min",
        "initial_best_score": 123729.0,
        "zero_gain_strike_limit": 2,
        "cooldown_waves": 2,
        "max_zero_gain_per_parent": 3,
        "signal_cooldown_seconds": 0,
        "lineages": [
            {"lineage_id": "op_no_gain", "family": "fam1", "command": _worker_cmd(123729.0)},
            {"lineage_id": "op_unverified", "family": "fam2", "command": _worker_cmd(120000.0, verified=False)},
        ],
    }
    daemon = EventDrivenRSIDaemon(tmp_path, cfg, on_scientist_signal=lambda p: (signals.append(p) or True, "ok"))

    # Enqueue a scientist proposal that strictly improves to 123726 -> promoted into live lineages!
    daemon.enqueue_proposal(
        ScientistProposal(
            proposal_id="sci-01",
            lineage_id="cp_subdag",
            family="cp_exact",
            hypothesis="CP-SAT window cuts 3 instructions",
            command=_worker_cmd(123726.0, improved=["scored_0042"]),
        )
    )
    r1 = daemon.run_one_wave()
    assert r1["kept"] is True
    assert r1["promoted_lineage"] is True
    assert r1["candidate_score"] == 123726.0
    assert r1["gain"] == 3.0
    assert daemon.archive.best_score == 123726.0
    assert signals and signals[-1]["event_type"] == "NEW_RECORD"
    assert any(sp.lineage_id == "cp_subdag" for sp in daemon.lineages)

    # Restart daemon -> promoted winner cp_subdag MUST persist & wave_num MUST stay strictly monotonic (2, 3...)
    daemon2 = EventDrivenRSIDaemon(tmp_path, cfg, on_scientist_signal=lambda p: (signals.append(p) or True, "ok"))
    assert any(sp.lineage_id == "cp_subdag" for sp in daemon2.lineages)
    r2 = daemon2.run_one_wave()
    assert r2["wave_id"].startswith("w00002-")

    # Unverified wave claiming 120000 MUST be rejected
    r3 = daemon2.run_one_wave()
    assert daemon2.archive.best_score == 123726.0

    # P0-3: .autoresearch/events.jsonl mirrored every completed wave with matching wave_id
    ev_lines = [json.loads(ln) for ln in (tmp_path / ".autoresearch/events.jsonl").read_text().splitlines() if ln.strip()]
    assert [e["exp_id"] for e in ev_lines[:2]] == [r1["wave_id"], r2["wave_id"]]


def test_p0_4_local_cv_never_declares_leading_online_lb_sota(tmp_path: Path) -> None:
    """P0-4: Local CV 0.8771 MUST NOT declare LEADING_SOTA when verified online LB is 0.778 < SOTA 0.792."""
    signals = []
    cfg = {
        "project_name": "dual-track-sota",
        "direction": "max",
        "initial_best_score": 0.770,
        "initial_online_lb": 0.778,
        "max_parallel_waves": 2,
        "signal_cooldown_seconds": 0,
        "open_source_sota": {
            "score": 0.792,
            "label": "public_sota_0.792",
            "mutation_variants": 3,
        },
        "lineages": [
            {"lineage_id": "native_high_local_cv", "family": "native", "track": "native", "command": _worker_cmd(0.8771)},
        ],
        "sota_fork_lineages": [
            {"lineage_id": "sota_S0_repro", "family": "sota_fork", "command": _worker_cmd(0.791)},
        ],
    }
    daemon = EventDrivenRSIDaemon(tmp_path, cfg, on_scientist_signal=lambda p: (signals.append(p) or True, "ok"))

    batch1 = daemon.run_parallel_batch(slots=2)
    assert len(batch1) == 2
    assert {r["track"] for r in batch1} == {"sota_fork", "native"}
    assert daemon.archive.best_score == 0.8771  # Local CV rose to 0.8771
    # Still MUST remain DUAL_TRACK_SOTA_FORK because online LB (0.778) < SOTA (0.792)!
    st_mid = daemon.archive.sota_dual_track_status()
    assert st_mid["dual_track_active"] is True
    assert st_mid["mode"] == "DUAL_TRACK_SOTA_FORK"

    # Only after verified online LB beats 0.792 does it graduate to LEADING_SOTA!
    daemon.archive.sync_online_lb(0.798)
    st_after = daemon.archive.sota_dual_track_status()
    assert st_after["dual_track_active"] is False
    assert st_after["mode"] == "LEADING_SOTA"


def test_malformed_score_and_cli_sota_override_never_clobber_daemon(tmp_path: Path, capsys) -> None:
    """P1-2 & P1-7 & P2-3: Malformed score records clean error without leaking active_wave,
    CLI set-sota uses override inbox safely, and CLI enqueue accepts --proposal-id."""
    cfg = {
        "project_name": "cli-rsi",
        "direction": "max",
        "initial_best_score": 0.494,
        "initial_online_lb": 0.4737,
        "lineages": [
            {"lineage_id": "bad_score_worker", "family": "ot", "command": _worker_cmd("NaN")},
        ],
    }
    cfg_path = tmp_path / ".rsi_daemon/config.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    daemon = EventDrivenRSIDaemon(tmp_path, cfg)
    r_bad = daemon.run_one_wave()
    assert r_bad["kept"] is False and r_bad["error"] is not None
    assert len(daemon._active_waves) == 0  # never leaked!

    # CLI set-sota writes override inbox while daemon is alive -> daemon ingests it instead of overwriting!
    assert cli_main(["rsi", "set-sota", "--root", str(tmp_path), "--score", "0.91", "--label", "new_sota"]) == 0
    _ = capsys.readouterr()
    assert cli_main([
        "rsi", "enqueue", "--root", str(tmp_path), "--proposal-id", "prop01",
        "--lineage", "s1_mut", "--track", "sota_fork", "--", *_worker_cmd(0.510),
    ]) == 0
    _ = capsys.readouterr()

    r_ok = daemon.run_one_wave()
    assert r_ok["kept"] is True and r_ok["candidate_score"] == 0.510
    assert daemon.archive.open_source_sota["score"] == 0.91  # preserved, not clobbered!


def test_p1_6_p1_7_p1_8_audit_regression_fixes(tmp_path: Path) -> None:
    """Verify fixes in evaluator.py (P1-6), diff_replay.py (P1-7), and bench.py (P1-8)."""
    # P1-6: Disjoint audit task IDs MUST block, and score regression with delta_ast=0 MUST block
    parent = models.ExperimentRecord(
        exp_id="p0", created_at_utc="2026-12-27T00:00:00+00:00", branch="b", ast_branches=10,
        splits={"audit": models.SplitResult(tier="audit", complete=True, mean_score=0.5, per_task={"t1": {"domain": "d", "score": 0.5}}).to_dict()},
    )
    cand_disjoint = models.ExperimentRecord(
        exp_id="c1", created_at_utc="2026-12-27T00:01:00+00:00", branch="b", parent_exp_id="p0", ast_branches=10,
        splits={"audit": models.SplitResult(tier="audit", complete=True, mean_score=0.6, per_task={"t2": {"domain": "d", "score": 0.6}}).to_dict()},
    )
    res_dis = evaluator.evaluate_promotion_gate(cand_disjoint, parent)
    assert res_dis["gate"] == "BLOCKED_DISJOINT_TASKS"

    cand_reg = models.ExperimentRecord(
        exp_id="c2", created_at_utc="2026-12-27T00:02:00+00:00", branch="b", parent_exp_id="p0", ast_branches=10,
        splits={"audit": models.SplitResult(tier="audit", complete=True, mean_score=0.3, per_task={"t1": {"domain": "d", "score": 0.3}}).to_dict()},
    )
    res_reg = evaluator.evaluate_promotion_gate(cand_reg, parent)
    assert res_reg["gate"] == "BLOCKED_REGRESSION"

    # P1-7: Missing required live outcome in diff_replay MUST invalidate inheritance
    ep1 = diff_replay.EpisodeReplayInput(task_id="t1", domain="d", parent_clean=True, parent_score=1.0, parent_behavior_digest="a", recorded_outputs=["x"])
    ep2 = diff_replay.EpisodeReplayInput(task_id="t2", domain="d", parent_clean=True, parent_score=1.0, parent_behavior_digest="b", recorded_outputs=["x"])
    plan = diff_replay.DomainDiffPlan(domain="d", source_changed=True, inheritable=[], diverged=["t1", "t2"], unverified=[], canary_tasks=[])
    merged = diff_replay.verify_canaries_and_merge(
        plan=plan,
        parent_episodes={"t1": ep1, "t2": ep2},
        live_outcomes={"t1": diff_replay.LiveEpisodeOutcome(task_id="t1", domain="d", score=1.0, behavior_digest="a")},
    )
    assert merged["inheritance_valid"] is False
    assert "t2" in merged["missing_tasks"]

    # P1-8: Idle project with 0 experiments / 0 compute / 0 git lines MUST score 0.0, NOT 100/100
    (tmp_path / ".autoresearch").mkdir(parents=True)
    rep = bench.run_field_benchmark(tmp_path, window_hours=12.0)
    assert rep["score"] == 0.0
    assert any(t["trap"] == "TRAP_D_IDLE_NO_ACTIVITY" for t in rep["traps_triggered"])
