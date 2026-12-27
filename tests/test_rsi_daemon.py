"""Unit & regression tests for EventDrivenRSIDaemon, EvolutionaryArchive, and v0.6.0/v0.7.0 audit fixes."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

from autoresearch_core import bench, diff_replay, evaluator, job_runner, ledger, models
from autoresearch_core.cli import main as cli_main
from autoresearch_core.rsi_daemon import (
    EventDrivenRSIDaemon,
    EvolutionaryArchive,
    LineageSpec,
    ScientistProposal,
    compute_rsi_velocity,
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


def test_p1_3_s0_dependency_gate_blocks_mutations_until_repro_passes(tmp_path: Path) -> None:
    """P1-3: S1..S3 mutation lineages and dependent Scientist proposals MUST wait for verified S0 reproduction."""
    cfg = {
        "project_name": "sota-deps",
        "direction": "max",
        "initial_best_score": 0.75,
        "initial_online_lb": 0.76,
        "max_parallel_waves": 2,
        "open_source_sota": {"score": 0.80, "label": "pub_sota", "mutation_variants": 2},
        "lineages": [
            {"lineage_id": "native_1", "family": "native", "track": "native", "command": _worker_cmd(0.755)},
        ],
        "sota_fork_lineages": [
            {"lineage_id": "sota_S0_repro", "family": "sota_fork", "command": _worker_cmd(0.795)},
            {
                "lineage_id": "sota_S1_mut",
                "family": "sota_fork",
                "depends_on": ["sota_S0_repro"],
                "command": _worker_cmd(0.810),
            },
        ],
    }
    daemon = EventDrivenRSIDaemon(tmp_path, cfg)

    # Enqueue a Scientist proposal gated on S0 -> must NOT be claimed before S0 completes!
    daemon.enqueue_proposal(
        ScientistProposal(
            proposal_id="sci-s2",
            lineage_id="sota_S2_hybrid",
            family="sota_fork",
            hypothesis="SOTA + native hybrid",
            command=_worker_cmd(0.820),
            track="sota_fork",
            depends_on=["sota_S0_repro"],
        )
    )
    st_before = daemon.archive.sota_dual_track_status()
    assert "sota_S1_mut" in st_before["blocked_sota_lineages"]
    assert daemon._claim_proposal() is None  # Still waiting on S0!

    # If slot 0 is running S0, slot 1 asking for sota_fork MUST fall back to native_1 (NOT launch S1!)
    picked_slot1, _, _ = daemon.archive.select_next_lineage(
        daemon.lineages, exclude_ids={"sota_S0_repro"}, prefer_track="sota_fork"
    )
    assert picked_slot1 is not None and picked_slot1.lineage_id == "native_1"

    # Wave 1 runs S0 repro (since S1 & sci-s2 are blocked on S0)
    r1 = daemon.run_one_wave(prefer_track="sota_fork")
    assert r1["lineage_id"] == "sota_S0_repro"
    assert r1["kept"] is True

    # S0 passed verified Full-CV -> S1 and sci-s2 immediately unlock!
    st_after = daemon.archive.sota_dual_track_status()
    assert st_after["blocked_sota_lineages"] == {}
    r2 = daemon.run_one_wave()
    assert r2["lineage_id"] == "sota_S2_hybrid"  # Claimed queued proposal now that S0 succeeded!
    assert r2["candidate_score"] == 0.820


def test_compute_rsi_velocity_metrics_and_winner_inheritance_lag(tmp_path: Path) -> None:
    """RSI Velocity must distinguish 1 repeated hypothesis from distinct hypotheses and measure winner inheritance lag."""
    t0 = datetime(2026, 12, 27, 10, 0, 0, tzinfo=timezone.utc)
    cv_path = tmp_path / "cv_ledger.jsonl"
    rows = []
    # 5 waves of same operator with varying runtime telemetry -> still counts as 1 distinct hypothesis, NOT 5!
    for i in range(5):
        rows.append({
            "wave_id": f"w{i+1}", "lineage_id": "op_a", "source": "ucb_lineage",
            "notes": f"op=op_a probed=48 errors=0 saved=0 forge_s={100 + i}.5 wall_s={101 + i}.2",
            "at_utc": (t0 + timedelta(minutes=i)).isoformat(), "elapsed_s": 10.0,
            "parent_score": 123672.0, "candidate_score": 123672.0, "gain": 0.0,
            "is_full_cv": True, "verified": True, "kept": False, "error": None,
        })
    # 1 winning wave at t0 + 10m improving 123672 -> 123670 (gain=2.0)
    rows.append({
        "wave_id": "w6", "lineage_id": "op_b", "source": "scientist:prop-1", "notes": "subdag_exact_k12",
        "at_utc": (t0 + timedelta(minutes=10)).isoformat(), "elapsed_s": 30.0,
        "parent_score": 123672.0, "candidate_score": 123670.0, "gain": 2.0,
        "is_full_cv": True, "verified": True, "kept": True, "error": None,
    })
    # Next wave finishes 35s after w6 with elapsed_s=20s -> launched 15s after w6 on parent_score=123670!
    rows.append({
        "wave_id": "w7", "lineage_id": "op_a", "source": "ucb_lineage",
        "notes": "op=op_a probed=48 errors=0 saved=0 forge_s=18.9 wall_s=20.0",
        "at_utc": (t0 + timedelta(minutes=10, seconds=35)).isoformat(), "elapsed_s": 20.0,
        "parent_score": 123670.0, "candidate_score": 123670.0, "gain": 0.0,
        "is_full_cv": True, "verified": True, "kept": False, "error": None,
    })
    cv_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    vel = compute_rsi_velocity(cv_path, window_hours=12.0, now_utc=t0 + timedelta(hours=1))
    assert vel["verified_waves"] == 7
    assert vel["distinct_hypotheses"] == 2
    assert vel["kept_wins"] == 1
    assert vel["avg_gain_per_win"] == 2.0
    assert vel["winner_inheritance_lag_s"] == 15.0
    assert vel["uninherited_winners"] == 0
    assert vel["rsi_velocity_index"] > 0


def test_p1_6_direction_min_and_missing_parent_gate() -> None:
    """P1-6: evaluator supports direction='min' and blocks dangling parent_exp_id."""
    parent = models.ExperimentRecord(
        exp_id="p_min", created_at_utc="2026-12-27T00:00:00+00:00", branch="b", ast_branches=20,
        splits={"audit": models.SplitResult(
            tier="audit", complete=True, mean_score=123687.0,
            per_task={"t1": {"domain": "d", "score": 123687.0}, "t2": {"domain": "d", "score": 123687.0}},
        ).to_dict()},
    )
    cand_better = models.ExperimentRecord(
        exp_id="c_better", created_at_utc="2026-12-27T00:01:00+00:00", branch="b", parent_exp_id="p_min", ast_branches=20,
        splits={"audit": models.SplitResult(
            tier="audit", complete=True, mean_score=123670.0,
            per_task={"t1": {"domain": "d", "score": 123670.0}, "t2": {"domain": "d", "score": 123670.0}},
        ).to_dict()},
    )
    cand_worse = models.ExperimentRecord(
        exp_id="c_worse", created_at_utc="2026-12-27T00:02:00+00:00", branch="b", parent_exp_id="p_min", ast_branches=20,
        splits={"audit": models.SplitResult(
            tier="audit", complete=True, mean_score=123700.0,
            per_task={"t1": {"domain": "d", "score": 123700.0}, "t2": {"domain": "d", "score": 123700.0}},
        ).to_dict()},
    )
    cand_orphan = models.ExperimentRecord(
        exp_id="c_orphan", created_at_utc="2026-12-27T00:03:00+00:00", branch="b", parent_exp_id="does_not_exist",
        splits={"audit": models.SplitResult(tier="audit", complete=True, mean_score=100.0).to_dict()},
    )

    g_parent = evaluator.evaluate_promotion_gate(parent, None, direction="min")
    g_better = evaluator.evaluate_promotion_gate(cand_better, parent, direction="min")
    g_worse = evaluator.evaluate_promotion_gate(cand_worse, parent, direction="min")
    g_orphan = evaluator.evaluate_promotion_gate(cand_orphan, None, direction="min")

    assert g_better["gate"] == "ELIGIBLE_AUDIT"
    assert g_better["paired"]["weighted_delta"] == 17.0
    assert g_worse["gate"] == "BLOCKED_REGRESSION"
    assert g_orphan["gate"] == "BLOCKED_MISSING_PARENT"

    champ = evaluator.select_audit_champion(
        [parent, cand_better, cand_worse, cand_orphan],
        {"p_min": g_parent, "c_better": g_better, "c_worse": g_worse, "c_orphan": g_orphan},
        direction="min",
    )
    assert champ is not None and champ.exp_id == "c_better"


def test_p1_9_p1_10_p2_2_job_supervisor_verify_submit_and_gate_cache(tmp_path: Path, monkeypatch, capsys) -> None:
    """P1-9 (spawn error, atomic run_registered, CLI exit codes), P1-10 (verify-submit exp/artifact), P2-2 (gate cache)."""
    # --- P1-9: JobSupervisor handles missing binary cleanly & guards double execution ---
    sup = job_runner.JobSupervisor(tmp_path)
    res_bad = sup.start(
        job_id="job-missing-bin",
        resource="cpu-1",
        command=["__nonexistent_binary_for_test_xyz__"],
        detached=False,
    )
    assert res_bad["job"]["status"] == "failed"
    assert res_bad["job"]["exit_code"] == 127
    assert res_bad["job"]["failure_class"] == models.FailureClass.CODE_OR_CONTRACT.value

    # Re-running already-finished job MUST be a no-op (atomic starting->running guard)
    res_again = sup.run_registered("job-missing-bin")
    assert res_again["status"] == "failed"

    # CLI exit codes: failing sync job -> 1, resource busy -> 3
    rc_fail = cli_main([
        "job", "start", "--root", str(tmp_path), "--id", "cli-fail-1", "--resource", "cpu-cli",
        "--sync", "--", sys.executable, "-c", "import sys; sys.exit(2)",
    ])
    _ = capsys.readouterr()
    assert rc_fail == 1

    rc_bg = cli_main([
        "job", "start", "--root", str(tmp_path), "--id", "cli-bg-1", "--resource", "gpu-mutex",
        "--", sys.executable, "-c", "import time; time.sleep(2)",
    ])
    _ = capsys.readouterr()
    assert rc_bg == 0
    rc_busy = cli_main([
        "job", "start", "--root", str(tmp_path), "--id", "cli-bg-2", "--resource", "gpu-mutex",
        "--", sys.executable, "-c", "print('dup')",
    ])
    _ = capsys.readouterr()
    assert rc_busy == 3

    # --- P1-10 & P2-2: verify-submit (--exp-id, --artifact) & ledger gate_cache.json ---
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / ".gitignore").write_text(".autoresearch/\nsub.csv\n", encoding="utf-8")
    (repo / "model.py").write_text("X = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, stdout=subprocess.DEVNULL)
    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    led = ledger.ExperimentLedger(repo)
    led.ensure_initialized(spec={"project_name": "cache-test", "branches": {"b1": {"description": "b1"}}})
    led.append_record(models.ExperimentRecord(
        exp_id="e1", created_at_utc="2026-12-27T00:00:00+00:00", branch="b1", git_commit=head_sha,
        splits={"audit": models.SplitResult(tier="audit", complete=True, mean_score=0.70, per_task={"t1": {"domain": "d", "score": 0.70}}).to_dict()},
    ))
    led.append_record(models.ExperimentRecord(
        exp_id="e2", created_at_utc="2026-12-27T00:01:00+00:00", branch="b1", parent_exp_id="e1", git_commit=head_sha,
        splits={"audit": models.SplitResult(tier="audit", complete=True, mean_score=0.75, per_task={"t1": {"domain": "d", "score": 0.75}}).to_dict()},
    ))

    # First snapshot populates gate_cache.json; second snapshot MUST hit cache (0 evaluate_promotion_gate calls!)
    _ = led.build_snapshot()
    assert led.gate_cache_path.is_file()
    calls = {"n": 0}
    orig_eval = ledger.evaluate_promotion_gate

    def _counted_eval(*a, **kw):
        calls["n"] += 1
        return orig_eval(*a, **kw)

    monkeypatch.setattr(ledger, "evaluate_promotion_gate", _counted_eval)
    _ = led.build_snapshot()
    assert calls["n"] == 0

    # verify-submit checks --exp-id and --artifact
    sub_csv = repo / "sub.csv"
    sub_csv.write_text("id,pred\n1,0.5\n", encoding="utf-8")
    assert cli_main(["verify-submit", "--root", str(repo), "--exp-id", "missing_exp"]) == 7
    _ = capsys.readouterr()
    assert cli_main(["verify-submit", "--root", str(repo), "--exp-id", "e2", "--artifact", "no_such.csv"]) == 8
    _ = capsys.readouterr()
    rc_ok = cli_main(["verify-submit", "--root", str(repo), "--exp-id", "e2", "--artifact", str(sub_csv)])
    out_ok = json.loads(capsys.readouterr().out)
    assert rc_ok == 0
    assert out_ok["artifact_check"]["sha256"]
    assert "daily_used_not_supplied_defaulted_to_0" in out_ok["warnings"]
