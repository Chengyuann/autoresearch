"""Unit & end-to-end tests for EventDrivenRSIDaemon and EvolutionaryArchive."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from autoresearch_core.cli import main as cli_main
from autoresearch_core.rsi_daemon import (
    EventDrivenRSIDaemon,
    EvolutionaryArchive,
    LineageSpec,
    ScientistProposal,
)


def _worker_cmd(score: float, *, verified: bool = True, is_full_cv: bool = True, improved=None):
    code = (
        "import json, os, pathlib; "
        f"payload = {{'candidate_score': {score!r}, 'verified': {verified!r}, "
        f"'is_full_cv': {is_full_cv!r}, 'improved_items': {list(improved or [])!r}, "
        "'worker_host': 'test-node', 'notes': 'synthetic wave'}; "
        "pathlib.Path(os.environ['RSI_RESULT_JSON']).write_text(json.dumps(payload), encoding='utf-8')"
    )
    return [sys.executable, "-c", code]


def test_archive_ucb_cooldown_and_anti_self_lock(tmp_path: Path) -> None:
    arch = EvolutionaryArchive(
        tmp_path,
        project_name="santa-test",
        direction="min",
        zero_gain_strike_limit=2,
        cooldown_waves=3,
        initial_best_score=100.0,
    )
    specs = [
        LineageSpec(lineage_id="op_a", family="fam_a", command=["true"]),
        LineageSpec(lineage_id="op_b", family="fam_b", command=["true"]),
    ]

    # First two pulls explore both lineages
    chosen1, all_cd1 = arch.select_next_lineage(specs)
    assert not all_cd1 and chosen1.lineage_id == "op_a"
    arch.record_outcome(wave_id="w1", lineage_id="op_a", family="fam_a", candidate_score=100.0, is_full_cv=True, verified=True, elapsed_s=1.0, seed=1)

    chosen2, all_cd2 = arch.select_next_lineage(specs)
    assert not all_cd2 and chosen2.lineage_id == "op_b"
    arch.record_outcome(wave_id="w2", lineage_id="op_b", family="fam_b", candidate_score=100.0, is_full_cv=True, verified=True, elapsed_s=1.0, seed=2)

    # Second zero-gain strike puts op_a into COOLDOWN, forcing op_b next
    arch.record_outcome(wave_id="w3", lineage_id="op_a", family="fam_a", candidate_score=100.0, is_full_cv=True, verified=True, elapsed_s=1.0, seed=3)
    assert arch.lineages["op_a"].status == "COOLDOWN"
    chosen3, all_cd3 = arch.select_next_lineage(specs)
    assert not all_cd3 and chosen3.lineage_id == "op_b"

    # Put op_b into COOLDOWN too -> MUST NOT self-lock! Returns all_were_in_cooldown=True & re-opens a lineage
    arch.record_outcome(wave_id="w4", lineage_id="op_b", family="fam_b", candidate_score=100.0, is_full_cv=True, verified=True, elapsed_s=1.0, seed=4)
    assert arch.lineages["op_b"].status == "COOLDOWN"
    chosen4, all_cd4 = arch.select_next_lineage(specs)
    assert all_cd4 is True
    assert chosen4.lineage_id in ("op_a", "op_b")
    assert arch.lineages[chosen4.lineage_id].status == "ACTIVE"


def test_daemon_strict_full_cv_new_record_and_scientist_priority(tmp_path: Path) -> None:
    signals = []
    cfg = {
        "project_name": "santa-rsi",
        "direction": "min",
        "initial_best_score": 123729.0,
        "zero_gain_strike_limit": 2,
        "cooldown_waves": 2,
        "signal_cooldown_seconds": 0,
        "lineages": [
            {"lineage_id": "op_no_gain", "family": "fam1", "command": _worker_cmd(123729.0)},
            {"lineage_id": "op_unverified", "family": "fam2", "command": _worker_cmd(120000.0, verified=False)},
        ],
    }
    daemon = EventDrivenRSIDaemon(tmp_path, cfg, on_scientist_signal=lambda p: (signals.append(p) or True, "ok"))

    # Enqueue a scientist proposal that strictly improves to 123726 -> MUST run BEFORE UCB lineages & fire NEW_RECORD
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
    assert r1["candidate_score"] == 123726.0
    assert r1["gain"] == 3.0
    assert daemon.archive.best_score == 123726.0
    assert signals and signals[-1]["event_type"] == "NEW_RECORD"

    # Unverified wave claiming 120000 MUST be rejected and NOT update best_score
    daemon.run_one_wave()  # op_no_gain
    r3 = daemon.run_one_wave()  # op_unverified
    assert r3["kept"] is False
    assert daemon.archive.best_score == 123726.0
    assert daemon.archive.total_full_cv == 2  # only verified full-CV waves count!


def test_daemon_yield_and_cli_step_status(tmp_path: Path, capsys) -> None:
    cfg = {
        "project_name": "cli-rsi",
        "direction": "max",
        "initial_best_score": 0.494,
        "lineages": [
            {"lineage_id": "postgw_t3", "family": "ot", "command": _worker_cmd(0.502)},
        ],
    }
    cfg_path = tmp_path / ".rsi_daemon/config.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    rc = cli_main(["rsi", "step", "--root", str(tmp_path)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["kept"] is True and out["candidate_score"] == 0.502

    rc_st = cli_main(["rsi", "status", "--root", str(tmp_path)])
    assert rc_st == 0
    st = json.loads(capsys.readouterr().out)
    assert st["best_score"] == 0.502 and st["total_kept"] == 1

    # Yield check returning non-zero skips launching wave cleanly
    cfg["yield_check_command"] = [sys.executable, "-c", "import sys; sys.exit(1)"]
    d_yield = EventDrivenRSIDaemon(tmp_path, cfg)
    res_y = d_yield.run_one_wave()
    assert res_y["action"] == "yielded"


def test_dual_track_sota_fork_and_parallel_saturation(tmp_path: Path) -> None:
    signals = []
    cfg = {
        "project_name": "dual-track-sota",
        "direction": "max",
        "initial_best_score": 0.770,
        "max_parallel_waves": 2,
        "signal_cooldown_seconds": 0,
        "open_source_sota": {
            "score": 0.792,
            "label": "public_sota_0.792",
            "mutation_variants": 3,
        },
        "lineages": [
            {"lineage_id": "native_v26", "family": "native_backbone", "track": "native", "command": _worker_cmd(0.775)},
            {"lineage_id": "native_oof", "family": "native_blend", "track": "native", "command": _worker_cmd(0.778)},
        ],
        "sota_fork_lineages": [
            {"lineage_id": "sota_S0_repro", "family": "sota_fork", "command": _worker_cmd(0.791)},
            {"lineage_id": "sota_S1_mutate", "family": "sota_fork", "command": _worker_cmd(0.798)},
        ],
    }
    daemon = EventDrivenRSIDaemon(tmp_path, cfg, on_scientist_signal=lambda p: (signals.append(p) or True, "ok"))

    # Before waves: dual-track SOTA fork MUST be active because 0.792 > 0.770
    st0 = daemon.archive.sota_dual_track_status()
    assert st0["dual_track_active"] is True
    assert st0["mode"] == "DUAL_TRACK_SOTA_FORK"
    assert abs(st0["gap"] - 0.022) < 1e-6

    # Parallel batch of 2 MUST run Track S and Track N simultaneously (never pausing Track N!)
    batch1 = daemon.run_parallel_batch(slots=2)
    assert len(batch1) == 2
    tracks_run = {r["track"] for r in batch1}
    assert tracks_run == {"sota_fork", "native"}
    assert any(s["event_type"] == "SOTA_FORK_REQUIRED" for s in signals)

    # Next parallel batch runs sota_S1_mutate (0.798) -> beats SOTA 0.792 & graduates to LEADING_SOTA!
    batch2 = daemon.run_parallel_batch(slots=2)
    assert len(batch2) == 2
    assert daemon.archive.best_score == 0.798
    st_after = daemon.archive.sota_dual_track_status()
    assert st_after["dual_track_active"] is False
    assert st_after["mode"] == "LEADING_SOTA"
    assert daemon.archive.track_stats["sota_fork"]["waves"] >= 2
    assert daemon.archive.track_stats["native"]["waves"] >= 2

