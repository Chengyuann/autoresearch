"""End-to-end integration tests for AutoResearch v0.8.0 Discovery-First RSI wiring.

Verifies:
1. All 5 new CLI subcommands (`tree`, `ablate`, `guard`, `kb`, `handoff`) end-to-end.
2. `ExperimentLedger.admit_proposal` integration with CV-LB divergence, unscored code churn,
   and `KnowledgeBase` refuted-proposal warnings.
3. `EventDrivenRSIDaemon` incubation protection for `novel_paradigm` lineages and automatic
   `KnowledgeBase` recording of proven wins and refuted scientist proposals.
4. Package root exports & `__version__ == "0.8.0"`.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import autoresearch_core
from autoresearch_core.cli import main as cli_main
from autoresearch_core.knowledge import KnowledgeBase, KnowledgeEntry
from autoresearch_core.ledger import ExperimentLedger
from autoresearch_core.models import ExperimentRecord, Proposal, SplitResult, SplitTier
from autoresearch_core.rsi_daemon import EventDrivenRSIDaemon, ScientistProposal


def _worker_cmd(score: float, *, verified: bool = True, is_full_cv: bool = True):
    code = (
        "import json, os, pathlib; "
        f"payload = {{'candidate_score': {score!r}, 'verified': {verified!r}, "
        f"'is_full_cv': {is_full_cv!r}, 'worker_host': 'test-node', 'notes': 'v080 wave'}}; "
        "pathlib.Path(os.environ['RSI_RESULT_JSON']).write_text(json.dumps(payload), encoding='utf-8')"
    )
    return [sys.executable, "-c", code]


def test_v080_exports_and_cli_subcommands_end_to_end(tmp_path: Path, capsys) -> None:
    assert autoresearch_core.__version__ == "0.8.0"
    for sym in (
        "EvolutionaryTreeArchive",
        "GapAblationPlanner",
        "HypothesisTournament",
        "double_checked_acceptance",
        "check_cv_lb_divergence",
        "check_code_without_cv_guard",
        "check_time_to_first_score",
        "run_all_discovery_guardrails",
        "KnowledgeBase",
        "SessionHygieneManager",
        "compile_clean_session_handoff",
    ):
        assert hasattr(autoresearch_core, sym)

    # 1. Tree CLI: add incumbent + incubating novel_paradigm + recommend slots
    assert cli_main([
        "tree", "add", "--root", str(tmp_path), "--direction", "max",
        "--node-id", "inc-1", "--branch-id", "inc", "--branch-kind", "incumbent_refine",
        "--hypothesis", "incumbent baseline", "--cv-score", "0.78", "--verified",
    ]) == 0
    _ = capsys.readouterr()

    assert cli_main([
        "tree", "add", "--root", str(tmp_path), "--direction", "max",
        "--node-id", "nov-1", "--branch-id", "nov", "--branch-kind", "novel_paradigm",
        "--hypothesis", "cross-attention backbone", "--cv-score", "0.74", "--verified",
    ]) == 0
    out_nov = json.loads(capsys.readouterr().out)
    assert out_nov["status"] == "INCUBATING"

    assert cli_main([
        "tree", "recommend", "--root", str(tmp_path),
        "--our-lb", "0.778", "--sota-score", "0.814", "--slots", "3",
    ]) == 0
    recs = json.loads(capsys.readouterr().out)
    assert len(recs) == 3
    assert {r["branch_kind"] for r in recs} == {"sota_fork", "novel_paradigm", "incumbent_refine"}

    # 2. Ablate CLI: trailing SOTA > 3% triggers exit 4 until component ablation is logged
    rc_abl_req = cli_main([
        "ablate", "check", "--root", str(tmp_path), "--direction", "max",
        "--our-lb", "0.778", "--sota-score", "0.814",
    ])
    out_abl = json.loads(capsys.readouterr().out)
    assert rc_abl_req == 4
    assert out_abl["ablation_required"] is True

    assert cli_main([
        "ablate", "record", "--root", str(tmp_path), "--direction", "max",
        "--component", "features_and_representation", "--baseline", "0.778", "--variant", "0.805",
        "--evidence", "added group statistics",
    ]) == 0
    out_rec = json.loads(capsys.readouterr().out)
    assert out_rec["locked_bottleneck"] == "features_and_representation"

    assert cli_main([
        "ablate", "check", "--root", str(tmp_path), "--direction", "max",
        "--our-lb", "0.778", "--sota-score", "0.814",
    ]) == 0
    _ = capsys.readouterr()

    # 3. KnowledgeBase CLI: record REFUTED + check proposal conflict + show
    assert cli_main([
        "kb", "record", "--root", str(tmp_path),
        "--entry-id", "kb-ref-1", "--exp-id", "e1", "--outcome", "REFUTED",
        "--component", "loss_and_training", "--what-changed", "Focal Loss gamma=2",
        "--evidence", "CV -0.011", "--falsified", "Focal loss helps tail recall",
        "--tags", "focal_loss,gamma2",
    ]) == 0
    _ = capsys.readouterr()

    rc_conf = cli_main([
        "kb", "check", "--root", str(tmp_path),
        "--component", "loss_and_training",
        "--proposal", "Try focal_loss with gamma2", "--strict",
    ])
    out_conf = json.loads(capsys.readouterr().out)
    assert rc_conf == 4
    assert out_conf["has_conflict"] is True

    assert cli_main(["kb", "show", "--root", str(tmp_path)]) == 0
    kb_md = capsys.readouterr().out
    assert "REFUTED" in kb_md

    # 4. Guard CLI (clean non-git dir with no divergence -> exit 0)
    assert cli_main(["guard", "check", "--root", str(tmp_path)]) == 0
    out_g = json.loads(capsys.readouterr().out)
    assert out_g["ok"] is True

    # 5. Handoff CLI: compile <120-line brief + check/rotate session
    assert cli_main(["handoff", "compile", "--root", str(tmp_path)]) == 0
    out_h = json.loads(capsys.readouterr().out)
    assert out_h["ok"] is True
    assert out_h["lines"] < 120

    assert cli_main(["handoff", "check", "--root", str(tmp_path), "--bot-id", "bot-a"]) == 0
    _ = capsys.readouterr()
    assert cli_main(["handoff", "rotate", "--root", str(tmp_path), "--bot-id", "bot-a", "--session-id", "s2"]) == 0
    _ = capsys.readouterr()


def test_ledger_admit_blocks_cv_lb_divergence_and_code_churn_and_warns_kb(tmp_path: Path) -> None:
    # Setup git repo with 6 commits and 0 CV -> blocks routine edit, allows baseline_score_run
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text(".autoresearch/\n", encoding="utf-8")
    for i in range(6):
        (tmp_path / f"f{i}.py").write_text(f"x = {i}\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
        subprocess.run(["git", "commit", "-m", f"c{i}"], cwd=tmp_path, check=True, stdout=subprocess.DEVNULL)

    ledger = ExperimentLedger(tmp_path)
    ledger.ensure_initialized(spec={"project_name": "guard-test", "branches": {"b1": {"description": "main"}}})

    rej_churn = ledger.admit_proposal(
        Proposal(proposal_id="p1", title="More refactoring", branch="b1", parent_exp_id=None, change_class="param_tune")
    )
    assert rej_churn["admitted"] is False
    assert rej_churn["admission_status"] == "BLOCKED_UNSCORED_CODE_CHURN"

    ok_base = ledger.admit_proposal(
        Proposal(proposal_id="p2", title="Run baseline CV", branch="b1", parent_exp_id=None, change_class="baseline_score_run")
    )
    assert ok_base["admitted"] is True

    # Log diverged CV vs LB (NTL jiajia failure mode: 0.8771 CV vs 0.778 LB) -> clears churn, trips CV-LB breaker!
    ledger.append_record(
        ExperimentRecord(
            exp_id="e_div",
            created_at_utc="2099-01-01T00:00:00+00:00",
            branch="b1",
            formal_public_score=0.778,
            splits={SplitTier.AUDIT.value: SplitResult(tier="audit", complete=True, mean_score=0.8771).to_dict()},
        )
    )
    rej_div = ledger.admit_proposal(
        Proposal(proposal_id="p3", title="Tune lr again", branch="b1", parent_exp_id="e_div", change_class="param_tune")
    )
    assert rej_div["admitted"] is False
    assert rej_div["admission_status"] == "BLOCKED_CV_LB_DIVERGENCE"

    # validation_recalibration is admitted and still checks negative knowledge conflicts
    KnowledgeBase(tmp_path).record(
        KnowledgeEntry(
            entry_id="kb-1",
            exp_id="e_old",
            outcome="REFUTED",
            component="validation",
            what_changed="random kfold split",
            evidence="leaks author style",
            falsified_hypothesis="random kfold approximates test distribution",
            tags=["random_kfold"],
        )
    )
    ok_recal = ledger.admit_proposal(
        Proposal(
            proposal_id="p4",
            title="Switch to random_kfold validation",
            branch="b1",
            parent_exp_id="e_div",
            change_class="validation_recalibration",
        )
    )
    assert ok_recal["admitted"] is True
    assert ok_recal["kb_conflict_warning"] != ""


def test_rsi_daemon_incubation_protection_and_auto_knowledge_base(tmp_path: Path) -> None:
    (tmp_path / ".autoresearch").mkdir(parents=True)
    cfg = {
        "project_name": "inc-rsi",
        "direction": "max",
        "initial_best_score": 0.80,
        "zero_gain_strike_limit": 1,
        "cooldown_waves": 5,
        "max_zero_gain_per_parent": 1,
        "lineages": [
            {
                "lineage_id": "incumbent_tune",
                "family": "inc",
                "branch_kind": "incumbent_refine",
                "command": _worker_cmd(0.79),
            },
        ],
    }
    daemon = EventDrivenRSIDaemon(tmp_path, cfg)

    # Enqueue a novel_paradigm proposal starting at 0.72 (below global 0.80): MUST incubate, NOT retire or record REFUTED!
    daemon.enqueue_proposal(
        ScientistProposal(
            proposal_id="sci-nov-1",
            lineage_id="paradigm_x",
            family="paradigm_x",
            hypothesis="Brand-new structural paradigm round 1",
            command=_worker_cmd(0.72),
            branch_kind="novel_paradigm",
            incubation_budget=4,
        )
    )
    r1 = daemon.run_one_wave()
    assert r1["kept"] is False
    assert r1["incubating"] is True
    assert daemon.archive.lineages["paradigm_x"].status == "INCUBATING"
    assert daemon.archive.lineages["paradigm_x"].cooldown_until_wave == 0

    # Round 2 of paradigm_x improves its OWN branch best (0.72 -> 0.77, still < 0.80): remains INCUBATING!
    daemon.enqueue_proposal(
        ScientistProposal(
            proposal_id="sci-nov-2",
            lineage_id="paradigm_x",
            family="paradigm_x",
            hypothesis="Brand-new structural paradigm round 2",
            command=_worker_cmd(0.77),
            branch_kind="novel_paradigm",
            incubation_budget=4,
        )
    )
    r2 = daemon.run_one_wave()
    assert r2["incubating"] is True
    assert daemon.archive.lineages["paradigm_x"].status == "INCUBATING"

    # Round 3 beats global 0.80 -> promoted & recorded as PROVEN_GAIN in KnowledgeBase!
    daemon.enqueue_proposal(
        ScientistProposal(
            proposal_id="sci-nov-3",
            lineage_id="paradigm_x",
            family="paradigm_x",
            hypothesis="Brand-new structural paradigm beats global",
            command=_worker_cmd(0.84),
            branch_kind="novel_paradigm",
            incubation_budget=4,
        )
    )
    r3 = daemon.run_one_wave()
    assert r3["kept"] is True
    assert daemon.archive.best_score == 0.84

    # An incumbent_refine scientist proposal that fails to beat 0.84 IS recorded as REFUTED in KnowledgeBase!
    daemon.enqueue_proposal(
        ScientistProposal(
            proposal_id="sci-fail-1",
            lineage_id="bad_tweak",
            family="tweak",
            hypothesis="Tiny lr decay tweak",
            command=_worker_cmd(0.81),
            branch_kind="incumbent_refine",
        )
    )
    r4 = daemon.run_one_wave()
    assert r4["kept"] is False and r4["incubating"] is False

    kb_entries = KnowledgeBase(tmp_path).load_entries()
    outcomes = {e.outcome for e in kb_entries}
    assert "PROVEN_GAIN" in outcomes
    assert "REFUTED" in outcomes
