"""Unit and integration tests for AutoResearch v0.8.0 Negative-Knowledge Base & Session Hygiene."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from autoresearch_core.knowledge import (
    KnowledgeBase,
    KnowledgeEntry,
    SessionHygieneManager,
    compile_clean_session_handoff,
)
from autoresearch_core.tree_search import (
    EvolutionaryTreeArchive,
    GapAblationPlanner,
    HypothesisCandidate,
    HypothesisTournament,
    TreeNode,
)


def test_knowledge_entry_validation() -> None:
    with pytest.raises(ValueError):
        KnowledgeEntry(
            entry_id="",
            exp_id="exp-1",
            outcome="REFUTED",
            component="loss",
            what_changed="x",
            evidence="y",
        )
    with pytest.raises(ValueError):
        KnowledgeEntry(
            entry_id="k1",
            exp_id="exp-1",
            outcome="INVALID_OUTCOME",
            component="loss",
            what_changed="x",
            evidence="y",
        )

    entry = KnowledgeEntry(
        entry_id="k-norm",
        exp_id="exp-2",
        outcome="proven_gain",
        component="features",
        what_changed="Added lag features",
        evidence="+0.014 CV",
        tags=["lag_features", "Lag_Features", "  ", "ts"],
    )
    assert entry.outcome == "PROVEN_GAIN"
    assert entry.tags == ["lag_features", "ts"]
    assert KnowledgeEntry.from_dict(entry.to_dict()).entry_id == "k-norm"


def test_knowledge_base_deduplication_and_persistence(tmp_path: Path) -> None:
    kb = KnowledgeBase(tmp_path)
    e1 = KnowledgeEntry(
        entry_id="kb-001",
        exp_id="exp-01",
        outcome="PROVEN_GAIN",
        component="features_and_representation",
        what_changed="Added entity frequency + target-free rolling stats",
        evidence="5-fold CV +0.0182 (0.741 -> 0.759)",
        behavioral_rubric="Always compute rolling stats strictly inside each CV fold.",
        tags=["rolling_stats", "leak_free"],
    )
    md_path_1 = kb.record(e1)
    assert md_path_1 == tmp_path / ".autoresearch" / "KNOWLEDGE_BASE.md"
    assert md_path_1.is_file()
    assert kb.jsonl_path.is_file()

    # Duplicate entry_id must NOT append a second JSONL line.
    e1_dup = KnowledgeEntry(
        entry_id="kb-001",
        exp_id="exp-01-dup",
        outcome="REFUTED",
        component="features_and_representation",
        what_changed="Duplicate should be ignored",
        evidence="N/A",
    )
    kb.record(e1_dup)

    raw_lines = [ln for ln in kb.jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(raw_lines) == 1

    loaded = kb.load_entries()
    assert len(loaded) == 1
    assert loaded[0].entry_id == "kb-001"
    assert loaded[0].outcome == "PROVEN_GAIN"
    assert loaded[0].exp_id == "exp-01"


def test_knowledge_base_strict_line_bound_after_50_entries(tmp_path: Path) -> None:
    kb = KnowledgeBase(tmp_path)
    outcomes = ["PROVEN_GAIN", "REFUTED", "INCONCLUSIVE", "INFRA_LESSON"]
    for idx in range(55):
        outcome = outcomes[idx % len(outcomes)]
        kb.record(
            KnowledgeEntry(
                entry_id=f"kb-{idx:03d}",
                exp_id=f"exp-{idx:03d}",
                outcome=outcome,
                component=f"comp_{idx % 5}",
                what_changed=f"Structural experiment variant #{idx} with detailed description text",
                evidence=f"CV delta={(-0.01 if outcome == 'REFUTED' else 0.008):+.4f} across 5 folds",
                falsified_hypothesis=(
                    f"Hypothesis #{idx} assumed synthetic oversampling boosts tail recall"
                    if outcome == "REFUTED"
                    else ""
                ),
                behavioral_rubric=(
                    f"Rubric #{idx}: verify split alignment before enabling transform #{idx}."
                    if idx % 2 == 0
                    else ""
                ),
                tags=[f"tag_{idx}", f"method_{idx % 7}"],
            )
        )

    assert len(kb.load_entries()) == 55

    # On-disk auto-compiled KNOWLEDGE_BASE.md must stay strictly <80 lines.
    disk_md = kb.markdown_path.read_text(encoding="utf-8")
    disk_lines = disk_md.splitlines()
    assert len(disk_lines) < 80
    assert "## Proven Gains" in disk_md
    assert "## Refuted Hypotheses (DO NOT RETRY)" in disk_md
    assert "## Reusable Behavioral Rubrics" in disk_md

    # Explicit compile_markdown limits must be strictly honored.
    md_80 = kb.compile_markdown(max_lines=80)
    assert len(md_80.splitlines()) < 80
    assert len(md_80.splitlines()) <= 80

    md_30 = kb.compile_markdown(max_lines=30)
    assert len(md_30.splitlines()) <= 30

    md_10 = kb.compile_markdown(max_lines=10)
    assert len(md_10.splitlines()) <= 10


def test_proposal_conflict_detection_and_refuted_keywords(tmp_path: Path) -> None:
    kb = KnowledgeBase(tmp_path)
    kb.record(
        KnowledgeEntry(
            entry_id="ref-focal",
            exp_id="exp-10",
            outcome="REFUTED",
            component="loss_and_training",
            what_changed="Switched BCE to focal loss with gamma=2.0",
            evidence="5-fold CV dropped -0.011 (0.760 -> 0.749)",
            falsified_hypothesis="Focal loss gamma=2 improves rare-class AUC",
            behavioral_rubric="Keep calibrated BCE when competition metric is log-loss or ROC-AUC.",
            tags=["focal_loss", "gamma=2", "lr"],
        )
    )
    kb.record(
        KnowledgeEntry(
            entry_id="ref-te",
            exp_id="exp-11",
            outcome="REFUTED",
            component="features_and_representation",
            what_changed="Added target encoding on high_cardinality_user_id",
            evidence="OOF overfit +0.03 but audit dropped -0.025",
            falsified_hypothesis="Target encoding on high_cardinality_user_id generalizes to unseen users",
            tags=[],
        )
    )
    kb.record(
        KnowledgeEntry(
            entry_id="ref-zh",
            exp_id="exp-12",
            outcome="REFUTED",
            component="postproc_and_ensemble",
            what_changed="在后处理阶段加入温度缩放校准输出概率",
            evidence="验证集对数损失上升 0.009",
            falsified_hypothesis="温度缩放能降低后处理误差",
            tags=["温度缩放"],
        )
    )
    kb.record(
        KnowledgeEntry(
            entry_id="gain-cosine",
            exp_id="exp-13",
            outcome="PROVEN_GAIN",
            component="loss_and_training",
            what_changed="Enabled cosine annealing scheduler with warmup",
            evidence="CV +0.009",
            tags=["cosine_annealing"],
        )
    )

    # 1. Exact tag match (focal_loss vs "focal loss") catches repeated refuted idea.
    c1 = kb.check_proposal_conflict(
        "Try focal loss with gamma=2 to boost minority recall",
        component="loss_and_training",
    )
    assert c1["has_conflict"] is True
    assert c1["matched_entries"][0]["entry_id"] == "ref-focal"
    assert "focal_loss" in c1["matched_entries"][0]["matched_tags"]
    assert "REFUTED" in c1["warning"]

    # 2. Token-overlap match works even without explicit tags.
    c2 = kb.check_proposal_conflict(
        "Implement target encoding on high_cardinality_user_id",
        component="features_and_representation",
    )
    assert c2["has_conflict"] is True
    assert c2["matched_entries"][0]["entry_id"] == "ref-te"

    # 3. Chinese refuted tag/phrase detection works.
    c3 = kb.check_proposal_conflict(
        "尝试在后处理里增加温度缩放",
        component="postproc_and_ensemble",
    )
    assert c3["has_conflict"] is True
    assert c3["matched_entries"][0]["entry_id"] == "ref-zh"

    # 4. Component isolation: focal loss does NOT trigger conflict under postproc component.
    c4 = kb.check_proposal_conflict(
        "Try focal loss with gamma=2",
        component="postproc_and_ensemble",
    )
    assert c4["has_conflict"] is False
    assert c4["matched_entries"] == []
    assert c4["warning"] == ""

    # 5. Short ASCII tag "lr" must NOT false-match substring inside "already".
    c5 = kb.check_proposal_conflict(
        "We already verified cosine annealing warmup schedule",
        component="loss_and_training",
    )
    assert c5["has_conflict"] is False

    # 6. PROVEN_GAIN entries must NOT trigger conflict.
    c6 = kb.check_proposal_conflict(
        "Reuse cosine annealing scheduler with warmup",
        component="loss_and_training",
    )
    assert c6["has_conflict"] is False

    # 7. refuted_keywords feeds cleanly into HypothesisTournament without over-penalizing generic words.
    kws = kb.refuted_keywords(component="loss_and_training")
    assert "focal loss" in kws
    assert "loss" not in kws  # generic word excluded so Huber loss isn't falsely penalized

    tournament = HypothesisTournament.rank_and_filter(
        [
            HypothesisCandidate(
                hypothesis_id="h-repeat",
                title="Try focal loss tuning on tail examples",
                branch_kind="incumbent_refine",
                target_component="loss_and_training",
                expected_gain=0.01,
                estimated_hours=1.0,
                falsifiable_metric="5-fold AUC",
                novelty_hint=0.3,
            ),
            HypothesisCandidate(
                hypothesis_id="h-fresh",
                title="Switch to Huber loss for heavy-tailed regression targets",
                branch_kind="novel_paradigm",
                target_component="loss_and_training",
                expected_gain=0.02,
                estimated_hours=1.0,
                falsifiable_metric="5-fold RMSE",
                novelty_hint=0.8,
            ),
        ],
        locked_bottleneck="loss_and_training",
        refuted_keywords=kws,
        min_score_threshold=0.25,
        top_k=2,
    )
    admitted_ids = [item["hypothesis_id"] for item in tournament["admitted"]]
    rejected_ids = [item["hypothesis_id"] for item in tournament["rejected"]]
    assert "h-fresh" in admitted_ids
    assert "h-repeat" in rejected_ids


def test_session_hygiene_rotation_by_rounds_and_age(tmp_path: Path) -> None:
    mgr = SessionHygieneManager(tmp_path, max_rounds_per_session=4, max_session_hours=2.0)

    # Unseen bot does not rotate.
    init_check = mgr.should_rotate_session("bot-alpha", now_ts=1_000_000.0)
    assert init_check["rotate"] is False
    assert init_check["rounds"] == 0
    assert init_check["age_hours"] == 0.0

    # Record 3 turns within 1 hour -> still within budget.
    base_ts = 1_700_000_000.0
    mgr.record_turn("bot-alpha", produced_cv=False, now_ts=base_ts)
    mgr.record_turn("bot-alpha", produced_cv=True, now_ts=base_ts + 600.0)
    st3 = mgr.record_turn("bot-alpha", produced_cv=False, now_ts=base_ts + 1200.0)
    assert st3["rounds"] == 3
    assert st3["cv_rounds"] == 1
    assert st3["zero_cv_streak"] == 1
    assert mgr.should_rotate_session("bot-alpha", now_ts=base_ts + 1800.0)["rotate"] is False

    # 4th turn hits max_rounds_per_session=4 -> rotate=True.
    mgr.record_turn("bot-alpha", produced_cv=True, now_ts=base_ts + 2400.0)
    rot_rounds = mgr.should_rotate_session("bot-alpha", now_ts=base_ts + 2500.0)
    assert rot_rounds["rotate"] is True
    assert rot_rounds["rounds"] == 4
    assert "max_rounds" in rot_rounds["reason"]

    # Independent bot-beta triggers rotation strictly via session age (>= 2.0h) with only 1 round.
    mgr.record_turn("bot-beta", produced_cv=True, now_ts=base_ts)
    assert mgr.should_rotate_session("bot-beta", now_ts=base_ts + 3600.0)["rotate"] is False
    rot_age = mgr.should_rotate_session("bot-beta", now_ts=base_ts + 7200.0)
    assert rot_age["rotate"] is True
    assert rot_age["rounds"] == 1
    assert rot_age["age_hours"] >= 2.0
    assert "max_session_hours" in rot_age["reason"]

    # Mark bot-alpha rotated -> resets counters & logs rotation metadata.
    rotated_state = mgr.mark_rotated("bot-alpha", new_session_id="sess-002", now_ts=base_ts + 3000.0)
    assert rotated_state["rounds"] == 0
    assert rotated_state["cv_rounds"] == 0
    assert rotated_state["zero_cv_streak"] == 0
    assert rotated_state["rotation_count"] == 1
    assert rotated_state["session_id"] == "sess-002"
    assert rotated_state["last_rotated_utc"] is not None
    assert len(rotated_state["rotations"]) == 1
    assert rotated_state["rotations"][0]["previous_rounds"] == 4

    after_rot = mgr.should_rotate_session("bot-alpha", now_ts=base_ts + 3060.0)
    assert after_rot["rotate"] is False
    assert after_rot["rounds"] == 0
    assert mgr.state_path.is_file()


def test_compile_clean_session_handoff_synthesizes_all_sources_under_120_lines(tmp_path: Path) -> None:
    state_dir = tmp_path / ".autoresearch"
    state_dir.mkdir(parents=True, exist_ok=True)

    # 1. Create a rich NEXT_RESEARCH_PACKET.md
    packet_lines = [
        "# Demo Competition — Research Packet",
        "",
        "- **Updated (UTC)**: `2026-12-27T12:00:00+00:00`",
        "- **Audit Champion (Tier-2)**: `exp-22` (`audit=0.8124`, `reg=0.8090`, `git=a1b2c3d4`)",
        "- **Explore Best (Tier-1 Diagnostic Only)**: `exp-24` (`explore=0.8190`)",
        "- **Formal Submissions**: `2/5`",
        "- **External Frontier Target**: `0.8400` (max, `public_sota`) | Gap: `0.0276`",
        "",
        "## Next Proposals (Ranked by Admission + EVI + UCB)",
        "",
    ] + [
        f"{i}. `prop-{i:02d}` [ADMITTED] [b{i % 3}] priority=`0.{90 - i}`: Candidate idea #{i}"
        for i in range(1, 30)
    ]
    (state_dir / "NEXT_RESEARCH_PACKET.md").write_text("\n".join(packet_lines) + "\n", encoding="utf-8")

    # 2. Populate real EvolutionaryTreeArchive (active + INCUBATING + retired branch)
    tree = EvolutionaryTreeArchive(tmp_path, direction="max", default_incubation_budget=4)
    tree.add_node(
        TreeNode(
            node_id="n-base",
            parent_id=None,
            branch_id="incumbent_gbdt",
            branch_kind="incumbent_refine",
            action="draft",
            hypothesis="Baseline 5-fold LightGBM",
            cv_score=0.8124,
            is_verified=True,
        )
    )
    tree.add_node(
        TreeNode(
            node_id="n-sota-inc",
            parent_id="n-base",
            branch_id="sota_transformer",
            branch_kind="sota_fork",
            action="draft",
            hypothesis="Forked DeBERTa encoder under incubation",
            cv_score=0.8010,
            is_verified=True,
            incubation_budget=4,
        )
    )
    # Add many extra nodes to stress-test line budget bound.
    for k in range(25):
        tree.add_node(
            TreeNode(
                node_id=f"n-extra-{k:02d}",
                parent_id="n-base",
                branch_id=f"branch_{k % 4}",
                branch_kind="novel_paradigm" if k % 2 == 0 else "incumbent_refine",
                action="improve",
                hypothesis=f"Extra structural variant #{k}",
                cv_score=0.7800 + 0.001 * k,
                is_verified=True,
            )
        )

    # 3. Populate real GapAblationPlanner (locked bottleneck + ranked ablations)
    planner = GapAblationPlanner(tmp_path, direction="max", relative_gap_threshold=0.03)
    planner.record_ablation(
        "features_and_representation",
        baseline_score=0.8124,
        variant_score=0.8410,
        evidence="Upgrading domain interaction features raised CV by +0.0286",
    )
    planner.record_ablation(
        "postproc_and_ensemble",
        baseline_score=0.8124,
        variant_score=0.8160,
        evidence="Post-processing blend gained +0.0036",
    )
    planner.record_ablation(
        "loss_and_training",
        baseline_score=0.8124,
        variant_score=0.8230,
        evidence="Loss reweighting gained +0.0106",
    )
    plan_check = planner.check_gap_requires_ablation(our_lb=0.8124, sota_score=0.8500)
    assert plan_check["locked_bottleneck"] == "features_and_representation"

    # 4. Populate KnowledgeBase with 40 mixed entries (PROVEN_GAIN + REFUTED + behavioral_rubric)
    kb = KnowledgeBase(tmp_path)
    for idx in range(40):
        outcome = "PROVEN_GAIN" if idx % 3 == 0 else ("REFUTED" if idx % 3 == 1 else "INFRA_LESSON")
        kb.record(
            KnowledgeEntry(
                entry_id=f"kb-h-{idx:02d}",
                exp_id=f"exp-h-{idx:02d}",
                outcome=outcome,
                component="features_and_representation",
                what_changed=f"Change #{idx} on representation layer",
                evidence=f"CV delta={idx * 0.001:+.3f}",
                falsified_hypothesis=(f"Refuted hypothesis #{idx} with synthetic noise" if outcome == "REFUTED" else ""),
                behavioral_rubric=(f"Always check fold leakage rule #{idx}." if idx % 2 == 0 else ""),
                tags=[f"ktag_{idx}"],
            )
        )

    # Compile default handoff brief (<120 lines)
    brief_path = compile_clean_session_handoff(tmp_path)
    assert brief_path == state_dir / "FRESH_SESSION_BRIEF.md"
    assert brief_path.is_file()

    content = brief_path.read_text(encoding="utf-8")
    lines = content.splitlines()
    assert len(lines) < 120
    assert len(lines) <= 120

    # Verify all 4 synthesized sources are visibly represented.
    assert "exp-22" in content
    assert "n-sota-inc" in content or "Incubating" in content
    assert "features_and_representation" in content
    assert "Locked Bottleneck" in content
    assert "PROVEN_GAIN" in content
    assert "REFUTED" in content
    assert "### Behavioral Rubrics" in content
    assert "RUBRIC" in content
    assert "- **Totals**" not in content

    # Stress-test tight custom max_lines=45: strictly <=45 AND all 4 headings preserved.
    tight_path = compile_clean_session_handoff(tmp_path, max_lines=45)
    tight_text = tight_path.read_text(encoding="utf-8")
    assert len(tight_text.splitlines()) <= 45
    assert "## 1. Research Packet Snapshot" in tight_text
    assert "## 2. Active Branches & Incubating Stepping Stones" in tight_text
    assert "## 3. Locked Bottleneck & Ablation Focus" in tight_text
    assert "## 4. Knowledge Base (Proven / Refuted / Rubrics)" in tight_text


def test_compile_clean_session_handoff_empty_workspace_and_min_direction(tmp_path: Path) -> None:
    # Empty workspace works without error.
    brief_path = compile_clean_session_handoff(tmp_path)
    assert brief_path.is_file()
    text = brief_path.read_text(encoding="utf-8")
    assert len(text.splitlines()) < 120
    assert "not present" in text

    # Direction="min" tree archive picks lowest score as best and skips retired branches.
    state_dir = tmp_path / ".autoresearch"
    (state_dir / "tree_archive.json").write_text(
        json.dumps(
            {
                "schema": "autoresearch-tree-archive-v1",
                "direction": "min",
                "retired_branches": {"dead_branch": {"reason": "stagnant"}},
                "nodes": [
                    {
                        "node_id": "n-high",
                        "branch_id": "b_active",
                        "branch_kind": "incumbent_refine",
                        "cv_score": 168000.0,
                        "status": "VERIFIED",
                    },
                    {
                        "node_id": "n-best-low",
                        "branch_id": "b_active",
                        "branch_kind": "sota_fork",
                        "cv_score": 123500.0,
                        "status": "PROMOTED",
                    },
                    {
                        "node_id": "n-dead",
                        "branch_id": "dead_branch",
                        "branch_kind": "incumbent_refine",
                        "cv_score": 99999.0,
                        "status": "VERIFIED",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    compile_clean_session_handoff(tmp_path)
    min_text = brief_path.read_text(encoding="utf-8")
    assert "n-best-low" in min_text
    assert "123500.0" in min_text
    assert "n-dead" not in min_text
