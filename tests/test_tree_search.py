"""Unit & regression tests for Decision #1 (EvolutionaryTreeArchive) and Decision #2 (GapAblationPlanner & HypothesisTournament)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from autoresearch_core.tree_search import (
    ComponentAblation,
    DEFAULT_ABLATION_COMPONENTS,
    EvolutionaryTreeArchive,
    GapAblationPlanner,
    HypothesisCandidate,
    HypothesisTournament,
    TreeNode,
)


def test_incubation_protection_and_promotion_across_three_rounds(tmp_path: Path) -> None:
    """Novel paradigm scoring 0.72 is accepted as INCUBATING below 0.78 champion,
    grows across 3 rounds, and becomes PROMOTED once it beats 0.78."""
    archive = EvolutionaryTreeArchive(tmp_path, direction="max", default_incubation_budget=4)

    # Establish incumbent global champion at 0.78
    champ = archive.add_node(
        node_id="inc-0",
        parent_id=None,
        branch_id="main",
        branch_kind="incumbent_refine",
        action="draft",
        hypothesis="Legacy GBDT champion",
        cv_score=0.78,
        is_verified=True,
    )
    assert champ["status"] == "PROMOTED"
    assert champ["accepted"] is True
    assert champ["global_best"] == 0.78

    # Round 1: novel paradigm starts at 0.72 (< 0.78) -> protected as INCUBATING!
    r1 = archive.add_node(
        node_id="nov-1",
        parent_id="inc-0",
        branch_id="novel_gnn",
        branch_kind="novel_paradigm",
        action="draft",
        hypothesis="Graph neural architecture draft",
        target_component="backbone_architecture",
        cv_score=0.72,
        is_verified=True,
    )
    assert r1["status"] == "INCUBATING"
    assert r1["accepted"] is True
    assert r1["reason"] == "protected_incubation_branch_improvement"
    assert r1["branch_rounds"] == 1
    assert r1["node"]["depth"] == 1
    assert archive.nodes["inc-0"].children_count == 1

    # Round 2: improves within branch to 0.75 (still < 0.78) -> stays INCUBATING & accepted
    r2 = archive.add_node(
        node_id="nov-2",
        parent_id="nov-1",
        branch_id="novel_gnn",
        branch_kind="novel_paradigm",
        action="improve",
        hypothesis="Add edge attention + residual pooling",
        target_component="backbone_architecture",
        cv_score=0.75,
        is_verified=True,
    )
    assert r2["status"] == "INCUBATING"
    assert r2["accepted"] is True
    assert r2["reason"] == "protected_incubation_branch_improvement"
    assert r2["branch_rounds"] == 2
    assert r2["node"]["depth"] == 2

    snap_mid = archive.snapshot()
    assert "novel_gnn" in snap_mid["incubating_branches"]
    assert snap_mid["global_best"] == 0.78

    # Round 3: grows to 0.795 (> 0.78) -> PROMOTED to new global champion!
    r3 = archive.add_node(
        node_id="nov-3",
        parent_id="nov-2",
        branch_id="novel_gnn",
        branch_kind="novel_paradigm",
        action="improve",
        hypothesis="Multi-scale message passing + cosine warmup",
        target_component="backbone_architecture",
        cv_score=0.795,
        is_verified=True,
    )
    assert r3["status"] == "PROMOTED"
    assert r3["accepted"] is True
    assert r3["reason"] == "beat_global_champion_during_incubation"
    assert r3["global_best"] == 0.795
    assert r3["node"]["depth"] == 3

    snap_end = archive.snapshot()
    assert snap_end["global_best"] == 0.795
    assert snap_end["global_best_node_id"] == "nov-3"
    assert "novel_gnn" not in snap_end["incubating_branches"]
    assert "novel_gnn" in snap_end["active_branches"]

    # Verify persistence on disk & clean reload
    assert (tmp_path / ".autoresearch" / "tree_archive.json").is_file()
    assert (tmp_path / ".autoresearch" / ".tree.lock").exists()
    reloaded = EvolutionaryTreeArchive(tmp_path)
    assert reloaded.snapshot()["total_nodes"] == 4
    assert reloaded.snapshot()["global_best"] == 0.795
    assert reloaded.nodes["nov-3"].depth == 3


def test_stepping_stone_sampling_favors_under_explored_ancestors(tmp_path: Path) -> None:
    """DGM + AIDE stepping-stone sampler picks under-explored diverse ancestor over
    an over-expanded greedy incumbent (children_count=10)."""
    archive = EvolutionaryTreeArchive(tmp_path, direction="max", default_incubation_budget=4)

    # Greedy incumbent root at 0.80, expanded 10 times with mediocre children
    archive.add_node(
        TreeNode(
            node_id="greedy-root",
            parent_id=None,
            branch_id="main",
            branch_kind="incumbent_refine",
            action="draft",
            hypothesis="Over-expanded greedy baseline",
            cv_score=0.80,
            is_verified=True,
        )
    )
    for idx in range(10):
        archive.add_node(
            node_id=f"greedy-child-{idx}",
            parent_id="greedy-root",
            branch_id="main",
            branch_kind="incumbent_refine",
            action="improve",
            hypothesis=f"Micro-tweak #{idx}",
            cv_score=0.70 + 0.005 * idx,
            is_verified=True,
            incubation_budget=20,  # Keep main active so greedy-root stays eligible
        )
    assert archive.nodes["greedy-root"].children_count == 10

    # Under-explored diverse ancestor (0 children, slightly lower score 0.79)
    archive.add_node(
        node_id="diverse-stone",
        parent_id=None,
        branch_id="sota_branch",
        branch_kind="sota_fork",
        action="draft",
        hypothesis="Fresh SOTA fork stepping stone",
        cv_score=0.79,
        is_verified=True,
    )
    assert archive.nodes["diverse-stone"].children_count == 0
    assert archive.nodes["diverse-stone"].status == "INCUBATING"

    picked = archive.sample_next_parent(novelty_weight=0.35)
    assert picked is not None
    assert picked.node_id == "diverse-stone"

    # Even without the INCUBATING bonus (a plain VERIFIED under-explored ancestor),
    # children_count=0 beats children_count=10 at nearly equal rank!
    archive.nodes["diverse-stone"].status = "VERIFIED"
    picked_verified = archive.sample_next_parent(novelty_weight=0.35)
    assert picked_verified is not None
    assert picked_verified.node_id == "diverse-stone"


def test_unverified_failed_nodes_and_branch_retirement(tmp_path: Path) -> None:
    """Unverified/missing/NaN scores become FAILED; consecutive zero-gain rounds retire the branch."""
    archive = EvolutionaryTreeArchive(tmp_path, direction="max", default_incubation_budget=2)

    # Unverified node claiming huge score -> FAILED
    bad1 = archive.add_node(
        node_id="bad-unverified",
        parent_id=None,
        branch_id="main",
        branch_kind="incumbent_refine",
        action="draft",
        hypothesis="Unverified claim",
        cv_score=0.99,
        is_verified=False,
    )
    assert bad1["status"] == "FAILED"
    assert bad1["accepted"] is False
    assert bad1["reason"] == "unverified_or_missing_score"

    # Missing or NaN score -> FAILED
    bad2 = archive.add_node(
        node_id="bad-nan",
        parent_id=None,
        branch_id="main",
        branch_kind="incumbent_refine",
        action="draft",
        hypothesis="NaN crash",
        cv_score=float("nan"),
        is_verified=True,
    )
    assert bad2["status"] == "FAILED"
    assert bad2["accepted"] is False
    assert bad2["reason"] == "unverified_or_missing_score"
    assert archive.sample_next_parent() is None

    # Establish incumbent champion 0.85
    archive.add_node(
        node_id="champ",
        parent_id=None,
        branch_id="main",
        branch_kind="incumbent_refine",
        action="draft",
        hypothesis="Strong baseline",
        cv_score=0.85,
        is_verified=True,
    )

    # Novel branch with budget=2:
    # Round 1: 0.75 -> INCUBATING (accepted)
    n1 = archive.add_node(
        node_id="nb-1",
        parent_id="champ",
        branch_id="stagnant_novel",
        branch_kind="novel_paradigm",
        action="draft",
        hypothesis="Draft paradigm",
        cv_score=0.75,
        is_verified=True,
        incubation_budget=2,
    )
    assert n1["status"] == "INCUBATING" and n1["accepted"] is True

    # Round 2 (still <= budget=2): 0.74 -> no improvement within incubating branch (streak=1)
    n2 = archive.add_node(
        node_id="nb-2",
        parent_id="nb-1",
        branch_id="stagnant_novel",
        branch_kind="novel_paradigm",
        action="improve",
        hypothesis="Stalled tweak 1",
        cv_score=0.74,
        is_verified=True,
        incubation_budget=2,
    )
    assert n2["status"] == "VERIFIED"
    assert n2["accepted"] is False
    assert n2["reason"] == "no_improvement_within_incubating_branch"
    assert n2["branch_retired"] is False

    # Round 3 (post-incubation, streak=2 >= budget=2): 0.75 (tie, zero gain) -> branch retired!
    n3 = archive.add_node(
        node_id="nb-3",
        parent_id="nb-1",
        branch_id="stagnant_novel",
        branch_kind="novel_paradigm",
        action="improve",
        hypothesis="Stalled tweak 2",
        cv_score=0.75,
        is_verified=True,
        incubation_budget=2,
    )
    assert n3["status"] == "VERIFIED"
    assert n3["accepted"] is False
    assert n3["branch_retired"] is True

    snap = archive.snapshot()
    assert "stagnant_novel" in snap["retired_branches"]
    assert "stagnant_novel" not in snap["active_branches"]
    assert "stagnant_novel" not in snap["incubating_branches"]

    # Retired branch nodes are excluded from sample_next_parent
    assert archive.sample_next_parent(branch_kind="novel_paradigm") is None
    assert archive.sample_next_parent().node_id == "champ"


def test_post_incubation_stepping_stone_branch_best(tmp_path: Path) -> None:
    """After incubation window ends, non-incumbent branches that improve branch_best stay accepted as stepping stones."""
    archive = EvolutionaryTreeArchive(tmp_path, direction="max", default_incubation_budget=2)
    archive.add_node(
        node_id="inc-0",
        parent_id=None,
        branch_id="main",
        branch_kind="incumbent_refine",
        action="draft",
        hypothesis="Champion",
        cv_score=0.90,
        is_verified=True,
    )
    archive.add_node(
        node_id="sf-1",
        parent_id="inc-0",
        branch_id="sota_x",
        branch_kind="sota_fork",
        action="draft",
        hypothesis="S0",
        cv_score=0.80,
        is_verified=True,
    )
    archive.add_node(
        node_id="sf-2",
        parent_id="sf-1",
        branch_id="sota_x",
        branch_kind="sota_fork",
        action="improve",
        hypothesis="S1",
        cv_score=0.84,
        is_verified=True,
    )
    # Round 3 (> budget=2) still improves branch_best (0.87 > 0.84) -> stepping_stone_branch_best
    r3 = archive.add_node(
        node_id="sf-3",
        parent_id="sf-2",
        branch_id="sota_x",
        branch_kind="sota_fork",
        action="improve",
        hypothesis="S2",
        cv_score=0.87,
        is_verified=True,
    )
    assert r3["status"] == "VERIFIED"
    assert r3["accepted"] is True
    assert r3["reason"] == "stepping_stone_branch_best"
    assert r3["branch_retired"] is False


def test_direction_min_santa26_archive_and_ablation_planner(tmp_path: Path) -> None:
    """Santa 26 style minimization (`direction='min'`) works end-to-end for both
    EvolutionaryTreeArchive and GapAblationPlanner."""
    archive = EvolutionaryTreeArchive(tmp_path, direction="min", default_incubation_budget=4)

    # Incumbent baseline at 130,000 instructions (lower is better)
    base = archive.add_node(
        node_id="santa-base",
        parent_id=None,
        branch_id="greedy_main",
        branch_kind="incumbent_refine",
        action="draft",
        hypothesis="Greedy heuristic baseline",
        cv_score=130000.0,
        is_verified=True,
    )
    assert base["status"] == "PROMOTED"
    assert base["global_best"] == 130000.0

    # Novel CP-SAT paradigm starts worse (138,000 > 130,000) -> protected as INCUBATING
    cp1 = archive.add_node(
        node_id="cp-1",
        parent_id="santa-base",
        branch_id="cp_exact",
        branch_kind="novel_paradigm",
        action="draft",
        hypothesis="Initial exact CP-SAT sub-DAG formulation",
        target_component="backbone_architecture",
        cv_score=138000.0,
        is_verified=True,
    )
    assert cp1["status"] == "INCUBATING"
    assert cp1["accepted"] is True

    # Round 2 drops to 132,000 (< 138,000 branch_best, still > 130,000 global_best) -> INCUBATING
    cp2 = archive.add_node(
        node_id="cp-2",
        parent_id="cp-1",
        branch_id="cp_exact",
        branch_kind="novel_paradigm",
        action="improve",
        hypothesis="Symmetry breaking + register liveness cuts",
        target_component="backbone_architecture",
        cv_score=132000.0,
        is_verified=True,
    )
    assert cp2["status"] == "INCUBATING"
    assert cp2["accepted"] is True
    assert cp2["delta_vs_branch"] == 6000.0

    # Round 3 breaks global record at 123,700 (< 130,000) -> PROMOTED!
    cp3 = archive.add_node(
        node_id="cp-3",
        parent_id="cp-2",
        branch_id="cp_exact",
        branch_kind="novel_paradigm",
        action="improve",
        hypothesis="Windowed exact scheduling + fusion",
        target_component="backbone_architecture",
        cv_score=123700.0,
        is_verified=True,
    )
    assert cp3["status"] == "PROMOTED"
    assert cp3["accepted"] is True
    assert cp3["global_best"] == 123700.0
    assert cp3["delta_vs_global"] == 6300.0

    # Track allocation in min mode: trailing SOTA (140k vs 123,875) prioritizes sota_fork & novel_paradigm
    alloc_behind = archive.recommend_track_allocation(our_lb=140000.0, sota_score=123875.0, slots=3)
    assert [s["branch_kind"] for s in alloc_behind] == ["sota_fork", "novel_paradigm", "incumbent_refine"]
    assert all(s["trailing_sota"] is True for s in alloc_behind)

    # Leading SOTA (123,700 vs 123,875) leads with incumbent_refine
    alloc_ahead = archive.recommend_track_allocation(our_lb=123700.0, sota_score=123875.0, slots=3)
    assert alloc_ahead[0]["branch_kind"] == "incumbent_refine"
    assert all(s["trailing_sota"] is False for s in alloc_ahead)

    # GapAblationPlanner in min mode
    planner = GapAblationPlanner(tmp_path, direction="min", relative_gap_threshold=0.03)
    check1 = planner.check_gap_requires_ablation(our_lb=140000.0, sota_score=123875.0, lb_top1=122500.0)
    assert check1["ablation_required"] is True
    assert check1["locked_bottleneck"] is None
    assert check1["relative_lag"] > 0.03
    assert check1["gap_vs_top1"] == 17500.0

    # Record ablations: lower variant_score -> positive impact_delta!
    ab1 = planner.record_ablation("postproc_and_ensemble", 140000.0, 139200.0, "local peephole pass")
    assert ab1["ablation"]["impact_delta"] == 800.0
    ab2 = planner.record_ablation("backbone_architecture", 140000.0, 128500.0, "CP-SAT exact scheduler")
    assert ab2["ablation"]["impact_delta"] == 11500.0
    ab3 = planner.record_ablation("features_and_representation", 140000.0, 141200.0, "regressed graph order")
    assert ab3["ablation"]["impact_delta"] == -1200.0

    check2 = planner.check_gap_requires_ablation(our_lb=140000.0, sota_score=123875.0)
    assert check2["ablation_required"] is False
    assert check2["locked_bottleneck"] == "backbone_architecture"
    assert check2["parallel_slots"] == 3
    assert check2["ranked_components"][0]["component"] == "backbone_architecture"
    assert check2["ranked_components"][0]["impact_delta"] == 11500.0
    assert check2["ranked_components"][-1]["impact_delta"] == -1200.0


def test_gap_ablation_planner_threshold_locking_and_persistence(tmp_path: Path) -> None:
    """GapAblationPlanner requires ablation when trailing SOTA by >3%, locks highest-impact
    component once ablations are recorded, persists to disk, and re-gates on a new lagging baseline."""
    planner = GapAblationPlanner(tmp_path, direction="max", relative_gap_threshold=0.03)

    # Within 3% gap (0.785 vs 0.80 => 1.875% lag) -> ablation NOT required
    within = planner.check_gap_requires_ablation(our_lb=0.785, sota_score=0.80)
    assert within["ablation_required"] is False
    assert within["relative_lag"] < 0.03

    # Trailing by >3% (0.72 vs 0.80 => 10% lag) with no ablations -> ablation REQUIRED
    gate = planner.check_gap_requires_ablation(our_lb=0.72, sota_score=0.80)
    assert gate["ablation_required"] is True
    assert gate["locked_bottleneck"] is None
    assert gate["recommended_components"] == list(DEFAULT_ABLATION_COMPONENTS)
    assert math.isclose(gate["relative_lag"], 0.10, rel_tol=1e-5)

    # Record component ablations on baseline 0.72
    planner.record_ablation("data_and_split", 0.72, 0.726, "stratified group k-fold")
    planner.record_ablation("features_and_representation", 0.72, 0.768, "domain interaction tensors")
    planner.record_ablation("postproc_and_ensemble", 0.72, 0.731, "temperature scaling")

    # Reload from disk into a fresh planner instance
    plan_file = tmp_path / ".autoresearch" / "ablation_plan.json"
    assert plan_file.is_file()
    raw_disk = json.loads(plan_file.read_text(encoding="utf-8"))
    assert raw_disk["locked_bottleneck"] == "features_and_representation"
    assert len(raw_disk["ablations"]) == 3

    planner2 = GapAblationPlanner(tmp_path, direction="max", relative_gap_threshold=0.03)
    unlocked = planner2.check_gap_requires_ablation(our_lb=0.72, sota_score=0.80)
    assert unlocked["ablation_required"] is False
    assert unlocked["locked_bottleneck"] == "features_and_representation"
    assert unlocked["parallel_slots"] == 3
    assert [c["component"] for c in unlocked["ranked_components"]] == [
        "features_and_representation",
        "postproc_and_ensemble",
        "data_and_split",
    ]

    # When baseline moves to 0.76 and SOTA moves to 0.85 (>10% lag), old 0.72 ablations don't cover 0.76
    new_baseline_gate = planner2.check_gap_requires_ablation(our_lb=0.76, sota_score=0.85)
    assert new_baseline_gate["ablation_required"] is True
    assert new_baseline_gate["locked_bottleneck"] is None


def test_hypothesis_tournament_promotes_bottleneck_novel_and_rejects_refuted_microtweaks() -> None:
    """HypothesisTournament promotes bottleneck-aligned novel hypotheses and rejects
    micro-tweaks conflicting with refuted_keywords."""
    candidates = [
        HypothesisCandidate(
            hypothesis_id="h-novel-bottleneck",
            title="Replace MLP encoder with temporal graph transformer",
            branch_kind="novel_paradigm",
            target_component="backbone_architecture",
            expected_gain=0.05,
            estimated_hours=1.5,
            falsifiable_metric="5-fold CV AUC >= 0.77",
            novelty_hint=0.85,
        ),
        HypothesisCandidate(
            hypothesis_id="h-sota-fork",
            title="Fork open-source DeBERTa-v3 SOTA backbone with multi-sample dropout",
            branch_kind="sota_fork",
            target_component="backbone_architecture",
            expected_gain=0.06,
            estimated_hours=2.0,
            falsifiable_metric="S0 local CV >= 0.79",
            novelty_hint=0.70,
        ),
        HypothesisCandidate(
            hypothesis_id="h-refuted-tweak",
            title="Tune cosine lr schedule and threshold postproc",
            branch_kind="incumbent_refine",
            target_component="postproc_and_ensemble",
            expected_gain=0.003,
            estimated_hours=1.0,
            falsifiable_metric="CV >= 0.723",
            novelty_hint=0.20,
        ),
        HypothesisCandidate(
            hypothesis_id="h-refuted-even-high-gain",
            title="Random seed sweep on legacy GBDT",
            branch_kind="incumbent_refine",
            target_component="loss_and_training",
            expected_gain=5000.0,  # Large Santa-scale gain must NOT overpower -0.50 refuted penalty
            estimated_hours=0.5,
            falsifiable_metric="",
            novelty_hint=0.10,
        ),
        HypothesisCandidate(
            hypothesis_id="h-already-safe",
            title="Already normalized residual attention block",
            branch_kind="novel_paradigm",
            target_component="features_and_representation",
            expected_gain=0.03,
            estimated_hours=1.0,
            falsifiable_metric="CV >= 0.75",
            novelty_hint=0.65,
        ),
    ]

    # Works both via instance and direct class call
    res = HypothesisTournament().rank_and_filter(
        candidates,
        locked_bottleneck="backbone_architecture",
        refuted_keywords=("lr", "threshold", "random seed"),
        min_score_threshold=0.25,
        top_k=3,
    )
    res_cls = HypothesisTournament.rank_and_filter(
        candidates,
        locked_bottleneck="backbone_architecture",
        refuted_keywords=("lr", "threshold", "random seed"),
        min_score_threshold=0.25,
        top_k=3,
    )
    assert res == res_cls
    assert res["locked_bottleneck"] == "backbone_architecture"

    admitted_ids = [item["hypothesis_id"] for item in res["admitted"]]
    rejected_map = {item["hypothesis_id"]: item for item in res["rejected"]}

    # Top 2 must be the bottleneck-aligned structural hypotheses
    assert admitted_ids[0] == "h-novel-bottleneck"
    assert admitted_ids[1] == "h-sota-fork"
    # "Already" must NOT falsely collide with short refuted keyword "lr"
    assert "h-already-safe" in admitted_ids
    assert len(admitted_ids) == 3

    # Both refuted micro-tweaks must be rejected with -0.50 refuted penalty
    assert "h-refuted-tweak" in rejected_map
    assert rejected_map["h-refuted-tweak"]["breakdown"]["refuted_penalty"] == -0.50
    assert set(rejected_map["h-refuted-tweak"]["matched_refuted_keywords"]) == {"lr", "threshold"}
    assert rejected_map["h-refuted-tweak"]["score"] < 0.25

    assert "h-refuted-even-high-gain" in rejected_map
    assert rejected_map["h-refuted-even-high-gain"]["breakdown"]["refuted_penalty"] == -0.50
    assert rejected_map["h-refuted-even-high-gain"]["score"] < 0.25


def test_hypothesis_tournament_top_k_and_validation_errors(tmp_path: Path) -> None:
    """Verify top_k enforcement and strict input validation."""
    cands = [
        HypothesisCandidate(
            hypothesis_id=f"h-{i}",
            title=f"Novel architecture variant {i}",
            branch_kind="novel_paradigm",
            target_component="backbone_architecture",
            expected_gain=0.02 * (i + 1),
            estimated_hours=1.0,
            falsifiable_metric="CV improves",
            novelty_hint=0.7,
        )
        for i in range(4)
    ]
    out = HypothesisTournament.rank_and_filter(
        cands, locked_bottleneck="backbone_architecture", min_score_threshold=0.25, top_k=2
    )
    assert len(out["admitted"]) == 2
    assert len(out["rejected"]) == 2
    assert all(r["rejection_reason"] == "exceeded_top_k" for r in out["rejected"])

    with pytest.raises(ValueError):
        EvolutionaryTreeArchive(tmp_path, direction="sideways")

    archive = EvolutionaryTreeArchive(tmp_path, direction="max")
    with pytest.raises(ValueError):
        archive.add_node(
            node_id="bad-kind",
            parent_id=None,
            branch_id="b1",
            branch_kind="unknown_kind",
            action="draft",
            hypothesis="x",
            cv_score=0.5,
            is_verified=True,
        )
    with pytest.raises(ValueError):
        GapAblationPlanner(tmp_path, direction="invalid")


def test_cross_instance_atomic_sync_and_empty_state(tmp_path: Path) -> None:
    """Two archive instances sharing the same root preserve each other's writes via file lock & reload."""
    a1 = EvolutionaryTreeArchive(tmp_path, direction="max")
    a2 = EvolutionaryTreeArchive(tmp_path, direction="max")

    assert a1.sample_next_parent() is None
    empty_snap = a1.snapshot()
    assert empty_snap["total_nodes"] == 0
    assert empty_snap["global_best"] is None
    assert empty_snap["top_stepping_stones"] == []

    a1.add_node(
        node_id="w1",
        parent_id=None,
        branch_id="b1",
        branch_kind="incumbent_refine",
        action="draft",
        hypothesis="First worker node",
        cv_score=0.75,
        is_verified=True,
    )
    a2.add_node(
        node_id="w2",
        parent_id="w1",
        branch_id="b2",
        branch_kind="sota_fork",
        action="draft",
        hypothesis="Second worker SOTA fork",
        cv_score=0.74,
        is_verified=True,
    )

    snap1 = a1.snapshot()
    assert snap1["total_nodes"] == 2
    assert set(snap1["active_branches"]) == {"b1", "b2"}
    assert snap1["incubating_branches"] == ["b2"]
    assert a1.nodes["w1"].children_count == 1
    assert a1.nodes["w2"].depth == 1

    # Manual branch retirement removes b2 from active/incubating and parent sampling
    a2.retire_branch("b2", reason="superseded")
    snap_after = a1.snapshot()
    assert "b2" in snap_after["retired_branches"]
    assert "b2" not in snap_after["active_branches"]
    assert a1.sample_next_parent().node_id == "w1"

