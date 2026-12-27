"""Generic self-verifying counterfactual differential evaluator with mandatory Canary checks.

Hardened against two subtle replay blind spots caught in architectural review:
1. Mandatory Canary coverage whenever `source_sha256` changes in a domain — even if
   Stage-0 CPU replay marks 0 tasks as diverged.
2. Canary verification checks BOTH final numeric score AND behavior/trace digest,
   preventing silent trajectory drift that happens to land on the same score.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
from typing import Callable, Dict, List, Optional, Sequence


@dataclass
class EpisodeReplayInput:
    task_id: str
    domain: str
    parent_clean: bool
    parent_score: float
    parent_behavior_digest: str
    recorded_outputs: Sequence[str]


@dataclass
class LiveEpisodeOutcome:
    task_id: str
    domain: str
    score: float
    behavior_digest: str


@dataclass
class DomainDiffPlan:
    domain: str
    source_changed: bool
    inheritable: List[str]
    diverged: List[str]
    unverified: List[str]
    canary_tasks: List[str]

    @property
    def live_rerun_tasks(self) -> List[str]:
        seen = set()
        out: List[str] = []
        for tid in self.diverged + self.unverified + self.canary_tasks:
            if tid not in seen:
                seen.add(tid)
                out.append(tid)
        return out


def behavior_digest(events: Sequence[str]) -> str:
    h = hashlib.sha256()
    for ev in events:
        h.update(ev.encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()[:16]


def plan_domain_diff(
    *,
    domain: str,
    episodes: Sequence[EpisodeReplayInput],
    parent_replay_fn: Callable[[str], Sequence[str]],
    cand_replay_fn: Callable[[str], Sequence[str]],
    parent_source_sha: str,
    cand_source_sha: str,
    canary_count: int = 2,
    seed: int = 42,
) -> DomainDiffPlan:
    """Stage-0 zero-GPU replay classifying inheritable, diverged, unverified & Canary tasks."""
    inheritable: List[str] = []
    diverged: List[str] = []
    unverified: List[str] = []

    for ep in episodes:
        if not ep.parent_clean or not ep.recorded_outputs:
            unverified.append(ep.task_id)
            continue
        p_out = list(parent_replay_fn(ep.task_id))
        if p_out != list(ep.recorded_outputs):
            # Parent failed self-verification (e.g. hidden cross-episode mutable state)
            unverified.append(ep.task_id)
            continue
        c_out = list(cand_replay_fn(ep.task_id))
        if c_out == list(ep.recorded_outputs):
            inheritable.append(ep.task_id)
        else:
            diverged.append(ep.task_id)

    source_changed = parent_source_sha != cand_source_sha
    canary_tasks: List[str] = []
    # Mandatory Canary whenever source changed OR any task diverged (fixes zero-diverged blindspot)
    if (source_changed or diverged) and inheritable and canary_count > 0:
        rng = random.Random(seed)
        k = min(canary_count, len(inheritable))
        canary_tasks = rng.sample(inheritable, k)

    return DomainDiffPlan(
        domain=domain,
        source_changed=source_changed,
        inheritable=inheritable,
        diverged=diverged,
        unverified=unverified,
        canary_tasks=canary_tasks,
    )


def verify_canaries_and_merge(
    *,
    plan: DomainDiffPlan,
    parent_episodes: Dict[str, EpisodeReplayInput],
    live_outcomes: Dict[str, LiveEpisodeOutcome],
    score_tol: float = 1e-6,
    fallback_full_runner: Optional[Callable[[Sequence[str]], Dict[str, LiveEpisodeOutcome]]] = None,
) -> Dict[str, object]:
    """Verify Canary score AND behavior digest; invalidate domain inheritance on any mismatch."""
    canary_mismatches: List[Dict[str, object]] = []
    for tid in plan.canary_tasks:
        p_ep = parent_episodes[tid]
        live = live_outcomes.get(tid)
        if live is None:
            canary_mismatches.append({"task_id": tid, "reason": "missing_live_canary"})
            continue
        score_diff = abs(live.score - p_ep.parent_score)
        digest_changed = live.behavior_digest != p_ep.parent_behavior_digest
        if score_diff > score_tol or digest_changed:
            canary_mismatches.append({
                "task_id": tid,
                "score_diff": round(score_diff, 6),
                "digest_changed": digest_changed,
            })

    if canary_mismatches:
        # Invalidate inheritance for the entire domain
        remaining = [tid for tid in plan.inheritable if tid not in live_outcomes]
        if fallback_full_runner is not None and remaining:
            extra = fallback_full_runner(remaining)
            merged_live = {**live_outcomes, **extra}
            return {
                "eval_mode": "full_fallback_after_canary_drift",
                "inheritance_valid": False,
                "canary_mismatches": canary_mismatches,
                "inherited_count": 0,
                "scores": {tid: o.score for tid, o in merged_live.items()},
            }
        return {
            "eval_mode": "invalidated_requires_full_rerun",
            "inheritance_valid": False,
            "canary_mismatches": canary_mismatches,
            "inherited_count": 0,
            "scores": {},
        }

    required_live = set(plan.diverged) | set(plan.unverified) | set(plan.canary_tasks)
    missing_live = sorted(tid for tid in required_live if tid not in live_outcomes)
    if missing_live:
        return {
            "eval_mode": "incomplete_missing_live_tasks",
            "inheritance_valid": False,
            "canary_mismatches": [{"task_id": tid, "reason": "missing_required_live_outcome"} for tid in missing_live],
            "missing_tasks": missing_live,
            "inherited_count": 0,
            "scores": {},
        }

    final_scores: Dict[str, float] = {}
    inherited_count = 0
    for tid, p_ep in parent_episodes.items():
        if tid in live_outcomes:
            final_scores[tid] = live_outcomes[tid].score
        elif tid in plan.inheritable:
            final_scores[tid] = p_ep.parent_score
            inherited_count += 1

    return {
        "eval_mode": "differential",
        "inheritance_valid": True,
        "canary_mismatches": [],
        "inherited_count": inherited_count,
        "scores": final_scores,
    }
