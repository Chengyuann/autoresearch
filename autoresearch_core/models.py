"""Core strongly typed data structures for AutoResearch vNext."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class SplitTier(str, Enum):
    """Strict three-tier evaluation hierarchy (never cross-compared)."""

    EXPLORE = "explore"      # Tier-1: trace-inspectable fast iteration / CV / Val
    AUDIT = "audit"          # Tier-2: score-only blind promotion benchmark
    LOCKBOX = "lockbox"      # Tier-3: sealed one-shot pre-submission verification


class FailureClass(str, Enum):
    """Explicit separation between infrastructure failures and scientific rejections."""

    NONE = "NONE"
    TRANSIENT_INFRA = "TRANSIENT_INFRA"      # Network, quota, OOM, remote timeout (retryable after check)
    CODE_OR_CONTRACT = "CODE_OR_CONTRACT"    # Syntax, schema, missing artifact, dirty git
    OVERFIT_REJECTED = "OVERFIT_REJECTED"    # Failed same-tier blind or complexity gate
    METHOD_REFUTED = "METHOD_REFUTED"        # Cleanly ran, hypothesis statistically disproven


@dataclass
class SplitResult:
    """Per-tier evaluation result with optional per-task scores for stratified paired bootstrap."""

    tier: str
    complete: bool
    mean_score: Optional[float] = None
    cross_domain_std: Optional[float] = None
    domain_scores: Dict[str, float] = field(default_factory=dict)
    # task_id -> {"domain": str, "score": float}
    per_task: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    eval_mode: str = "full"  # "full" or "differential"
    inherited_tasks: int = 0
    wall_seconds: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SplitResult":
        return cls(**data)


@dataclass
class BranchConfig:
    """Orthogonal research branch definition with active UCB and stagnation controls."""

    name: str
    description: str
    required_for_ensemble: bool = False
    target_min_runs: int = 1
    stagnation_limit: int = 3
    novelty_prior: float = 0.02
    is_ensemble: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BranchConfig":
        return cls(**data)


@dataclass
class Proposal:
    """Unified research proposal schema (single canonical `proposal_id`)."""

    proposal_id: str
    title: str
    branch: str
    parent_exp_id: Optional[str]
    target_domain: str = "all"
    change_class: str = "mechanism_adjustment"  # new_method | mechanism_adjustment | param_tune
    expected_gain: float = 0.02
    estimated_hours: float = 0.5
    hypothesis: str = ""
    status: str = "OPEN"  # OPEN | RUNNING | COMPLETED | PRUNED

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Proposal":
        return cls(**data)


@dataclass
class ExperimentRecord:
    """Canonical single-source-of-truth experiment node stored in events.jsonl."""

    exp_id: str
    created_at_utc: str
    branch: str
    parent_exp_id: Optional[str] = None
    proposal_id: Optional[str] = None
    git_commit: Optional[str] = None
    git_dirty: bool = False
    change_class: str = "mechanism_adjustment"
    hypothesis: str = ""
    status: str = "COMPLETED"  # RUNNING | COMPLETED | FAILED | STALE_INCOMPLETE
    failure_class: str = FailureClass.NONE.value
    failure_reason: str = ""
    source_path: Optional[str] = None
    ast_branches: Optional[int] = None
    narrow_pattern_hits: int = 0
    low_support_literals: int = 0
    compute_hours: float = 0.0
    splits: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    formal_submission_ref: Optional[str] = None
    formal_public_score: Optional[float] = None

    def get_split(self, tier: SplitTier) -> Optional[SplitResult]:
        raw = self.splits.get(tier.value)
        if not raw:
            return None
        return SplitResult.from_dict(raw)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentRecord":
        return cls(**data)
