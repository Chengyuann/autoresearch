"""AutoResearch vNext — Unified Autonomous Research & Anti-Overfitting RSI Core (v0.8.0)."""

from .evaluator import double_checked_acceptance
from .guardrails import (
    ALLOWED_CHURN_RECOVERY_CLASSES,
    check_code_without_cv_guard,
    check_cv_lb_divergence,
    check_time_to_first_score,
    extract_cv_lb_pairs_from_ledger,
    run_all_discovery_guardrails,
)
from .job_runner import JobSupervisor, classify_job_kind
from .knowledge import (
    KnowledgeBase,
    KnowledgeEntry,
    SessionHygieneManager,
    compile_clean_session_handoff,
)
from .models import (
    BranchConfig,
    ExperimentRecord,
    FailureClass,
    Proposal,
    SplitTier,
)
from .rsi_daemon import (
    EventDrivenRSIDaemon,
    EvolutionaryArchive,
    LineageSpec,
    ScientistProposal,
    compute_rsi_velocity,
)
from .tree_search import (
    ComponentAblation,
    EvolutionaryTreeArchive,
    GapAblationPlanner,
    HypothesisCandidate,
    HypothesisTournament,
    TreeNode,
)

__all__ = [
    "ALLOWED_CHURN_RECOVERY_CLASSES",
    "BranchConfig",
    "ComponentAblation",
    "EventDrivenRSIDaemon",
    "EvolutionaryArchive",
    "EvolutionaryTreeArchive",
    "ExperimentRecord",
    "FailureClass",
    "GapAblationPlanner",
    "HypothesisCandidate",
    "HypothesisTournament",
    "JobSupervisor",
    "KnowledgeBase",
    "KnowledgeEntry",
    "LineageSpec",
    "Proposal",
    "ScientistProposal",
    "SessionHygieneManager",
    "SplitTier",
    "TreeNode",
    "check_code_without_cv_guard",
    "check_cv_lb_divergence",
    "check_time_to_first_score",
    "classify_job_kind",
    "compile_clean_session_handoff",
    "compute_rsi_velocity",
    "double_checked_acceptance",
    "extract_cv_lb_pairs_from_ledger",
    "run_all_discovery_guardrails",
]
__version__ = "0.8.0"
