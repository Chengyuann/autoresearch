"""AutoResearch vNext — Unified Autonomous Research & Anti-Overfitting RSI Core."""

from .job_runner import JobSupervisor, classify_job_kind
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

__all__ = [
    "BranchConfig",
    "EventDrivenRSIDaemon",
    "EvolutionaryArchive",
    "ExperimentRecord",
    "FailureClass",
    "JobSupervisor",
    "LineageSpec",
    "Proposal",
    "ScientistProposal",
    "SplitTier",
    "classify_job_kind",
    "compute_rsi_velocity",
]
__version__ = "0.7.0"
