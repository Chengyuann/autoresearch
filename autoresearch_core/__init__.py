"""AutoResearch vNext — Unified Autonomous Research & Anti-Overfitting RSI Core."""

from .job_runner import JobSupervisor, classify_job_kind
from .models import (
    BranchConfig,
    ExperimentRecord,
    FailureClass,
    Proposal,
    SplitTier,
)

__all__ = [
    "BranchConfig",
    "ExperimentRecord",
    "FailureClass",
    "JobSupervisor",
    "Proposal",
    "SplitTier",
    "classify_job_kind",
]
__version__ = "0.2.0"
