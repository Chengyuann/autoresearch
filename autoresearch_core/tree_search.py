"""Multi-Branch Evolutionary Tree Archive, Gap-Ablation Planner & Hypothesis Tournament (v0.8.0).

Pure Python 3.9+ standard-library module implementing:
  - Decision #1: Multi-Branch Evolutionary Tree Archive with Stepping-Stone Incubation
    (inspired by Darwin Godel Machine arXiv:2505.22954 and AIDE arXiv:2502.13138).
    Protects nascent `novel_paradigm` and `sota_fork` branches during an incubation window so
    promising structural shifts are not discarded solely for trailing a polished legacy incumbent,
    while retiring stagnant branches after consecutive zero-gain rounds.
  - Decision #2: MLE-STAR Gap-Ablation Planner & Hypothesis Pre-Screening Tournament.
    Enforces targeted component ablation when trailing external SOTA beyond a relative gap
    threshold, locks onto the highest-impact bottleneck component, and pre-screens candidate
    hypotheses by bottleneck alignment, ROI, novelty, falsifiability, structural shift, and
    refuted-keyword conflict penalties.

Zero external dependencies. Uses `fcntl.flock` and atomic JSON writes matching `rsi_daemon.py`.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import threading
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]


SCHEMA_TREE_ARCHIVE = "autoresearch-tree-archive-v1"
SCHEMA_ABLATION_PLAN = "autoresearch-ablation-plan-v1"

VALID_BRANCH_KINDS: Tuple[str, ...] = (
    "sota_fork",
    "novel_paradigm",
    "incumbent_refine",
    "ablation",
)
VALID_ACTIONS: Tuple[str, ...] = ("draft", "debug", "improve", "ablate")
VALID_NODE_STATUSES: Tuple[str, ...] = (
    "DRAFT",
    "INCUBATING",
    "PROMOTED",
    "VERIFIED",
    "FAILED",
    "RETIRED",
)
DEFAULT_ABLATION_COMPONENTS: Tuple[str, ...] = (
    "data_and_split",
    "features_and_representation",
    "backbone_architecture",
    "loss_and_training",
    "postproc_and_ensemble",
)

_SCORE_EPS = 1e-12


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


@contextmanager
def _file_lock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+", encoding="utf-8")
    try:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        if fcntl is not None:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def _normalize_direction(direction: str) -> str:
    norm = str(direction).strip().lower()
    if norm not in ("min", "max"):
        raise ValueError(f"Unsupported direction: {direction!r} (expected 'min' or 'max')")
    return norm


def _is_better(candidate: float, incumbent: Optional[float], direction: str) -> bool:
    if incumbent is None:
        return True
    if direction == "min":
        return candidate < incumbent - _SCORE_EPS
    return candidate > incumbent + _SCORE_EPS


def _improvement_delta(candidate: float, incumbent: Optional[float], direction: str) -> float:
    """Positive value means strict improvement of `candidate` over `incumbent`."""
    if incumbent is None:
        return 0.0
    return (incumbent - candidate) if direction == "min" else (candidate - incumbent)


def _parse_finite_float(val: Any) -> Tuple[Optional[float], Optional[str]]:
    if val is None or isinstance(val, bool):
        return None, None if val is None else f"invalid_bool_score:{val!r}"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None, f"invalid_non_numeric_score:{val!r}"
    if not math.isfinite(num):
        return None, f"invalid_non_finite_score:{val!r}"
    return num, None


def _file_signature(path: Path) -> Optional[Tuple[int, int, int]]:
    try:
        st = path.stat()
        return (st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _normalize_match_text(text: str) -> str:
    cleaned = re.sub(r"[_/\-]+", " ", str(text).lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _keyword_overlaps_title(title: str, keyword: str) -> bool:
    norm_title = _normalize_match_text(title)
    norm_kw = _normalize_match_text(keyword)
    if not norm_kw or not norm_title:
        return False
    is_ascii_alnum = all(ch.isascii() and (ch.isalnum() or ch == " ") for ch in norm_kw)
    if is_ascii_alnum and len(norm_kw) < 4:
        pattern = rf"(?<![a-z0-9]){re.escape(norm_kw)}(?![a-z0-9])"
        return re.search(pattern, norm_title) is not None
    return norm_kw in norm_title


# ---------------------------------------------------------------------------
# Decision #1: Multi-Branch Evolutionary Tree Archive & Incubation
# ---------------------------------------------------------------------------


@dataclass
class TreeNode:
    node_id: str
    parent_id: Optional[str]
    branch_id: str
    branch_kind: str  # "sota_fork" | "novel_paradigm" | "incumbent_refine" | "ablation"
    action: str  # "draft" | "debug" | "improve" | "ablate"
    hypothesis: str
    target_component: str = "general"
    cv_score: Optional[float] = None
    online_lb: Optional[float] = None
    is_verified: bool = False
    status: str = "DRAFT"  # "DRAFT" | "INCUBATING" | "PROMOTED" | "VERIFIED" | "FAILED" | "RETIRED"
    depth: int = 0
    children_count: int = 0
    incubation_budget: int = 4
    git_commit: Optional[str] = None
    notes: str = ""
    created_at_utc: str = field(default_factory=_utc_now)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> TreeNode:
        known = set(cls.__dataclass_fields__.keys())
        clean = {k: v for k, v in raw.items() if k in known}
        return cls(**clean)


class EvolutionaryTreeArchive:
    """Multi-branch evolutionary tree archive with stepping-stone incubation protection.

    Persisted at `<root>/.autoresearch/tree_archive.json` with lock
    `<root>/.autoresearch/.tree.lock`.
    """

    def __init__(
        self,
        root: Path,
        direction: str = "max",
        default_incubation_budget: int = 4,
    ) -> None:
        self.root = Path(root)
        self.state_dir = self.root / ".autoresearch"
        self.archive_path = self.state_dir / "tree_archive.json"
        self.lock_path = self.state_dir / ".tree.lock"
        self.direction = _normalize_direction(direction)
        self.default_incubation_budget = max(1, int(default_incubation_budget))
        self.nodes: Dict[str, TreeNode] = {}
        self.retired_branches: Dict[str, Dict[str, Any]] = {}
        self._last_disk_sig: Optional[Tuple[int, int, int]] = None
        with _file_lock(self.lock_path):
            self._load_locked()

    def _load_locked(self) -> None:
        if not self.archive_path.is_file():
            self._last_disk_sig = None
            return
        data = json.loads(self.archive_path.read_text(encoding="utf-8"))
        self.direction = _normalize_direction(data.get("direction", self.direction))
        self.default_incubation_budget = max(
            1, int(data.get("default_incubation_budget", self.default_incubation_budget))
        )
        self.nodes = {}
        raw_nodes = data.get("nodes") or []
        if isinstance(raw_nodes, dict):
            for raw in raw_nodes.values():
                node = TreeNode.from_dict(raw)
                self.nodes[node.node_id] = node
        else:
            for raw in raw_nodes:
                node = TreeNode.from_dict(raw)
                self.nodes[node.node_id] = node
        raw_retired = data.get("retired_branches") or {}
        if isinstance(raw_retired, list):
            self.retired_branches = {str(b): {"retired_at_utc": None, "reason": "retired"} for b in raw_retired}
        elif isinstance(raw_retired, dict):
            self.retired_branches = {str(k): dict(v) if isinstance(v, dict) else {"reason": str(v)} for k, v in raw_retired.items()}
        else:
            self.retired_branches = {}
        self._last_disk_sig = _file_signature(self.archive_path)

    def _reload_if_disk_changed_locked(self) -> None:
        current_sig = _file_signature(self.archive_path)
        if current_sig is not None and current_sig != self._last_disk_sig:
            self._load_locked()

    def _save_locked(self) -> None:
        payload = {
            "schema": SCHEMA_TREE_ARCHIVE,
            "direction": self.direction,
            "default_incubation_budget": self.default_incubation_budget,
            "updated_at_utc": _utc_now(),
            "retired_branches": self.retired_branches,
            "nodes": [node.to_dict() for node in self.nodes.values()],
        }
        _atomic_write_json(self.archive_path, payload)
        self._last_disk_sig = _file_signature(self.archive_path)

    def save(self) -> None:
        with _file_lock(self.lock_path):
            self._save_locked()

    def _verified_nodes(self, *, exclude_node_id: Optional[str] = None) -> List[TreeNode]:
        out: List[TreeNode] = []
        for n in self.nodes.values():
            if exclude_node_id is not None and n.node_id == exclude_node_id:
                continue
            if n.is_verified and n.cv_score is not None and n.status != "FAILED":
                out.append(n)
        return out

    def _best_score_of(self, nodes: Sequence[TreeNode]) -> Optional[float]:
        best: Optional[float] = None
        for n in nodes:
            if n.cv_score is None:
                continue
            if best is None or _is_better(n.cv_score, best, self.direction):
                best = n.cv_score
        return best

    def _best_node_of(self, nodes: Sequence[TreeNode]) -> Optional[TreeNode]:
        best_node: Optional[TreeNode] = None
        for n in nodes:
            if n.cv_score is None:
                continue
            if best_node is None or _is_better(n.cv_score, best_node.cv_score, self.direction):
                best_node = n
        return best_node

    def evaluate_node_acceptance(self, node: TreeNode) -> Dict[str, Any]:
        """Compute acceptance, incubation protection, promotion, and branch retirement decision."""
        parsed_cv, cv_err = _parse_finite_float(node.cv_score)
        budget = max(1, int(node.incubation_budget or self.default_incubation_budget))

        prior_verified = self._verified_nodes(exclude_node_id=node.node_id)
        prior_branch_verified = [n for n in prior_verified if n.branch_id == node.branch_id]
        global_best = self._best_score_of(prior_verified)
        branch_best = self._best_score_of(prior_branch_verified)

        if not node.is_verified or parsed_cv is None or cv_err is not None:
            return {
                "node_id": node.node_id,
                "branch_id": node.branch_id,
                "branch_kind": node.branch_kind,
                "status": "FAILED",
                "accepted": False,
                "reason": "unverified_or_missing_score",
                "global_best_before": global_best,
                "branch_best_before": branch_best,
                "branch_rounds": len(prior_branch_verified),
                "incubation_budget": budget,
                "branch_retired": node.branch_id in self.retired_branches,
                "zero_gain_streak": 0,
                "delta_vs_global": 0.0,
                "delta_vs_branch": 0.0,
            }

        branch_rounds = len(prior_branch_verified) + 1
        beats_global = _is_better(parsed_cv, global_best, self.direction)
        beats_branch = _is_better(parsed_cv, branch_best, self.direction)
        delta_vs_global = round(_improvement_delta(parsed_cv, global_best, self.direction), 8)
        delta_vs_branch = round(_improvement_delta(parsed_cv, branch_best, self.direction), 8)

        # Compute consecutive zero-gain rounds on this branch's own branch_best.
        running_best: Optional[float] = None
        zero_gain_streak = 0
        for prev in prior_branch_verified:
            assert prev.cv_score is not None
            if running_best is None or _is_better(prev.cv_score, running_best, self.direction):
                running_best = prev.cv_score
                zero_gain_streak = 0
            else:
                zero_gain_streak += 1
        if running_best is None or _is_better(parsed_cv, running_best, self.direction):
            zero_gain_streak = 0
        else:
            zero_gain_streak += 1

        branch_retired = False

        # Incubation Protection Rule
        if node.branch_kind in ("novel_paradigm", "sota_fork") and branch_rounds <= budget:
            if beats_global:
                status = "PROMOTED"
                accepted = True
                reason = "beat_global_champion_during_incubation"
            elif branch_best is None or beats_branch:
                status = "INCUBATING"
                accepted = True
                reason = "protected_incubation_branch_improvement"
            else:
                status = "VERIFIED"
                accepted = False
                reason = "no_improvement_within_incubating_branch"
        else:
            # Post-incubation / incumbent_refine / ablation rule
            if beats_global:
                status = "PROMOTED"
                accepted = True
                reason = "beat_global_champion"
            elif beats_branch and node.branch_kind != "incumbent_refine":
                status = "VERIFIED"
                accepted = True
                reason = "stepping_stone_branch_best"
            else:
                status = "VERIFIED"
                accepted = False
                if zero_gain_streak >= budget:
                    branch_retired = True
                    reason = "branch_retired_after_zero_gain_streak"
                else:
                    reason = "no_improvement"

        return {
            "node_id": node.node_id,
            "branch_id": node.branch_id,
            "branch_kind": node.branch_kind,
            "status": status,
            "accepted": accepted,
            "reason": reason,
            "global_best_before": global_best,
            "branch_best_before": branch_best,
            "branch_rounds": branch_rounds,
            "incubation_budget": budget,
            "branch_retired": branch_retired,
            "zero_gain_streak": zero_gain_streak,
            "delta_vs_global": delta_vs_global,
            "delta_vs_branch": delta_vs_branch,
        }

    def add_node(
        self,
        node: Optional[TreeNode] = None,
        *,
        node_id: Optional[str] = None,
        parent_id: Optional[str] = None,
        branch_id: str = "main",
        branch_kind: str = "incumbent_refine",
        action: str = "improve",
        hypothesis: str = "",
        target_component: str = "general",
        cv_score: Optional[float] = None,
        online_lb: Optional[float] = None,
        is_verified: bool = False,
        incubation_budget: Optional[int] = None,
        git_commit: Optional[str] = None,
        notes: str = "",
        created_at_utc: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Insert a node into the evolutionary tree, update lineage counters, and persist."""
        with _file_lock(self.lock_path):
            self._reload_if_disk_changed_locked()

            if node is None:
                assigned_id = node_id or f"node-{len(self.nodes) + 1:04d}"
                eff_budget = (
                    max(1, int(incubation_budget))
                    if incubation_budget is not None
                    else self.default_incubation_budget
                )
                target = TreeNode(
                    node_id=assigned_id,
                    parent_id=parent_id,
                    branch_id=branch_id,
                    branch_kind=branch_kind,
                    action=action,
                    hypothesis=hypothesis,
                    target_component=target_component,
                    cv_score=cv_score,
                    online_lb=online_lb,
                    is_verified=bool(is_verified),
                    incubation_budget=eff_budget,
                    git_commit=git_commit,
                    notes=notes,
                    created_at_utc=created_at_utc or _utc_now(),
                )
            else:
                target = TreeNode.from_dict(node.to_dict())
                if incubation_budget is not None:
                    target.incubation_budget = max(1, int(incubation_budget))
                else:
                    target.incubation_budget = max(1, int(target.incubation_budget))

            if target.branch_kind not in VALID_BRANCH_KINDS:
                raise ValueError(
                    f"Unsupported branch_kind: {target.branch_kind!r} (expected one of {VALID_BRANCH_KINDS})"
                )
            if target.action not in VALID_ACTIONS:
                raise ValueError(
                    f"Unsupported action: {target.action!r} (expected one of {VALID_ACTIONS})"
                )
            if target.node_id in self.nodes:
                raise ValueError(f"Duplicate node_id: {target.node_id!r}")

            parsed_cv, cv_err = _parse_finite_float(target.cv_score)
            target.cv_score = parsed_cv if cv_err is None else None
            parsed_lb, lb_err = _parse_finite_float(target.online_lb)
            target.online_lb = parsed_lb if lb_err is None else None

            if target.parent_id is None:
                target.depth = 0
            elif target.parent_id in self.nodes:
                parent_node = self.nodes[target.parent_id]
                target.depth = parent_node.depth + 1
                parent_node.children_count += 1
            else:
                target.depth = max(1, int(target.depth))

            decision = self.evaluate_node_acceptance(target)
            target.status = decision["status"]
            self.nodes[target.node_id] = target

            if decision["status"] == "PROMOTED" and target.branch_id in self.retired_branches:
                self.retired_branches.pop(target.branch_id, None)
            elif decision["branch_retired"]:
                self.retired_branches[target.branch_id] = {
                    "retired_at_utc": _utc_now(),
                    "reason": decision["reason"],
                    "zero_gain_streak": decision["zero_gain_streak"],
                    "last_node_id": target.node_id,
                }

            all_verified = self._verified_nodes()
            branch_verified = [n for n in all_verified if n.branch_id == target.branch_id]
            global_best_after = self._best_score_of(all_verified)
            branch_best_after = self._best_score_of(branch_verified)

            self._save_locked()

            out = dict(decision)
            out["global_best"] = global_best_after
            out["branch_best"] = branch_best_after
            out["node"] = target.to_dict()
            return out

    def get_node(self, node_id: str) -> Optional[TreeNode]:
        return self.nodes.get(node_id)

    def branch_nodes(self, branch_id: str) -> List[TreeNode]:
        return [n for n in self.nodes.values() if n.branch_id == branch_id]

    def retire_branch(self, branch_id: str, reason: str = "manual") -> Dict[str, Any]:
        """Explicitly retire a branch so its nodes are excluded from future parent sampling."""
        with _file_lock(self.lock_path):
            self._reload_if_disk_changed_locked()
            retired_count = 0
            for n in self.nodes.values():
                if n.branch_id == branch_id and n.status not in ("PROMOTED", "FAILED"):
                    n.status = "RETIRED"
                    retired_count += 1
            self.retired_branches[branch_id] = {
                "retired_at_utc": _utc_now(),
                "reason": str(reason),
                "nodes_marked_retired": retired_count,
            }
            self._save_locked()
            return {
                "branch_id": branch_id,
                "retired": True,
                "reason": str(reason),
                "nodes_marked_retired": retired_count,
            }

    def rank_parent_candidates(
        self,
        branch_kind: Optional[str] = None,
        novelty_weight: float = 0.35,
    ) -> List[Dict[str, Any]]:
        """Score and rank eligible stepping-stone ancestors (DGM + AIDE style)."""
        with _file_lock(self.lock_path):
            self._reload_if_disk_changed_locked()

        if branch_kind is not None and branch_kind not in VALID_BRANCH_KINDS:
            raise ValueError(f"Unsupported branch_kind: {branch_kind!r}")

        eligible: List[TreeNode] = []
        for n in self.nodes.values():
            if not n.is_verified or n.cv_score is None:
                continue
            if n.status in ("FAILED", "RETIRED", "DRAFT"):
                continue
            if n.branch_id in self.retired_branches:
                continue
            if branch_kind is not None and n.branch_kind != branch_kind:
                continue
            eligible.append(n)

        if not eligible:
            return []

        # Order from worst (index 0) to best (index N-1), assigning average rank on ties.
        def _worst_to_best_key(node: TreeNode) -> float:
            assert node.cv_score is not None
            return -node.cv_score if self.direction == "min" else node.cv_score

        ordered = sorted(eligible, key=_worst_to_best_key)
        total = len(ordered)
        norm_ranks: Dict[str, float] = {}
        idx = 0
        while idx < total:
            j = idx
            key_i = _worst_to_best_key(ordered[idx])
            while j + 1 < total and abs(_worst_to_best_key(ordered[j + 1]) - key_i) <= _SCORE_EPS:
                j += 1
            avg_rank_1based = ((idx + j) / 2.0) + 1.0
            norm_rank = avg_rank_1based / float(total)
            for k in range(idx, j + 1):
                norm_ranks[ordered[k].node_id] = norm_rank
            idx = j + 1

        nov_w = float(novelty_weight)
        scored: List[Tuple[Tuple[float, float, int, str], Dict[str, Any]]] = []
        for n in eligible:
            assert n.cv_score is not None
            score_rank = norm_ranks[n.node_id]
            novelty_bonus = nov_w / (1.0 + float(max(0, n.children_count)))
            incubation_bonus = 0.25 if n.status == "INCUBATING" else 0.0
            priority = score_rank + novelty_bonus + incubation_bonus
            sort_key = (
                -priority,
                n.cv_score if self.direction == "min" else -n.cv_score,
                n.children_count,
                n.node_id,
            )
            scored.append(
                (
                    sort_key,
                    {
                        "node": n,
                        "node_id": n.node_id,
                        "branch_id": n.branch_id,
                        "branch_kind": n.branch_kind,
                        "status": n.status,
                        "cv_score": n.cv_score,
                        "children_count": n.children_count,
                        "depth": n.depth,
                        "normalized_score_rank": round(score_rank, 6),
                        "novelty_bonus": round(novelty_bonus, 6),
                        "incubation_bonus": round(incubation_bonus, 6),
                        "priority": round(priority, 6),
                    },
                )
            )

        scored.sort(key=lambda item: item[0])
        return [item[1] for item in scored]

    def sample_next_parent(
        self,
        branch_kind: Optional[str] = None,
        novelty_weight: float = 0.35,
    ) -> Optional[TreeNode]:
        """Return the highest-priority stepping-stone ancestor for the next expansion."""
        ranked = self.rank_parent_candidates(branch_kind=branch_kind, novelty_weight=novelty_weight)
        if not ranked:
            return None
        return ranked[0]["node"]

    def recommend_track_allocation(
        self,
        our_lb: Optional[float],
        sota_score: Optional[float],
        slots: int = 3,
    ) -> List[Dict[str, Any]]:
        """Recommend balanced parallel slots across sota_fork, novel_paradigm, and incumbent_refine."""
        num_slots = max(1, int(slots))
        parsed_lb, _ = _parse_finite_float(our_lb)
        parsed_sota, _ = _parse_finite_float(sota_score)

        relative_gap: Optional[float] = None
        if parsed_sota is None:
            trailing_sota = False
            cycle = ("novel_paradigm", "incumbent_refine", "sota_fork")
        elif parsed_lb is None:
            trailing_sota = True
            cycle = ("sota_fork", "novel_paradigm", "incumbent_refine", "sota_fork", "novel_paradigm")
        else:
            gap = _improvement_delta(parsed_sota, parsed_lb, self.direction)
            relative_gap = max(0.0, gap / max(abs(parsed_sota), 1e-9))
            trailing_sota = gap > 1e-9
            if trailing_sota:
                cycle = ("sota_fork", "novel_paradigm", "incumbent_refine", "sota_fork", "novel_paradigm")
            else:
                cycle = ("incumbent_refine", "novel_paradigm", "sota_fork", "incumbent_refine", "novel_paradigm")

        fallback_parent = self.sample_next_parent()
        recommendations: List[Dict[str, Any]] = []
        for idx in range(num_slots):
            kind = cycle[idx % len(cycle)]
            parent = self.sample_next_parent(branch_kind=kind) or fallback_parent
            if kind == "sota_fork":
                rationale = (
                    "Trailing external SOTA: reproduce and mutate open-source SOTA architecture."
                    if trailing_sota
                    else "Cross-pollinate external SOTA ideas while defending lead."
                )
            elif kind == "novel_paradigm":
                rationale = (
                    "Trailing external SOTA: incubate a structurally distinct paradigm under protection."
                    if trailing_sota
                    else "Explore non-local stepping-stone paradigms to avoid local optima."
                )
            else:
                rationale = (
                    "Maintain controlled refinement on best incumbent without starving paradigm shifts."
                    if trailing_sota
                    else "Exploit and compound verified gains on leading incumbent."
                )
            recommendations.append(
                {
                    "slot": idx + 1,
                    "priority": idx + 1,
                    "branch_kind": kind,
                    "trailing_sota": trailing_sota,
                    "relative_gap": round(relative_gap, 6) if relative_gap is not None else None,
                    "suggested_parent_id": parent.node_id if parent is not None else None,
                    "suggested_parent_branch": parent.branch_id if parent is not None else None,
                    "rationale": rationale,
                }
            )
        return recommendations

    def snapshot(self) -> Dict[str, Any]:
        """Return a compact serializable summary of archive state and top stepping stones."""
        with _file_lock(self.lock_path):
            self._reload_if_disk_changed_locked()

        verified = self._verified_nodes()
        best_node = self._best_node_of(verified)

        all_branches = sorted({n.branch_id for n in self.nodes.values()})
        retired_list = sorted(self.retired_branches.keys())
        retired_set = set(retired_list)
        active_branches = [b for b in all_branches if b not in retired_set]

        incubating_branches: List[str] = []
        for b in active_branches:
            b_nodes = [n for n in self.nodes.values() if n.branch_id == b]
            has_incubating = any(n.status == "INCUBATING" for n in b_nodes)
            has_promoted = any(n.status == "PROMOTED" for n in b_nodes)
            if has_incubating and not has_promoted:
                incubating_branches.append(b)

        ranked = self.rank_parent_candidates()
        top_stepping_stones = [
            {
                "node_id": item["node_id"],
                "branch_id": item["branch_id"],
                "branch_kind": item["branch_kind"],
                "status": item["status"],
                "cv_score": item["cv_score"],
                "children_count": item["children_count"],
                "depth": item["depth"],
                "priority": item["priority"],
            }
            for item in ranked[:5]
        ]

        return {
            "schema": SCHEMA_TREE_ARCHIVE,
            "direction": self.direction,
            "default_incubation_budget": self.default_incubation_budget,
            "total_nodes": len(self.nodes),
            "verified_nodes": len(verified),
            "global_best": best_node.cv_score if best_node is not None else None,
            "global_best_node_id": best_node.node_id if best_node is not None else None,
            "active_branches": active_branches,
            "incubating_branches": incubating_branches,
            "retired_branches": retired_list,
            "top_stepping_stones": top_stepping_stones,
        }


# ---------------------------------------------------------------------------
# Decision #2: MLE-STAR Gap-Ablation Planner & Hypothesis Tournament
# ---------------------------------------------------------------------------


@dataclass
class ComponentAblation:
    component: str
    baseline_score: float
    variant_score: float
    impact_delta: float
    evidence: str = ""
    at_utc: str = field(default_factory=_utc_now)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> ComponentAblation:
        known = set(cls.__dataclass_fields__.keys())
        clean = {k: v for k, v in raw.items() if k in known}
        return cls(**clean)


class GapAblationPlanner:
    """MLE-STAR style component ablation gate that locks research onto the highest-impact bottleneck.

    Persisted at `<root>/.autoresearch/ablation_plan.json` with lock
    `<root>/.autoresearch/.ablation.lock`.
    """

    def __init__(
        self,
        root: Path,
        direction: str = "max",
        relative_gap_threshold: float = 0.03,
    ) -> None:
        self.root = Path(root)
        self.state_dir = self.root / ".autoresearch"
        self.plan_path = self.state_dir / "ablation_plan.json"
        self.lock_path = self.state_dir / ".ablation.lock"
        self.direction = _normalize_direction(direction)
        self.relative_gap_threshold = max(0.0, float(relative_gap_threshold))
        self.ablations: List[ComponentAblation] = []
        self.locked_bottleneck: Optional[str] = None
        self.locked_baseline_score: Optional[float] = None
        self._last_disk_sig: Optional[Tuple[int, int, int]] = None
        with _file_lock(self.lock_path):
            self._load_locked()

    def _load_locked(self) -> None:
        if not self.plan_path.is_file():
            self._last_disk_sig = None
            return
        data = json.loads(self.plan_path.read_text(encoding="utf-8"))
        self.direction = _normalize_direction(data.get("direction", self.direction))
        self.relative_gap_threshold = max(
            0.0, float(data.get("relative_gap_threshold", self.relative_gap_threshold))
        )
        self.locked_bottleneck = data.get("locked_bottleneck")
        self.locked_baseline_score = data.get("locked_baseline_score")
        self.ablations = [
            ComponentAblation.from_dict(raw) for raw in (data.get("ablations") or []) if isinstance(raw, dict)
        ]
        self._last_disk_sig = _file_signature(self.plan_path)

    def _reload_if_disk_changed_locked(self) -> None:
        current_sig = _file_signature(self.plan_path)
        if current_sig is not None and current_sig != self._last_disk_sig:
            self._load_locked()

    def _save_locked(self) -> None:
        payload = {
            "schema": SCHEMA_ABLATION_PLAN,
            "direction": self.direction,
            "relative_gap_threshold": self.relative_gap_threshold,
            "locked_bottleneck": self.locked_bottleneck,
            "locked_baseline_score": self.locked_baseline_score,
            "updated_at_utc": _utc_now(),
            "ablations": [ab.to_dict() for ab in self.ablations],
        }
        _atomic_write_json(self.plan_path, payload)
        self._last_disk_sig = _file_signature(self.plan_path)

    @staticmethod
    def _baseline_matches(a: float, b: float) -> bool:
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)

    def _rank_components_for_baseline(self, baseline_score: float) -> List[Dict[str, Any]]:
        by_comp: Dict[str, ComponentAblation] = {}
        counts: Dict[str, int] = {}
        for ab in self.ablations:
            if not self._baseline_matches(ab.baseline_score, baseline_score):
                continue
            counts[ab.component] = counts.get(ab.component, 0) + 1
            prev = by_comp.get(ab.component)
            if prev is None or ab.impact_delta > prev.impact_delta:
                by_comp[ab.component] = ab

        ranked = sorted(
            by_comp.values(),
            key=lambda item: (-item.impact_delta, item.component),
        )
        return [
            {
                "component": ab.component,
                "baseline_score": ab.baseline_score,
                "variant_score": ab.variant_score,
                "impact_delta": ab.impact_delta,
                "evidence": ab.evidence,
                "trials": counts[ab.component],
                "at_utc": ab.at_utc,
            }
            for ab in ranked
        ]

    def record_ablation(
        self,
        component: str,
        baseline_score: float,
        variant_score: float,
        evidence: str = "",
    ) -> Dict[str, Any]:
        """Record a single component ablation and update the locked bottleneck for that baseline."""
        comp = str(component).strip()
        if not comp:
            raise ValueError("component must be a non-empty string")
        base_val, base_err = _parse_finite_float(baseline_score)
        var_val, var_err = _parse_finite_float(variant_score)
        if base_err or base_val is None:
            raise ValueError(f"Invalid baseline_score: {baseline_score!r}")
        if var_err or var_val is None:
            raise ValueError(f"Invalid variant_score: {variant_score!r}")

        delta = round(_improvement_delta(var_val, base_val, self.direction), 8)
        rec = ComponentAblation(
            component=comp,
            baseline_score=base_val,
            variant_score=var_val,
            impact_delta=delta,
            evidence=str(evidence),
        )

        with _file_lock(self.lock_path):
            self._reload_if_disk_changed_locked()
            self.ablations.append(rec)
            ranked = self._rank_components_for_baseline(base_val)
            best_positive = next((item for item in ranked if item["impact_delta"] > _SCORE_EPS), None)
            self.locked_bottleneck = best_positive["component"] if best_positive is not None else None
            self.locked_baseline_score = base_val
            self._save_locked()

        return {
            "ablation": rec.to_dict(),
            "locked_bottleneck": self.locked_bottleneck,
            "ranked_components": ranked,
            "parallel_slots": 3,
        }

    def check_gap_requires_ablation(
        self,
        our_lb: Optional[float],
        sota_score: Optional[float],
        lb_top1: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Determine whether trailing SOTA requires component ablation or can lock a bottleneck."""
        with _file_lock(self.lock_path):
            self._reload_if_disk_changed_locked()

        parsed_lb, _ = _parse_finite_float(our_lb)
        parsed_sota, _ = _parse_finite_float(sota_score)
        parsed_top1, _ = _parse_finite_float(lb_top1)

        gap_vs_top1: Optional[float] = None
        rel_lag_vs_top1: Optional[float] = None
        if parsed_lb is not None and parsed_top1 is not None:
            raw_top1_gap = _improvement_delta(parsed_top1, parsed_lb, self.direction)
            gap_vs_top1 = round(raw_top1_gap, 6)
            rel_lag_vs_top1 = round(max(0.0, raw_top1_gap / max(abs(parsed_top1), 1e-9)), 6)

        if parsed_lb is None or parsed_sota is None:
            return {
                "ablation_required": False,
                "locked_bottleneck": self.locked_bottleneck,
                "recommended_components": list(DEFAULT_ABLATION_COMPONENTS),
                "ranked_components": [],
                "parallel_slots": 3,
                "our_lb": parsed_lb,
                "sota_score": parsed_sota,
                "lb_top1": parsed_top1,
                "gap": None,
                "relative_lag": None,
                "relative_gap_threshold": self.relative_gap_threshold,
                "gap_vs_top1": gap_vs_top1,
                "relative_lag_vs_top1": rel_lag_vs_top1,
                "direction": self.direction,
                "reason": "missing_our_lb_or_sota_score",
            }

        raw_gap = _improvement_delta(parsed_sota, parsed_lb, self.direction)
        relative_lag = max(0.0, raw_gap / max(abs(parsed_sota), 1e-9))
        ranked = self._rank_components_for_baseline(parsed_lb)
        best_positive = next((item for item in ranked if item["impact_delta"] > _SCORE_EPS), None)
        locked = best_positive["component"] if best_positive is not None else None

        trailing_over_threshold = relative_lag > self.relative_gap_threshold
        if trailing_over_threshold and not ranked:
            return {
                "ablation_required": True,
                "locked_bottleneck": None,
                "recommended_components": list(DEFAULT_ABLATION_COMPONENTS),
                "ranked_components": [],
                "parallel_slots": 3,
                "our_lb": parsed_lb,
                "sota_score": parsed_sota,
                "lb_top1": parsed_top1,
                "gap": round(raw_gap, 6),
                "relative_lag": round(relative_lag, 6),
                "relative_gap_threshold": self.relative_gap_threshold,
                "gap_vs_top1": gap_vs_top1,
                "relative_lag_vs_top1": rel_lag_vs_top1,
                "direction": self.direction,
                "reason": "trailing_sota_without_component_ablation",
            }

        if locked is not None:
            with _file_lock(self.lock_path):
                if self.locked_bottleneck != locked or self.locked_baseline_score != parsed_lb:
                    self.locked_bottleneck = locked
                    self.locked_baseline_score = parsed_lb
                    self._save_locked()

        tested_components = {item["component"] for item in ranked}
        remaining = [c for c in DEFAULT_ABLATION_COMPONENTS if c not in tested_components]
        return {
            "ablation_required": False,
            "locked_bottleneck": locked,
            "recommended_components": remaining if remaining else list(DEFAULT_ABLATION_COMPONENTS),
            "ranked_components": ranked,
            "parallel_slots": 3,
            "our_lb": parsed_lb,
            "sota_score": parsed_sota,
            "lb_top1": parsed_top1,
            "gap": round(raw_gap, 6),
            "relative_lag": round(relative_lag, 6),
            "relative_gap_threshold": self.relative_gap_threshold,
            "gap_vs_top1": gap_vs_top1,
            "relative_lag_vs_top1": rel_lag_vs_top1,
            "direction": self.direction,
            "reason": (
                f"bottleneck_locked:{locked}"
                if locked is not None
                else ("within_sota_gap_threshold" if not trailing_over_threshold else "ablations_logged_no_positive_bottleneck")
            ),
        }


@dataclass
class HypothesisCandidate:
    hypothesis_id: str
    title: str
    branch_kind: str
    target_component: str
    expected_gain: float
    estimated_hours: float = 1.0
    falsifiable_metric: str = ""
    novelty_hint: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HypothesisTournament:
    """Pre-screening tournament that ranks and filters research hypotheses before execution."""

    @staticmethod
    def _compute_roi_contribution(raw_roi: float) -> float:
        """Scale-safe, strictly monotonic ROI score in (-0.30, 0.30) across AUC and large-integer tasks."""
        if not math.isfinite(raw_roi) or abs(raw_roi) <= _SCORE_EPS:
            return 0.0
        sign = 1.0 if raw_roi > 0.0 else -1.0
        scaled = math.log1p(10.0 * abs(raw_roi))
        return sign * 0.30 * (scaled / (1.0 + scaled))

    @staticmethod
    def score_candidate(
        candidate: HypothesisCandidate,
        *,
        locked_bottleneck: Optional[str] = None,
        refuted_keywords: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """Score a single hypothesis candidate with an explicit factor breakdown."""
        bottleneck_alignment = (
            0.35
            if locked_bottleneck
            and candidate.target_component.strip().lower() == locked_bottleneck.strip().lower()
            else 0.0
        )

        hours_val, _ = _parse_finite_float(candidate.estimated_hours)
        eff_hours = max(0.1, hours_val if hours_val is not None else 1.0)
        gain_val, _ = _parse_finite_float(candidate.expected_gain)
        eff_gain = gain_val if gain_val is not None else 0.0
        raw_roi = eff_gain / eff_hours
        roi_score = HypothesisTournament._compute_roi_contribution(raw_roi)

        nov_val, _ = _parse_finite_float(candidate.novelty_hint)
        clamped_novelty = min(1.0, max(0.0, nov_val if nov_val is not None else 0.5))
        novelty_score = 0.25 * clamped_novelty

        falsifiability_bonus = 0.15 if str(candidate.falsifiable_metric or "").strip() else 0.0
        structural_shift_bonus = (
            0.15 if candidate.branch_kind in ("sota_fork", "novel_paradigm") else 0.0
        )

        matched_refuted = [
            str(kw)
            for kw in refuted_keywords
            if str(kw).strip() and _keyword_overlaps_title(candidate.title, str(kw))
        ]
        refuted_penalty = -0.50 if matched_refuted else 0.0

        total_score = (
            bottleneck_alignment
            + roi_score
            + novelty_score
            + falsifiability_bonus
            + structural_shift_bonus
            + refuted_penalty
        )

        return {
            "hypothesis_id": candidate.hypothesis_id,
            "title": candidate.title,
            "branch_kind": candidate.branch_kind,
            "target_component": candidate.target_component,
            "expected_gain": eff_gain,
            "estimated_hours": eff_hours,
            "falsifiable_metric": candidate.falsifiable_metric,
            "novelty_hint": clamped_novelty,
            "raw_roi": round(raw_roi, 6),
            "score": round(total_score, 6),
            "matched_refuted_keywords": matched_refuted,
            "breakdown": {
                "bottleneck_alignment": round(bottleneck_alignment, 6),
                "roi": round(roi_score, 6),
                "novelty": round(novelty_score, 6),
                "falsifiability": round(falsifiability_bonus, 6),
                "structural_shift": round(structural_shift_bonus, 6),
                "refuted_penalty": round(refuted_penalty, 6),
            },
        }

    @staticmethod
    def rank_and_filter(
        candidates: List[HypothesisCandidate],
        *,
        locked_bottleneck: Optional[str] = None,
        refuted_keywords: Sequence[str] = (),
        min_score_threshold: float = 0.25,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """Score, rank, and filter hypotheses into admitted (up to top_k) and rejected lists."""
        limit = max(0, int(top_k))
        threshold = float(min_score_threshold)

        scored = [
            HypothesisTournament.score_candidate(
                cand,
                locked_bottleneck=locked_bottleneck,
                refuted_keywords=refuted_keywords,
            )
            for cand in candidates
        ]
        scored.sort(
            key=lambda item: (
                -item["score"],
                -item["raw_roi"],
                -item["novelty_hint"],
                item["hypothesis_id"],
            )
        )

        admitted: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        for item in scored:
            row = dict(item)
            if row["score"] < threshold:
                row["admitted"] = False
                row["rejection_reason"] = (
                    "refuted_keyword_conflict_below_threshold"
                    if row["matched_refuted_keywords"]
                    else "below_score_threshold"
                )
                rejected.append(row)
            elif len(admitted) < limit:
                row["admitted"] = True
                row["rejection_reason"] = None
                admitted.append(row)
            else:
                row["admitted"] = False
                row["rejection_reason"] = "exceeded_top_k"
                rejected.append(row)

        return {
            "admitted": admitted,
            "rejected": rejected,
            "locked_bottleneck": locked_bottleneck,
        }


__all__ = [
    "ComponentAblation",
    "DEFAULT_ABLATION_COMPONENTS",
    "EvolutionaryTreeArchive",
    "GapAblationPlanner",
    "HypothesisCandidate",
    "HypothesisTournament",
    "SCHEMA_ABLATION_PLAN",
    "SCHEMA_TREE_ARCHIVE",
    "TreeNode",
    "VALID_ACTIONS",
    "VALID_BRANCH_KINDS",
    "VALID_NODE_STATUSES",
]
