"""Event-Driven Recursive Self-Improvement (RSI) Loop Daemon & Evolutionary Archive (v0.7.0).

Pure Python standard-library engine that decouples:
  - Deterministic Executor & Full-CV Verifier (0-second inter-wave latency, multi-slot concurrency)
  - MAP-Elites / UCB Multi-Lineage Archive with:
      * Dynamic promotion of winning Scientist proposals into persistent executable lineages (P0-1)
      * Per-(lineage, parent_frontier) trial retirement + global zero-gain pivot escalation (P0-2)
      * Unified completion write-through to `.autoresearch/events.jsonl` when present (P0-3)
      * Strict Local-CV vs Online-LB separation for Dual-Track Open-Source SOTA Fork (P0-4)
      * Immutable signal history + honest delivery accounting outside scheduling lock (P1-1)
      * Cross-process file locking + `sota_override.json` inbox + durable in-flight proposals (P1-2)
      * Explicit `depends_on` lineage/proposal gate (S0 reproduction before S1..S3 mutations, P1-3)
      * Scale-invariant UCB reward + immutable launch-time parent score tracking (P1-4)
      * Persistent monotonic wave numbering + crash-safe score validation + bounded memory (P1-5/P1-7)
      * First-principles RSI Velocity telemetry (`distinct_hypotheses/h`, `real_improvement_rate`, `winner_inheritance_lag_s`)

Zero external dependencies. Drop-in reusable across any ML / algorithmic competition via a JSON spec.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]


SCHEMA_ARCHIVE = "autoresearch-rsi-archive-v2"
SCHEMA_CV_REC = "autoresearch-cv-record-v2"
SCHEMA_STATUS = "autoresearch-rsi-daemon-status-v2"
SCHEMA_SIGNAL = "autoresearch-rsi-scientist-signal-v2"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _is_better(candidate: float, incumbent: Optional[float], direction: str) -> bool:
    if incumbent is None:
        return True
    if direction == "min":
        return candidate < incumbent - 1e-12
    return candidate > incumbent + 1e-12


def _improvement_delta(candidate: float, incumbent: Optional[float], direction: str) -> float:
    """Positive number means strict improvement over incumbent regardless of min/max direction."""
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


@dataclass
class LineageSpec:
    lineage_id: str
    family: str
    command: List[str]
    description: str = ""
    timeout_seconds: int = 1800
    priority_bonus: float = 0.0
    env: Dict[str, str] = field(default_factory=dict)
    track: str = "native"  # native | sota_fork
    stochastic: bool = True  # False = deterministic one-shot; requires mutation instead of verbatim replay
    depends_on: List[str] = field(default_factory=list)  # Prerequisite lineage IDs (e.g. S0 before S1..S3)
    branch_kind: str = "incumbent_refine"  # sota_fork | novel_paradigm | incumbent_refine | ablation
    incubation_budget: int = 4


@dataclass
class LineageState:
    lineage_id: str
    family: str
    description: str = ""
    track: str = "native"  # native | sota_fork
    pulls: int = 0
    wins: int = 0
    total_gain: float = 0.0
    consecutive_zero_gain: int = 0
    zero_streak_on_parent: int = 0
    consecutive_failures: int = 0
    cooldown_until_wave: int = 0
    retired_at_best_score: Optional[float] = None
    last_wave_id: Optional[str] = None
    last_score: Optional[float] = None
    best_score: Optional[float] = None
    last_seed: int = 0
    status: str = "ACTIVE"  # ACTIVE | INCUBATING | COOLDOWN | ERROR_COOLDOWN | RETIRED_FOR_PARENT | BLOCKED_DEPS
    # Persisted executable spec for dynamically promoted Scientist winners (P0-1)
    command: List[str] = field(default_factory=list)
    timeout_seconds: int = 1800
    env: Dict[str, str] = field(default_factory=dict)
    stochastic: bool = True
    depends_on: List[str] = field(default_factory=list)
    promoted_from_proposal: Optional[str] = None
    branch_kind: str = "incumbent_refine"
    incubation_budget: int = 4


@dataclass
class ScientistProposal:
    proposal_id: str
    lineage_id: str
    family: str
    hypothesis: str
    command: List[str]
    timeout_seconds: int = 1800
    created_at_utc: str = field(default_factory=_utc_now)
    env: Dict[str, str] = field(default_factory=dict)
    track: str = "native"  # native | sota_fork
    stochastic: bool = True
    depends_on: List[str] = field(default_factory=list)
    branch_kind: str = "incumbent_refine"
    incubation_budget: int = 4


class EvolutionaryArchive:
    """MAP-Elites / UCB multi-lineage archive with per-parent retirement & strict CV/LB separation."""

    def __init__(
        self,
        state_dir: Path,
        *,
        project_name: str = "project",
        direction: str = "min",
        ucb_c: float = 1.15,
        zero_gain_strike_limit: int = 2,
        cooldown_waves: int = 3,
        max_zero_gain_per_parent: int = 6,
        global_zero_gain_pivot_limit: int = 8,
        ucb_gain_scale: Optional[float] = None,
        initial_best_score: Optional[float] = None,
        initial_online_lb: Optional[float] = None,
    ) -> None:
        if direction not in ("min", "max"):
            raise ValueError(f"Unsupported direction: {direction}")
        self.state_dir = Path(state_dir)
        self.archive_path = self.state_dir / "archive.json"
        self.cv_ledger_path = self.state_dir / "cv_ledger.jsonl"
        self.lock_path = self.state_dir / ".state.lock"
        self.project_name = project_name
        self.direction = direction
        self.ucb_c = float(ucb_c)
        self.zero_gain_strike_limit = max(1, int(zero_gain_strike_limit))
        self.cooldown_waves = max(1, int(cooldown_waves))
        self.max_zero_gain_per_parent = max(0, int(max_zero_gain_per_parent))
        self.global_zero_gain_pivot_limit = max(1, int(global_zero_gain_pivot_limit))
        self.ucb_gain_scale = float(ucb_gain_scale) if ucb_gain_scale is not None else None
        self.total_waves = 0
        self.next_wave_seq = 0
        self.total_full_cv = 0
        self.total_kept = 0
        self.global_zero_gain_waves = 0
        self.best_score: Optional[float] = initial_best_score  # Local Full-CV best
        self.best_online_lb: Optional[float] = initial_online_lb  # Online Public LB best (strictly separated!)
        self.best_wave_id: Optional[str] = None
        self.best_artifact: Optional[str] = None
        self.open_source_sota: Optional[Dict[str, Any]] = None
        self.sota_s0_verified_local_cv: Optional[float] = None
        self.track_stats: Dict[str, Dict[str, Any]] = {
            "native": {"waves": 0, "wins": 0, "best_score": None},
            "sota_fork": {"waves": 0, "wins": 0, "best_score": None},
        }
        self.lineages: Dict[str, LineageState] = {}
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        if not self.archive_path.is_file():
            return
        data = json.loads(self.archive_path.read_text(encoding="utf-8"))
        self.project_name = data.get("project_name", self.project_name)
        self.direction = data.get("direction", self.direction)
        self.ucb_c = float(data.get("ucb_c", self.ucb_c))
        self.zero_gain_strike_limit = int(data.get("zero_gain_strike_limit", self.zero_gain_strike_limit))
        self.cooldown_waves = int(data.get("cooldown_waves", self.cooldown_waves))
        self.max_zero_gain_per_parent = int(data.get("max_zero_gain_per_parent", self.max_zero_gain_per_parent))
        self.global_zero_gain_pivot_limit = int(
            data.get("global_zero_gain_pivot_limit", self.global_zero_gain_pivot_limit)
        )
        if data.get("ucb_gain_scale") is not None:
            self.ucb_gain_scale = float(data["ucb_gain_scale"])
        self.total_waves = int(data.get("total_waves", 0))
        self.next_wave_seq = max(int(data.get("next_wave_seq", 0)), self.total_waves)
        self.total_full_cv = int(data.get("total_full_cv", 0))
        self.total_kept = int(data.get("total_kept", 0))
        self.global_zero_gain_waves = int(data.get("global_zero_gain_waves", 0))
        self.best_score = data.get("best_score", self.best_score)
        self.best_online_lb = data.get("best_online_lb", self.best_online_lb)
        self.best_wave_id = data.get("best_wave_id")
        self.best_artifact = data.get("best_artifact")
        self.sota_s0_verified_local_cv = data.get("sota_s0_verified_local_cv")
        if isinstance(data.get("open_source_sota"), dict):
            self.open_source_sota = dict(data["open_source_sota"])
        if isinstance(data.get("track_stats"), dict):
            for tk in ("native", "sota_fork"):
                if isinstance(data["track_stats"].get(tk), dict):
                    self.track_stats[tk].update(data["track_stats"][tk])
        known_fields = set(LineageState.__dataclass_fields__.keys())
        for lid, raw in (data.get("lineages") or {}).items():
            clean = {k: v for k, v in raw.items() if k in known_fields}
            clean.setdefault("track", "native")
            clean.setdefault("zero_streak_on_parent", clean.get("consecutive_zero_gain", 0))
            clean.setdefault("branch_kind", "sota_fork" if clean["track"] == "sota_fork" else "incumbent_refine")
            clean.setdefault("incubation_budget", 4)
            self.lineages[lid] = LineageState(**clean)

    def _unretire_all_for_new_parent(self) -> None:
        """Parent frontier changed -> previously exhausted operators deserve fresh trials on the new parent."""
        self.global_zero_gain_waves = 0
        for st in self.lineages.values():
            st.zero_streak_on_parent = 0
            st.retired_at_best_score = None
            if st.status in ("RETIRED_FOR_PARENT", "COOLDOWN"):
                st.cooldown_until_wave = 0
                st.status = "ACTIVE"

    def allocate_wave_number(self) -> int:
        self.next_wave_seq = max(self.next_wave_seq, self.total_waves) + 1
        self.save()
        return self.next_wave_seq

    def set_open_source_sota(
        self,
        score: float,
        *,
        label: str = "open_source_sota",
        source_url: str = "",
        min_gap: float = 1e-6,
        mutation_variants: int = 3,
    ) -> Dict[str, Any]:
        self.open_source_sota = {
            "score": float(score),
            "label": str(label),
            "source_url": str(source_url),
            "min_gap": float(min_gap),
            "mutation_variants": max(2, int(mutation_variants)),
            "updated_at_utc": _utc_now(),
        }
        self.save()
        return self.sota_dual_track_status()

    def sync_online_lb(self, online_lb: Optional[float]) -> bool:
        """Update verified public leaderboard best (strictly separated from local CV)."""
        if online_lb is None:
            return False
        num, err = _parse_finite_float(online_lb)
        if err or num is None:
            return False
        if _is_better(num, self.best_online_lb, self.direction):
            self.best_online_lb = num
            self.save()
            return True
        return False

    def _deps_satisfied(self, depends_on: List[str]) -> Tuple[bool, List[str]]:
        """Check whether all prerequisite lineages have at least one verified, healthy Full-CV wave (P1-3)."""
        unmet: List[str] = []
        for dep_id in depends_on:
            dep_st = self.lineages.get(dep_id)
            if dep_st is None or dep_st.pulls <= 0 or dep_st.last_score is None or dep_st.consecutive_failures > 0:
                unmet.append(dep_id)
        return (len(unmet) == 0), unmet

    def _blocked_sota_dependencies(self) -> Dict[str, List[str]]:
        blocked: Dict[str, List[str]] = {}
        for lid, st in sorted(self.lineages.items()):
            if st.track == "sota_fork" and st.depends_on:
                ok, unmet = self._deps_satisfied(st.depends_on)
                if not ok:
                    blocked[lid] = unmet
        return blocked

    def sota_dual_track_status(self) -> Dict[str, Any]:
        """Compare public Open-Source SOTA strictly against verified Online LB (P0-4: never local CV!)."""
        blocked_deps = self._blocked_sota_dependencies()
        if not self.open_source_sota or self.open_source_sota.get("score") is None:
            return {
                "configured": False,
                "dual_track_active": False,
                "mode": "NATIVE_ONLY",
                "sota_score": None,
                "our_online_lb": self.best_online_lb,
                "our_local_cv": self.best_score,
                "sota_s0_verified_local_cv": self.sota_s0_verified_local_cv,
                "gap": 0.0,
                "mutation_variants": 0,
                "sota_waves": self.track_stats["sota_fork"]["waves"],
                "native_waves": self.track_stats["native"]["waves"],
                "sota_best": self.track_stats["sota_fork"]["best_score"],
                "native_best": self.track_stats["native"]["best_score"],
                "blocked_sota_lineages": blocked_deps,
            }
        sota_score = float(self.open_source_sota["score"])
        min_gap = float(self.open_source_sota.get("min_gap", 1e-6))
        m_vars = max(2, int(self.open_source_sota.get("mutation_variants", 3)))
        if self.best_online_lb is None:
            # Unknown online LB -> NEVER declare LEADING_SOTA based on local CV alone!
            behind = True
            gap = 0.0
            mode = "DUAL_TRACK_SOTA_FORK_UNVERIFIED_LB"
        else:
            gap = _improvement_delta(sota_score, self.best_online_lb, self.direction)
            behind = gap > min_gap
            mode = "DUAL_TRACK_SOTA_FORK" if behind else "LEADING_SOTA"
        return {
            "configured": True,
            "dual_track_active": behind,
            "mode": mode,
            "sota_score": sota_score,
            "sota_label": self.open_source_sota.get("label", "open_source_sota"),
            "source_url": self.open_source_sota.get("source_url", ""),
            "our_online_lb": self.best_online_lb,
            "our_local_cv": self.best_score,
            "sota_s0_verified_local_cv": self.sota_s0_verified_local_cv,
            "gap": round(gap, 6),
            "mutation_variants": m_vars,
            "sota_waves": self.track_stats["sota_fork"]["waves"],
            "native_waves": self.track_stats["native"]["waves"],
            "sota_best": self.track_stats["sota_fork"]["best_score"],
            "native_best": self.track_stats["native"]["best_score"],
            "blocked_sota_lineages": blocked_deps,
            "recommended_action": (
                f"Online LB ({self.best_online_lb}) trails public SOTA ({sota_score}); fork Track S (S0 repro + S1..S{m_vars}) in parallel with Track N."
                if behind else "Verified online LB leads or matches public SOTA; continue full-saturation RSI."
            ),
        }

    def register_lineages(self, specs: List[LineageSpec]) -> None:
        for sp in specs:
            eff_kind = sp.branch_kind or ("sota_fork" if sp.track == "sota_fork" else "incumbent_refine")
            if sp.lineage_id not in self.lineages:
                self.lineages[sp.lineage_id] = LineageState(
                    lineage_id=sp.lineage_id,
                    family=sp.family,
                    description=sp.description,
                    track=sp.track,
                    command=list(sp.command),
                    timeout_seconds=sp.timeout_seconds,
                    env=dict(sp.env),
                    stochastic=sp.stochastic,
                    depends_on=list(sp.depends_on),
                    branch_kind=eff_kind,
                    incubation_budget=max(1, int(sp.incubation_budget)),
                )
            else:
                st = self.lineages[sp.lineage_id]
                st.family = sp.family
                st.track = sp.track
                st.stochastic = sp.stochastic
                st.depends_on = list(sp.depends_on)
                st.branch_kind = eff_kind
                st.incubation_budget = max(1, int(sp.incubation_budget))
                if sp.description:
                    st.description = sp.description
                if sp.command and not st.command:
                    st.command = list(sp.command)
                    st.timeout_seconds = sp.timeout_seconds
                    st.env = dict(sp.env)

    def promoted_lineage_specs(self) -> List[LineageSpec]:
        """Restore dynamically promoted Scientist winning lineages across restarts (P0-1)."""
        out: List[LineageSpec] = []
        for st in self.lineages.values():
            if st.promoted_from_proposal and st.command and st.stochastic:
                out.append(
                    LineageSpec(
                        lineage_id=st.lineage_id,
                        family=st.family,
                        command=list(st.command),
                        description=st.description,
                        timeout_seconds=st.timeout_seconds,
                        priority_bonus=0.25,
                        env=dict(st.env),
                        track=st.track,
                        stochastic=st.stochastic,
                        depends_on=list(st.depends_on),
                        branch_kind=st.branch_kind,
                        incubation_budget=st.incubation_budget,
                    )
                )
        return out

    def sync_external_best(
        self,
        external_score: Optional[float],
        *,
        artifact: Optional[str] = None,
        online_lb: Optional[float] = None,
    ) -> bool:
        """Absorb a strictly better frontier produced by peer bots; un-retires operators for the new parent."""
        changed = False
        if online_lb is not None:
            if self.sync_online_lb(online_lb):
                changed = True
        if external_score is not None:
            num, err = _parse_finite_float(external_score)
            if not err and num is not None and _is_better(num, self.best_score, self.direction):
                self.best_score = num
                self.best_wave_id = f"peer-sync-{int(time.time())}"
                if artifact:
                    self.best_artifact = artifact
                self._unretire_all_for_new_parent()
                self.save()
                changed = True
        return changed

    def _effective_gain_scale(self) -> float:
        if self.ucb_gain_scale is not None and self.ucb_gain_scale > 0:
            return self.ucb_gain_scale
        if self.best_score is not None and abs(self.best_score) > 10.0:
            return max(1.0, abs(self.best_score) * 1e-4)  # e.g., ~12.3 for 123k instructions
        return 0.01  # e.g., 1% AUC / accuracy scale

    def ucb_score(self, st: LineageState, priority_bonus: float = 0.0) -> float:
        if st.pulls == 0:
            return 1e6 + priority_bonus
        win_rate = st.wins / float(st.pulls)
        scale = self._effective_gain_scale()
        avg_norm_gain = (max(0.0, st.total_gain) / float(st.pulls)) / scale
        gain_bonus = math.log1p(avg_norm_gain) * 0.25
        explore = self.ucb_c * math.sqrt(math.log(max(2, self.total_waves + 1)) / float(st.pulls))
        incubation_bonus = 0.20 if st.status == "INCUBATING" else 0.0
        fail_penalty = 0.35 * st.consecutive_failures
        return win_rate + gain_bonus + explore + priority_bonus + incubation_bonus - fail_penalty

    def select_next_lineage(
        self,
        specs: List[LineageSpec],
        *,
        exclude_ids: Optional[set] = None,
        prefer_track: Optional[str] = None,
    ) -> Tuple[Optional[LineageSpec], bool, bool]:
        """Select highest-UCB eligible lineage.

        Returns `(spec_or_none, all_were_in_cooldown, all_retired_for_parent)`:
          - If a lineage exhausted `max_zero_gain_per_parent` on the current parent frontier, it is
            marked `RETIRED_FOR_PARENT` and NOT re-run until the parent improves (P0-2).
          - If ALL candidate lineages are `RETIRED_FOR_PARENT`, returns `(None, True, True)` so the
            daemon immediately signals `PIVOT_REQUIRED` instead of burning 666 dead waves!
        """
        if not specs:
            raise ValueError("No lineages configured")
        self.register_lineages(specs)
        excl = exclude_ids or set()
        base_pool = [sp for sp in specs if sp.lineage_id not in excl] or list(specs)

        def _evaluate_pool(cand_pool: List[LineageSpec]) -> Tuple[List[Tuple[float, LineageSpec]], List[LineageSpec]]:
            next_wave_idx = self.total_waves + 1
            elig: List[Tuple[float, LineageSpec]] = []
            non_ret: List[LineageSpec] = []
            for sp in cand_pool:
                st = self.lineages[sp.lineage_id]
                if sp.depends_on:
                    deps_ok, _ = self._deps_satisfied(sp.depends_on)
                    if not deps_ok:
                        st.status = "BLOCKED_DEPS"
                        continue
                if st.status == "RETIRED_FOR_PARENT":
                    continue
                non_ret.append(sp)
                if st.cooldown_until_wave >= next_wave_idx:
                    st.status = "ERROR_COOLDOWN" if st.consecutive_failures > 0 else "COOLDOWN"
                    continue
                if st.status != "INCUBATING":
                    st.status = "ACTIVE"
                elig.append((self.ucb_score(st, sp.priority_bonus), sp))
            return elig, non_ret

        eligible: List[Tuple[float, LineageSpec]] = []
        non_retired: List[LineageSpec] = []
        if prefer_track:
            track_pool = [sp for sp in base_pool if sp.track == prefer_track]
            if track_pool:
                eligible, non_retired = _evaluate_pool(track_pool)
        if not eligible and not non_retired:
            # Fallback to full non-excluded pool when preferred track is waiting on S0 deps or retired
            eligible, non_retired = _evaluate_pool(base_pool)

        if eligible:
            eligible.sort(key=lambda pair: (-pair[0], pair[1].lineage_id))
            return eligible[0][1], False, False

        if not non_retired:
            # Every runnable lineage is genuinely exhausted (or blocked on unmet deps) -> require pivot!
            return None, True, True

        # Non-retired lineages are only in short cooldown -> lift cooldown on best non-retired & signal pivot
        ranked = sorted(
            non_retired,
            key=lambda sp: (
                self.lineages[sp.lineage_id].consecutive_failures,
                -self.ucb_score(self.lineages[sp.lineage_id], sp.priority_bonus),
                sp.lineage_id,
            ),
        )
        chosen = ranked[0]
        self.lineages[chosen.lineage_id].cooldown_until_wave = 0
        self.lineages[chosen.lineage_id].status = "ACTIVE"
        return chosen, True, False

    def record_outcome(
        self,
        *,
        wave_id: str,
        lineage_id: str,
        family: str,
        candidate_score: Optional[float],
        is_full_cv: bool,
        verified: bool,
        elapsed_s: float,
        seed: int,
        launch_parent_score: Optional[float] = None,
        artifact_path: Optional[str] = None,
        improved_items: Optional[List[str]] = None,
        worker_host: str = "local",
        error: Optional[str] = None,
        notes: str = "",
        source: str = "ucb_lineage",
        track: str = "native",
        proposal_spec: Optional[ScientistProposal] = None,
    ) -> Dict[str, Any]:
        self.total_waves += 1
        tk = "sota_fork" if track == "sota_fork" else "native"
        st = self.lineages.setdefault(
            lineage_id,
            LineageState(
                lineage_id=lineage_id,
                family=family,
                track=tk,
                branch_kind=(
                    proposal_spec.branch_kind
                    if proposal_spec is not None and proposal_spec.branch_kind
                    else ("sota_fork" if tk == "sota_fork" else "incumbent_refine")
                ),
                incubation_budget=(
                    max(1, int(proposal_spec.incubation_budget))
                    if proposal_spec is not None
                    else 4
                ),
            ),
        )
        st.track = tk
        if proposal_spec is not None:
            st.branch_kind = proposal_spec.branch_kind or st.branch_kind
            st.incubation_budget = max(1, int(proposal_spec.incubation_budget))
        st.pulls += 1
        st.last_wave_id = wave_id
        st.last_seed = seed

        parent_at_start = launch_parent_score if launch_parent_score is not None else self.best_score
        global_before = self.best_score
        lineage_best_before = st.best_score
        kept = False
        incubating = False
        gain_vs_global = 0.0
        gain_vs_parent = 0.0
        promoted_lineage = False

        parsed_score, score_err = _parse_finite_float(candidate_score)
        eff_err = error or score_err
        is_valid_full_cv = (not eff_err) and bool(verified) and bool(is_full_cv) and (parsed_score is not None)

        if not is_valid_full_cv:
            st.consecutive_failures += 1
            st.consecutive_zero_gain += 1
            st.zero_streak_on_parent += 1
            self.global_zero_gain_waves += 1
            if st.consecutive_failures >= 2:
                st.cooldown_until_wave = self.total_waves + self.cooldown_waves + 1
                st.status = "ERROR_COOLDOWN"
        else:
            assert parsed_score is not None
            self.total_full_cv += 1
            self.track_stats[tk]["waves"] += 1
            st.consecutive_failures = 0
            st.last_score = parsed_score
            if st.best_score is None or _is_better(parsed_score, st.best_score, self.direction):
                st.best_score = parsed_score
            if self.track_stats[tk]["best_score"] is None or _is_better(
                parsed_score, self.track_stats[tk]["best_score"], self.direction
            ):
                self.track_stats[tk]["best_score"] = parsed_score
            if tk == "sota_fork" and (
                self.sota_s0_verified_local_cv is None
                or _is_better(parsed_score, self.sota_s0_verified_local_cv, self.direction)
            ):
                self.sota_s0_verified_local_cv = parsed_score

            gain_vs_parent = _improvement_delta(parsed_score, parent_at_start, self.direction)
            if _is_better(parsed_score, global_before, self.direction):
                gain_vs_global = _improvement_delta(parsed_score, global_before, self.direction)
                kept = True
                self.total_kept += 1
                self.track_stats[tk]["wins"] += 1
                self.best_score = parsed_score
                self.best_wave_id = wave_id
                if artifact_path:
                    self.best_artifact = artifact_path
                st.wins += 1
                st.total_gain = round(st.total_gain + max(0.0, gain_vs_parent or gain_vs_global), 6)
                st.consecutive_zero_gain = 0
                # P0-1: Persist winning Scientist proposal's executable command so UCB can inherit/re-explore it
                if proposal_spec is not None:
                    st.command = list(proposal_spec.command)
                    st.timeout_seconds = proposal_spec.timeout_seconds
                    st.env = dict(proposal_spec.env)
                    st.stochastic = proposal_spec.stochastic
                    st.description = proposal_spec.hypothesis[:200] or st.description
                    st.promoted_from_proposal = proposal_spec.proposal_id
                    promoted_lineage = True
                # Parent frontier improved -> un-retire all lineages for the new parent!
                self._unretire_all_for_new_parent()
            else:
                # v0.8.0 Stepping-Stone Incubation Protection for novel_paradigm & sota_fork lineages:
                # If a nascent structural branch improves its OWN lineage_best within its incubation budget,
                # preserve it as INCUBATING rather than cooling it down or retiring it against an older incumbent!
                improved_own_branch = (
                    lineage_best_before is None
                    or _is_better(parsed_score, lineage_best_before, self.direction)
                )
                in_incubation_window = (
                    st.branch_kind in ("novel_paradigm", "sota_fork")
                    and st.pulls <= max(1, int(st.incubation_budget))
                )
                if in_incubation_window and improved_own_branch:
                    incubating = True
                    st.status = "INCUBATING"
                    st.consecutive_zero_gain = 0
                    st.cooldown_until_wave = 0
                    # Promote incubating scientist proposal so subsequent waves can iterate on it
                    if proposal_spec is not None and proposal_spec.stochastic:
                        st.command = list(proposal_spec.command)
                        st.timeout_seconds = proposal_spec.timeout_seconds
                        st.env = dict(proposal_spec.env)
                        st.stochastic = proposal_spec.stochastic
                        st.description = proposal_spec.hypothesis[:200] or st.description
                        st.promoted_from_proposal = proposal_spec.proposal_id
                        promoted_lineage = True
                else:
                    st.consecutive_zero_gain += 1
                    st.zero_streak_on_parent += 1
                    self.global_zero_gain_waves += 1
                    if self.max_zero_gain_per_parent > 0 and st.zero_streak_on_parent >= self.max_zero_gain_per_parent:
                        st.status = "RETIRED_FOR_PARENT"
                        st.retired_at_best_score = self.best_score
                    elif st.consecutive_zero_gain >= self.zero_gain_strike_limit:
                        st.cooldown_until_wave = self.total_waves + self.cooldown_waves
                        st.status = "COOLDOWN"

        rec = {
            "schema": SCHEMA_CV_REC,
            "wave_id": wave_id,
            "lineage_id": lineage_id,
            "family": family,
            "track": tk,
            "source": source,
            "at_utc": _utc_now(),
            "elapsed_s": round(elapsed_s, 2),
            "seed": seed,
            "direction": self.direction,
            "parent_score": parent_at_start,
            "global_best_before": global_before,
            "candidate_score": parsed_score,
            "gain": round(gain_vs_global, 6),
            "gain_vs_parent": round(gain_vs_parent, 6),
            "is_full_cv": bool(is_full_cv),
            "verified": bool(verified),
            "kept": kept,
            "incubating": incubating,
            "branch_kind": st.branch_kind,
            "promoted_lineage": promoted_lineage,
            "improved_items": list(improved_items or []),
            "artifact_path": artifact_path,
            "worker_host": worker_host,
            "error": eff_err,
            "notes": notes,
        }
        _append_jsonl(self.cv_ledger_path, rec)
        self.save()
        return rec

    def snapshot(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA_ARCHIVE,
            "project_name": self.project_name,
            "updated_at_utc": _utc_now(),
            "direction": self.direction,
            "ucb_c": self.ucb_c,
            "zero_gain_strike_limit": self.zero_gain_strike_limit,
            "cooldown_waves": self.cooldown_waves,
            "max_zero_gain_per_parent": self.max_zero_gain_per_parent,
            "global_zero_gain_pivot_limit": self.global_zero_gain_pivot_limit,
            "ucb_gain_scale": self.ucb_gain_scale,
            "total_waves": self.total_waves,
            "next_wave_seq": self.next_wave_seq,
            "total_full_cv": self.total_full_cv,
            "total_kept": self.total_kept,
            "global_zero_gain_waves": self.global_zero_gain_waves,
            "kept_rate_pct": round(100.0 * self.total_kept / max(1, self.total_full_cv), 1) if self.total_full_cv else 0.0,
            "best_score": self.best_score,
            "best_online_lb": self.best_online_lb,
            "best_wave_id": self.best_wave_id,
            "best_artifact": self.best_artifact,
            "open_source_sota": self.open_source_sota,
            "sota_s0_verified_local_cv": self.sota_s0_verified_local_cv,
            "track_stats": self.track_stats,
            "sota_dual_track": self.sota_dual_track_status(),
            "lineages": {lid: asdict(st) for lid, st in sorted(self.lineages.items())},
        }

    def save(self) -> None:
        _atomic_write_json(self.archive_path, self.snapshot())


class EventDrivenRSIDaemon:
    """0-second completion-driven experiment daemon with durable proposal queue, SOTA Fork & unified ledger bridge."""

    def __init__(
        self,
        root: Path,
        config: Dict[str, Any],
        *,
        on_scientist_signal: Optional[Callable[[Dict[str, Any]], Tuple[bool, str]]] = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.state_dir = self.root / ".rsi_daemon"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.lock_path = self.state_dir / ".state.lock"
        self.queue_path = self.state_dir / "scientist_queue.json"
        self.inflight_path = self.state_dir / "inflight_proposals.json"
        self.sota_override_path = self.state_dir / "sota_override.json"
        self.status_path = self.state_dir / "rsi_daemon_status.json"
        self.signal_path = self.state_dir / "NEXT_SCIENTIST_SIGNAL.json"
        self.signals_log_path = self.state_dir / "signals.jsonl"
        self.on_scientist_signal = on_scientist_signal
        self._lock = threading.Lock()

        with _file_lock(self.lock_path):
            self.archive = EvolutionaryArchive(
                self.state_dir,
                project_name=str(config.get("project_name", self.root.name)),
                direction=str(config.get("direction", "min")),
                ucb_c=float(config.get("ucb_c", 1.15)),
                zero_gain_strike_limit=int(config.get("zero_gain_strike_limit", 2)),
                cooldown_waves=int(config.get("cooldown_waves", 3)),
                max_zero_gain_per_parent=int(config.get("max_zero_gain_per_parent", 6)),
                global_zero_gain_pivot_limit=int(config.get("global_zero_gain_pivot_limit", 8)),
                ucb_gain_scale=config.get("ucb_gain_scale"),
                initial_best_score=config.get("initial_best_score"),
                initial_online_lb=config.get("initial_online_lb"),
            )
            sota_cfg = config.get("open_source_sota")
            if isinstance(sota_cfg, dict) and sota_cfg.get("score") is not None and self.archive.open_source_sota is None:
                self.archive.set_open_source_sota(
                    float(sota_cfg["score"]),
                    label=str(sota_cfg.get("label", "open_source_sota")),
                    source_url=str(sota_cfg.get("source_url", "")),
                    min_gap=float(sota_cfg.get("min_gap", 1e-6)),
                    mutation_variants=int(sota_cfg.get("mutation_variants", 3)),
                )
            self.lineages = [
                LineageSpec(
                    lineage_id=item["lineage_id"],
                    family=item.get("family", item["lineage_id"]),
                    command=list(item["command"]),
                    description=item.get("description", ""),
                    timeout_seconds=int(item.get("timeout_seconds", 1800)),
                    priority_bonus=float(item.get("priority_bonus", 0.0)),
                    env=dict(item.get("env") or {}),
                    track=str(item.get("track", "native")),
                    stochastic=bool(item.get("stochastic", True)),
                    depends_on=list(item.get("depends_on") or []),
                    branch_kind=str(item.get("branch_kind") or ("sota_fork" if item.get("track") == "sota_fork" else "incumbent_refine")),
                    incubation_budget=int(item.get("incubation_budget", 4)),
                )
                for item in (config.get("lineages") or [])
            ]
            for item in (config.get("sota_fork_lineages") or []):
                self.lineages.append(
                    LineageSpec(
                        lineage_id=item["lineage_id"],
                        family=item.get("family", "sota_fork"),
                        command=list(item["command"]),
                        description=item.get("description", ""),
                        timeout_seconds=int(item.get("timeout_seconds", 1800)),
                        priority_bonus=float(item.get("priority_bonus", 0.25)),
                        env=dict(item.get("env") or {}),
                        track="sota_fork",
                        stochastic=bool(item.get("stochastic", True)),
                        depends_on=list(item.get("depends_on") or []),
                        branch_kind=str(item.get("branch_kind") or "sota_fork"),
                        incubation_budget=int(item.get("incubation_budget", 4)),
                    )
                )
            # Re-attach any dynamically promoted Scientist winning lineages from prior runs (P0-1)
            existing_ids = {sp.lineage_id for sp in self.lineages}
            for prom in self.archive.promoted_lineage_specs():
                if prom.lineage_id not in existing_ids:
                    self.lineages.append(prom)
                    existing_ids.add(prom.lineage_id)
            self.archive.register_lineages(self.lineages)
            self.archive.save()

        self.max_parallel_waves = max(1, int(config.get("max_parallel_waves", 1)))
        self.signal_cooldown_seconds = int(config.get("signal_cooldown_seconds", 900))
        self.sync_to_research_ledger = bool(config.get("sync_to_research_ledger", True))
        self._last_signal_ts = 0.0
        self._last_sota_signal_score: Optional[float] = None
        self.total_signals_sent = 0
        self.total_signals_failed = 0
        self._active_waves: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def enqueue_proposal_file(root: Path, prop: ScientistProposal) -> int:
        """Process-safe CLI enqueue that NEVER overwrites archive.json (P1-2)."""
        state_dir = Path(root).resolve() / ".rsi_daemon"
        lock_p = state_dir / ".state.lock"
        q_p = state_dir / "scientist_queue.json"
        with _file_lock(lock_p):
            items: List[Dict[str, Any]] = []
            if q_p.is_file():
                try:
                    raw = json.loads(q_p.read_text(encoding="utf-8"))
                    items = raw if isinstance(raw, list) else list(raw.get("items") or [])
                except Exception:
                    items = []
            if not any(it.get("proposal_id") == prop.proposal_id for it in items):
                items.append(asdict(prop))
            _atomic_write_json(q_p, {"items": items})
            return len(items)

    @staticmethod
    def write_sota_override(
        root: Path,
        *,
        score: float,
        label: str = "open_source_sota",
        source_url: str = "",
        min_gap: float = 1e-6,
        mutation_variants: int = 3,
    ) -> Dict[str, Any]:
        """Process-safe CLI SOTA update via override inbox so running daemon absorbs it cleanly (P1-2)."""
        state_dir = Path(root).resolve() / ".rsi_daemon"
        lock_p = state_dir / ".state.lock"
        ov_p = state_dir / "sota_override.json"
        payload = {
            "score": float(score),
            "label": str(label),
            "source_url": str(source_url),
            "min_gap": float(min_gap),
            "mutation_variants": max(2, int(mutation_variants)),
            "updated_at_utc": _utc_now(),
        }
        with _file_lock(lock_p):
            _atomic_write_json(ov_p, payload)
        return payload

    def enqueue_proposal(self, prop: ScientistProposal) -> int:
        return self.enqueue_proposal_file(self.root, prop)

    def _read_queue_unlocked(self) -> List[Dict[str, Any]]:
        if not self.queue_path.is_file():
            return []
        try:
            raw = json.loads(self.queue_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return raw
            return list(raw.get("items") or [])
        except Exception:
            return []

    def _claim_proposal(self) -> Optional[ScientistProposal]:
        """Atomically claim first dependency-ready proposal into inflight_proposals.json (P1-2 & P1-3)."""
        with _file_lock(self.lock_path):
            queue = self._read_queue_unlocked()
            if not queue:
                return None
            pick_idx: Optional[int] = None
            for idx, item in enumerate(queue):
                deps = list(item.get("depends_on") or [])
                if not deps or self.archive._deps_satisfied(deps)[0]:
                    pick_idx = idx
                    break
            if pick_idx is None:
                return None
            first = queue.pop(pick_idx)
            _atomic_write_json(self.queue_path, {"items": queue})
            prop = ScientistProposal(
                proposal_id=str(first.get("proposal_id") or f"prop-{int(time.time())}"),
                lineage_id=str(first.get("lineage_id") or "scientist_custom"),
                family=str(first.get("family") or "scientist_custom"),
                hypothesis=str(first.get("hypothesis") or ""),
                command=list(first["command"]),
                timeout_seconds=int(first.get("timeout_seconds", 1800)),
                created_at_utc=str(first.get("created_at_utc") or _utc_now()),
                env=dict(first.get("env") or {}),
                track=str(first.get("track") or "native"),
                stochastic=bool(first.get("stochastic", True)),
                depends_on=list(first.get("depends_on") or []),
                branch_kind=str(first.get("branch_kind") or ("sota_fork" if first.get("track") == "sota_fork" else "incumbent_refine")),
                incubation_budget=int(first.get("incubation_budget", 4)),
            )
            inflight: Dict[str, Any] = {}
            if self.inflight_path.is_file():
                try:
                    inflight = json.loads(self.inflight_path.read_text(encoding="utf-8"))
                except Exception:
                    inflight = {}
            inflight[prop.proposal_id] = asdict(prop)
            _atomic_write_json(self.inflight_path, inflight)
            return prop

    def _complete_inflight_proposal(self, proposal_id: str) -> None:
        with _file_lock(self.lock_path):
            if not self.inflight_path.is_file():
                return
            try:
                inflight = json.loads(self.inflight_path.read_text(encoding="utf-8"))
            except Exception:
                inflight = {}
            if proposal_id in inflight:
                inflight.pop(proposal_id, None)
                _atomic_write_json(self.inflight_path, inflight)

    def _ingest_sota_override_if_present(self) -> None:
        with _file_lock(self.lock_path):
            if not self.sota_override_path.is_file():
                return
            try:
                ov = json.loads(self.sota_override_path.read_text(encoding="utf-8"))
                if ov.get("score") is not None:
                    self.archive.set_open_source_sota(
                        float(ov["score"]),
                        label=str(ov.get("label", "open_source_sota")),
                        source_url=str(ov.get("source_url", "")),
                        min_gap=float(ov.get("min_gap", 1e-6)),
                        mutation_variants=int(ov.get("mutation_variants", 3)),
                    )
                self.sota_override_path.unlink(missing_ok=True)
            except Exception:
                pass

    def _sync_external_frontier_if_configured(self) -> None:
        sync_file = self.config.get("external_frontier_status_json")
        if not sync_file:
            return
        fp = Path(sync_file)
        if not fp.is_file():
            return
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            cv_key = str(self.config.get("external_frontier_score_key", "local_frontier_total"))
            lb_key = str(self.config.get("external_frontier_lb_key", "remote_best_score"))
            val = data.get(cv_key)
            lb_val = data.get(lb_key)
            self.archive.sync_external_best(
                float(val) if isinstance(val, (int, float)) else None,
                artifact=data.get("local_frontier_csv"),
                online_lb=float(lb_val) if isinstance(lb_val, (int, float)) else None,
            )
        except Exception:
            pass

    def _sync_wave_to_research_ledger(self, rec: Dict[str, Any]) -> None:
        """P0-3: Mirror completed wave into `.autoresearch/events.jsonl` when research ledger exists."""
        if not self.sync_to_research_ledger:
            return
        ar_dir = self.root / ".autoresearch"
        if not ar_dir.is_dir():
            return
        ev_p = ar_dir / "events.jsonl"
        score = rec.get("candidate_score")
        ev_row = {
            "exp_id": rec["wave_id"],
            "branch": rec["lineage_id"],
            "title": f"[{rec['track']}] {rec['lineage_id']} ({rec['source']})",
            "hypothesis": rec.get("notes") or rec["lineage_id"],
            "parent_exp_id": self.archive.best_wave_id if not rec["kept"] else None,
            "change_class": "sota_fork" if rec["track"] == "sota_fork" else "mechanism_adjustment",
            "status": "COMPLETED" if (rec["verified"] and rec["is_full_cv"] and not rec["error"]) else "FAILED",
            "compute_hours": round(float(rec.get("elapsed_s") or 0.0) / 3600.0, 5),
            "timestamp": rec["at_utc"],
            "splits": (
                {"audit": {"complete": True, "mean_score": score, "per_task": {}}}
                if (rec["verified"] and rec["is_full_cv"] and score is not None)
                else {}
            ),
            "notes": f"rsi_daemon kept={rec['kept']} gain={rec['gain']} host={rec['worker_host']}",
        }
        try:
            _append_jsonl(ev_p, ev_row)
        except Exception:
            pass
        # v0.8.0: Mirror proven wins and refuted scientist proposals into negative-knowledge base
        if rec.get("verified") and rec.get("is_full_cv") and not rec.get("error"):
            try:
                from .knowledge import KnowledgeBase, KnowledgeEntry

                kb = KnowledgeBase(self.root)
                if rec.get("kept"):
                    kb.record(
                        KnowledgeEntry(
                            entry_id=f"rsi-{rec['wave_id']}",
                            exp_id=str(rec["wave_id"]),
                            outcome="PROVEN_GAIN",
                            component=str(rec.get("family") or rec.get("lineage_id") or "general"),
                            what_changed=str(rec.get("notes") or rec.get("lineage_id"))[:160],
                            evidence=f"score={rec.get('candidate_score')} gain={rec.get('gain')} ({rec.get('track')})",
                            tags=[str(rec.get("lineage_id") or ""), str(rec.get("family") or "")],
                        )
                    )
                elif str(rec.get("source") or "").startswith("scientist:") and not rec.get("incubating"):
                    kb.record(
                        KnowledgeEntry(
                            entry_id=f"rsi-{rec['wave_id']}",
                            exp_id=str(rec["wave_id"]),
                            outcome="REFUTED",
                            component=str(rec.get("family") or rec.get("lineage_id") or "general"),
                            what_changed=str(rec.get("notes") or rec.get("lineage_id"))[:160],
                            evidence=f"score={rec.get('candidate_score')} vs parent={rec.get('parent_score')} (no gain)",
                            falsified_hypothesis=str(rec.get("notes") or rec.get("lineage_id"))[:160],
                            tags=[str(rec.get("lineage_id") or ""), str(rec.get("family") or "")],
                        )
                    )
            except Exception:
                pass

    def _should_yield(self) -> Tuple[bool, str]:
        cmd = self.config.get("yield_check_command")
        if not cmd:
            return False, ""
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            if r.returncode != 0:
                return True, (r.stdout or r.stderr or "yield_check_nonzero").strip()[:160]
        except Exception as exc:
            return False, f"yield_check_err:{exc}"
        return False, ""

    def _prepare_signal(self, event_type: str, summary: Dict[str, Any], force: bool = False) -> Optional[Dict[str, Any]]:
        """Build & record immutable signal under lock; actual network/subprocess delivery runs OUTSIDE lock (P1-1)."""
        now = time.time()
        payload = {
            "schema": SCHEMA_SIGNAL,
            "at_utc": _utc_now(),
            "project_name": self.archive.project_name,
            "event_type": event_type,
            "best_score": self.archive.best_score,
            "best_online_lb": self.archive.best_online_lb,
            "total_waves": self.archive.total_waves,
            "total_full_cv": self.archive.total_full_cv,
            "total_kept": self.archive.total_kept,
            "global_zero_gain_waves": self.archive.global_zero_gain_waves,
            "summary": summary,
            "archive_lineages": {
                lid: {
                    "pulls": st.pulls, "wins": st.wins, "total_gain": st.total_gain,
                    "zero_streak": st.zero_streak_on_parent, "status": st.status,
                }
                for lid, st in self.archive.lineages.items()
            },
        }
        if not force and (now - self._last_signal_ts) < self.signal_cooldown_seconds:
            _append_jsonl(self.signals_log_path, {**payload, "delivery_status": "suppressed_cooldown"})
            return None
        self._last_signal_ts = now
        _atomic_write_json(self.signal_path, payload)
        return payload

    def _deliver_signal_unlocked(self, payload: Optional[Dict[str, Any]]) -> bool:
        """Deliver scientist notification outside scheduling lock; only count delivered signals (P1-1)."""
        if payload is None:
            return False
        delivered = False
        detail = ""
        if self.on_scientist_signal is not None:
            try:
                ok, msg = self.on_scientist_signal(payload)
                delivered, detail = bool(ok), str(msg)
            except Exception as exc:
                delivered, detail = False, f"callback_err:{exc}"
        else:
            notify_cmd = self.config.get("scientist_notify_command")
            if notify_cmd:
                try:
                    expanded = [
                        tok.replace("{signal_json}", str(self.signal_path))
                        .replace("{event_type}", str(payload["event_type"]))
                        for tok in notify_cmd
                    ]
                    r = subprocess.run(expanded, capture_output=True, text=True, timeout=20)
                    delivered = r.returncode == 0
                    detail = (r.stdout or r.stderr or f"rc={r.returncode}").strip()[:160]
                except Exception as exc:
                    delivered, detail = False, f"notify_err:{exc}"
            else:
                # Signal written to disk only; do NOT fake remote delivery
                delivered, detail = False, "no_notifier_configured"

        with self._lock:
            if delivered:
                self.total_signals_sent += 1
            else:
                self.total_signals_failed += 1
            _append_jsonl(
                self.signals_log_path,
                {**payload, "delivered": delivered, "delivery_detail": detail, "delivered_at_utc": _utc_now()},
            )
        return delivered

    def _write_status(self, state: str, active_wave: Optional[Dict[str, Any]] = None, note: str = "") -> None:
        snap = self.archive.snapshot()
        payload = {
            "schema": SCHEMA_STATUS,
            "pid": os.getpid(),
            "updated_at_utc": _utc_now(),
            "project_name": self.archive.project_name,
            "state": state,
            "note": note,
            "active_wave": active_wave,
            "queued_scientist_proposals": len(self._read_queue_unlocked()),
            "total_signals_sent": self.total_signals_sent,
            "total_signals_failed": self.total_signals_failed,
            "best_score": snap["best_score"],
            "best_online_lb": snap["best_online_lb"],
            "best_wave_id": snap["best_wave_id"],
            "total_waves": snap["total_waves"],
            "total_full_cv": snap["total_full_cv"],
            "total_kept": snap["total_kept"],
            "global_zero_gain_waves": snap["global_zero_gain_waves"],
            "kept_rate_pct": snap["kept_rate_pct"],
            "max_parallel_waves": self.max_parallel_waves,
            "active_waves": list(self._active_waves.values()),
            "sota_dual_track": snap["sota_dual_track"],
            "track_stats": snap["track_stats"],
            "rsi_velocity": compute_rsi_velocity(self.archive.cv_ledger_path),
            "lineages": snap["lineages"],
        }
        _atomic_write_json(self.status_path, payload)

    def _maybe_prepare_sota_signal(self) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        sota_st = self.archive.sota_dual_track_status()
        sig = None
        if sota_st.get("dual_track_active"):
            s_score = sota_st.get("sota_score")
            has_sota_lineages = any(sp.track == "sota_fork" for sp in self.lineages)
            if self._last_sota_signal_score != s_score and (not has_sota_lineages or sota_st.get("sota_waves", 0) == 0):
                self._last_sota_signal_score = s_score
                sig = self._prepare_signal("SOTA_FORK_REQUIRED", sota_st, force=True)
        return sota_st, sig

    def run_one_wave(
        self,
        *,
        slot_index: int = 0,
        exclude_lineage_ids: Optional[set] = None,
        prefer_track: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run a single complete wave: sync -> select -> execute -> validate -> archive -> signal."""
        with self._lock:
            self._ingest_sota_override_if_present()
            self._sync_external_frontier_if_configured()
            sota_st, sota_sig = self._maybe_prepare_sota_signal()
        self._deliver_signal_unlocked(sota_sig)

        should_yield, reason = self._should_yield()
        if should_yield:
            with self._lock:
                self._write_status("YIELDING", active_wave=None, note=f"Yielding compute slot: {reason}")
            return {"action": "yielded", "reason": reason}

        prop = self._claim_proposal()
        pivot_sig_now: Optional[Dict[str, Any]] = None
        with self._lock:
            all_cooldown = False
            all_retired = False
            if prop is not None:
                lineage_id = prop.lineage_id
                family = prop.family
                track = prop.track
                raw_cmd = prop.command
                timeout_s = prop.timeout_seconds
                extra_env = prop.env
                source = f"scientist:{prop.proposal_id}"
                hypothesis = prop.hypothesis
            else:
                eff_track = prefer_track
                if eff_track is None and sota_st.get("dual_track_active"):
                    has_sota = any(sp.track == "sota_fork" for sp in self.lineages)
                    has_native = any(sp.track == "native" for sp in self.lineages)
                    if has_sota and has_native:
                        eff_track = "sota_fork" if ((self.archive.total_waves + slot_index) % 2 == 0) else "native"
                    elif has_sota:
                        eff_track = "sota_fork"
                excl = set(exclude_lineage_ids or set()) | {
                    aw["lineage_id"] for aw in self._active_waves.values()
                }
                spec, all_cooldown, all_retired = self.archive.select_next_lineage(
                    self.lineages, exclude_ids=excl, prefer_track=eff_track,
                )
                if spec is None or all_retired:
                    pivot_sig_now = self._prepare_signal(
                        "PIVOT_REQUIRED",
                        {
                            "reason": "all_lineages_retired_for_current_parent",
                            "best_score": self.archive.best_score,
                            "global_zero_gain_waves": self.archive.global_zero_gain_waves,
                        },
                        force=False,
                    )
                    self._write_status(
                        "WAITING_FOR_PIVOT",
                        active_wave=None,
                        note=f"All lineages exhausted on parent={self.archive.best_score}; awaiting new Scientist proposal",
                    )
                    spec_none = True
                else:
                    spec_none = False
                    lineage_id = spec.lineage_id
                    family = spec.family
                    track = spec.track
                    raw_cmd = spec.command
                    timeout_s = spec.timeout_seconds
                    extra_env = spec.env
                    source = "sota_fork_ucb" if track == "sota_fork" else "ucb_lineage"
                    hypothesis = spec.description

            if prop is None and spec_none:
                pass
            else:
                launch_parent_score = self.archive.best_score
                with _file_lock(self.lock_path):
                    wave_num = self.archive.allocate_wave_number()
                seed = (wave_num * 1000003 + slot_index * 7919 + (int(time.time() * 1000) & 0xFFFFF)) & 0xFFFFFFFF
                wave_id = f"w{wave_num:05d}-{lineage_id}-{seed % 100000:05d}"
                wave_dir = self.state_dir / "waves" / wave_id
                wave_dir.mkdir(parents=True, exist_ok=False if not wave_dir.exists() else True)
                result_json = wave_dir / "wave_result.json"

                subs = {
                    "{wave_id}": wave_id,
                    "{wave_dir}": str(wave_dir),
                    "{result_json}": str(result_json),
                    "{lineage_id}": lineage_id,
                    "{family}": family,
                    "{track}": track,
                    "{slot_index}": str(slot_index),
                    "{seed}": str(seed),
                    "{root}": str(self.root),
                    "{best_score}": str(launch_parent_score if launch_parent_score is not None else ""),
                }
                cmd = [_multi_replace(str(tok), subs) for tok in raw_cmd]
                env = os.environ.copy()
                env.update({k: _multi_replace(str(v), subs) for k, v in extra_env.items()})
                env["RSI_WAVE_ID"] = wave_id
                env["RSI_LINEAGE_ID"] = lineage_id
                env["RSI_TRACK"] = track
                env["RSI_SLOT_INDEX"] = str(slot_index)
                env["RSI_RESULT_JSON"] = str(result_json)
                env["RSI_SEED"] = str(seed)

                aw_info = {
                    "wave_id": wave_id, "lineage_id": lineage_id, "family": family, "track": track,
                    "slot_index": slot_index, "source": source, "seed": seed,
                    "launch_parent_score": launch_parent_score,
                    "started_at_utc": _utc_now(), "hypothesis": hypothesis[:160],
                }
                self._active_waves[wave_id] = aw_info
                self._write_status(
                    "RUNNING_WAVE",
                    active_wave=aw_info,
                    note=f"Executing {len(self._active_waves)} parallel wave(s): {wave_id} ({source})",
                )

        if prop is None and spec_none:
            self._deliver_signal_unlocked(pivot_sig_now)
            return {
                "action": "waiting_for_pivot",
                "reason": "all_lineages_retired_for_current_parent",
                "best_score": self.archive.best_score,
                "global_zero_gain_waves": self.archive.global_zero_gain_waves,
            }

        t0 = time.monotonic()
        err: Optional[str] = None
        parsed: Dict[str, Any] = {}
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.root),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            (wave_dir / "stdout.log").write_text(proc.stdout[-20000:], encoding="utf-8")
            (wave_dir / "stderr.log").write_text(proc.stderr[-20000:], encoding="utf-8")
            if proc.returncode != 0:
                err = f"exit_{proc.returncode}:{(proc.stderr or proc.stdout).strip()[-200:]}"
            elif result_json.is_file():
                parsed = json.loads(result_json.read_text(encoding="utf-8"))
            else:
                lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
                if lines:
                    parsed = json.loads(lines[-1])
                else:
                    err = "missing_wave_result_json"
        except subprocess.TimeoutExpired:
            err = f"timeout_{timeout_s}s"
        except Exception as exc:
            err = f"exception:{exc}"

        elapsed_s = time.monotonic() - t0
        cand_score, score_err = _parse_finite_float(parsed.get("candidate_score"))
        if score_err and not err:
            err = score_err
        verified_flag = parsed.get("verified") is True
        full_cv_flag = parsed.get("is_full_cv") is True

        post_sig: Optional[Dict[str, Any]] = None
        try:
            with self._lock:
                with _file_lock(self.lock_path):
                    rec = self.archive.record_outcome(
                        wave_id=wave_id,
                        lineage_id=lineage_id,
                        family=family,
                        candidate_score=cand_score,
                        is_full_cv=full_cv_flag,
                        verified=verified_flag,
                        elapsed_s=elapsed_s,
                        seed=seed,
                        launch_parent_score=launch_parent_score,
                        artifact_path=parsed.get("artifact_path"),
                        improved_items=parsed.get("improved_items"),
                        worker_host=str(parsed.get("worker_host") or self.config.get("worker_host", "local")),
                        error=err or parsed.get("error"),
                        notes=str(parsed.get("notes") or hypothesis)[:240],
                        source=source,
                        track=track,
                        proposal_spec=prop,
                    )
                    # P0-1: Immediately add newly promoted Scientist winner into live self.lineages
                    if rec.get("promoted_lineage") and prop is not None and prop.stochastic:
                        if not any(sp.lineage_id == prop.lineage_id for sp in self.lineages):
                            self.lineages.append(
                                LineageSpec(
                                    lineage_id=prop.lineage_id,
                                    family=prop.family,
                                    command=list(prop.command),
                                    description=prop.hypothesis[:200],
                                    timeout_seconds=prop.timeout_seconds,
                                    priority_bonus=0.25,
                                    env=dict(prop.env),
                                    track=prop.track,
                                    stochastic=prop.stochastic,
                                    branch_kind=prop.branch_kind,
                                    incubation_budget=prop.incubation_budget,
                                )
                            )
                self._sync_wave_to_research_ledger(rec)

                # Event-driven Scientist signaling (delivery happens outside lock!)
                if rec["kept"]:
                    post_sig = self._prepare_signal("NEW_RECORD", rec, force=True)
                elif all_cooldown or self.archive.global_zero_gain_waves >= self.archive.global_zero_gain_pivot_limit:
                    post_sig = self._prepare_signal("PIVOT_REQUIRED", rec, force=False)
                elif source.startswith("scientist:"):
                    post_sig = self._prepare_signal("SCIENTIST_PROPOSAL_COMPLETED", rec, force=False)
        finally:
            with self._lock:
                self._active_waves.pop(wave_id, None)
                self._write_status(
                    "RUNNING_WAVE" if self._active_waves else "READY_NEXT",
                    active_wave=(next(iter(self._active_waves.values())) if self._active_waves else None),
                    note=f"Last={wave_id} [{track}] score={cand_score} kept={rec['kept'] if 'rec' in locals() else False} elapsed={round(elapsed_s,2)}s",
                )
            if prop is not None:
                self._complete_inflight_proposal(prop.proposal_id)

        self._deliver_signal_unlocked(post_sig)
        return rec

    def run_parallel_batch(self, slots: Optional[int] = None) -> List[Dict[str, Any]]:
        """Execute up to `slots` orthogonal waves concurrently (e.g., Track S || Track N)."""
        n_slots = max(1, int(slots if slots is not None else self.max_parallel_waves))
        if n_slots == 1:
            return [self.run_one_wave(slot_index=0)]
        sota_st = self.archive.sota_dual_track_status()
        has_sota = any(sp.track == "sota_fork" for sp in self.lineages)
        has_native = any(sp.track == "native" for sp in self.lineages)
        out: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=n_slots) as ex:
            futs = []
            for idx in range(n_slots):
                pref = None
                if sota_st.get("dual_track_active") and has_sota and has_native:
                    pref = "sota_fork" if (idx % 2 == 0) else "native"
                futs.append(ex.submit(self.run_one_wave, slot_index=idx, prefer_track=pref))
            for fut in as_completed(futs):
                out.append(fut.result())
        return out

    def run_forever(self, max_waves: Optional[int] = None) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        inter_wave_pause = float(self.config.get("inter_wave_pause_seconds", 2.0))
        yield_pause = float(self.config.get("yield_pause_seconds", 30.0))
        pivot_pause = float(self.config.get("pivot_wait_seconds", 60.0))
        count = 0
        while max_waves is None or count < max_waves:
            slots = self.max_parallel_waves
            if max_waves is not None:
                slots = min(slots, max_waves - count)
            batch = self.run_parallel_batch(slots=slots)
            if max_waves is not None:
                results.extend(batch)
            if all(r.get("action") == "yielded" for r in batch):
                if max_waves is not None:
                    break
                time.sleep(yield_pause)
                continue
            if all(r.get("action") == "waiting_for_pivot" for r in batch):
                if max_waves is not None:
                    break
                time.sleep(pivot_pause)
                continue
            done_in_batch = sum(1 for r in batch if r.get("action") not in ("yielded", "waiting_for_pivot"))
            count += done_in_batch
            if max_waves is None or count < max_waves:
                time.sleep(inter_wave_pause)
        return results


def compute_rsi_velocity(
    cv_ledger_path: Path,
    *,
    window_hours: float = 12.0,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """First-principles RSI Velocity over trailing `window_hours`.

    Measures REAL scientific throughput instead of raw wave count or CPU utilization:
      - distinct_hypotheses_per_hour: unique (lineage_id, hypothesis_sig) verified on Full-CV per hour
      - real_improvement_rate_pct: fraction of verified Full-CV waves that strictly beat global best
      - avg_gain_per_win: mean verified improvement per kept win
      - winner_inheritance_lag_s: median seconds from a kept win until the next wave launches on its score
    """
    now = now_utc or datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=max(0.1, float(window_hours)))
    rows: List[Tuple[datetime, Dict[str, Any]]] = []
    if Path(cv_ledger_path).is_file():
        for raw in Path(cv_ledger_path).read_text(encoding="utf-8", errors="replace").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
                ts_raw = rec.get("at_utc")
                ts = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00")) if ts_raw else now
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                rows.append((ts, rec))
            except Exception:
                continue

    rows.sort(key=lambda pair: pair[0])
    win_rows = [(ts, r) for ts, r in rows if ts >= cutoff]

    total_waves = len(win_rows)
    verified_rows = [
        (ts, r) for ts, r in win_rows
        if r.get("verified") is True and r.get("is_full_cv") is True and not r.get("error")
        and r.get("candidate_score") is not None
    ]
    verified_waves = len(verified_rows)
    _TELEM_RE = re.compile(r"\b(?:forge_s|wall_s|elapsed_s|elapsed|time_s|seed|probed|errors|saved|ms|pid|ts)=[^\s,;]+")

    def _hyp_sig(rec: Dict[str, Any]) -> Tuple[str, str]:
        lid = str(rec.get("lineage_id") or "")
        src = str(rec.get("source") or "")
        if src.startswith("scientist:"):
            return (lid, src)
        clean_note = _TELEM_RE.sub("", str(rec.get("notes") or "")).strip()
        clean_note = " ".join(clean_note.split())[:80]
        return (lid, clean_note)

    hyp_keys = {_hyp_sig(r) for _, r in verified_rows}
    distinct_hypotheses = len(hyp_keys)
    kept_rows = [(ts, r) for ts, r in verified_rows if r.get("kept") is True]
    kept_wins = len(kept_rows)

    # Effective active span within window (floor at 1.0h so a 5-minute burst doesn't inflate /h by 12x)
    if len(win_rows) >= 2:
        span_h = max(1.0, min(float(window_hours), (win_rows[-1][0] - win_rows[0][0]).total_seconds() / 3600.0))
    else:
        span_h = max(1.0, float(window_hours))

    hyp_per_h = distinct_hypotheses / span_h
    waves_per_h = verified_waves / span_h
    win_rate = (kept_wins / float(verified_waves)) if verified_waves > 0 else 0.0
    gains = [max(0.0, float(r.get("gain") or 0.0)) for _, r in kept_rows]
    total_gain = sum(gains)
    avg_gain = (total_gain / float(kept_wins)) if kept_wins > 0 else 0.0
    velocity_index = hyp_per_h * win_rate * avg_gain

    # Winner inheritance lag across all recorded wins (how fast subsequent waves adopt the new parent score)
    lags: List[float] = []
    uninherited_winners = 0
    for idx, (ts_w, rec_w) in enumerate(rows):
        if rec_w.get("kept") is not True or rec_w.get("candidate_score") is None:
            continue
        w_score = float(rec_w["candidate_score"])
        found = False
        for ts_n, rec_n in rows[idx + 1:]:
            p_sc = rec_n.get("parent_score")
            if p_sc is not None and abs(float(p_sc) - w_score) <= 1e-9:
                el_n = max(0.0, float(rec_n.get("elapsed_s") or 0.0))
                lag_s = max(0.0, (ts_n - ts_w).total_seconds() - el_n)
                lags.append(round(lag_s, 2))
                found = True
                break
        if not found:
            uninherited_winners += 1

    median_lag: Optional[float] = None
    latest_lag: Optional[float] = None
    if lags:
        s_lags = sorted(lags)
        mid = len(s_lags) // 2
        median_lag = s_lags[mid] if len(s_lags) % 2 == 1 else round((s_lags[mid - 1] + s_lags[mid]) / 2.0, 2)
        latest_lag = lags[-1]

    return {
        "window_hours": round(float(window_hours), 2),
        "effective_span_hours": round(span_h, 2),
        "total_waves": total_waves,
        "verified_waves": verified_waves,
        "distinct_hypotheses": distinct_hypotheses,
        "distinct_hypotheses_per_hour": round(hyp_per_h, 3),
        "verified_waves_per_hour": round(waves_per_h, 3),
        "kept_wins": kept_wins,
        "real_improvement_rate_pct": round(100.0 * win_rate, 2),
        "total_gain": round(total_gain, 6),
        "avg_gain_per_win": round(avg_gain, 6),
        "rsi_velocity_index": round(velocity_index, 6),
        "winner_inheritance_lag_s": median_lag,
        "latest_winner_inheritance_lag_s": latest_lag,
        "uninherited_winners": uninherited_winners,
    }


def _multi_replace(text: str, mapping: Dict[str, str]) -> str:
    out = text
    for k, v in mapping.items():
        if k in out:
            out = out.replace(k, v)
    return out
