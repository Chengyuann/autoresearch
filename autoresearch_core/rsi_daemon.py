"""Event-Driven Recursive Self-Improvement (RSI) Loop Daemon & Evolutionary Archive.

Pure Python standard-library engine that decouples:
  - Deterministic Executor & Full-CV Verifier (runs 24/7 with 0-second inter-wave latency)
  - MAP-Elites / UCB Multi-Lineage Archive (prevents both local-optimum stagnation and self-locking paralysis)
  - Event-Driven LLM Scientist Wakeups (wakes the LLM only on meaningful events: NEW_RECORD, ALL_COOLDOWN_PIVOT, or wave completion with scientist proposal)

Zero external dependencies. Drop-in reusable across any ML / algorithmic competition via a JSON spec.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


SCHEMA_ARCHIVE = "autoresearch-rsi-archive-v1"
SCHEMA_CV_REC = "autoresearch-cv-record-v1"
SCHEMA_STATUS = "autoresearch-rsi-daemon-status-v1"
SCHEMA_SIGNAL = "autoresearch-rsi-scientist-signal-v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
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


@dataclass
class LineageSpec:
    lineage_id: str
    family: str
    command: List[str]
    description: str = ""
    timeout_seconds: int = 1800
    priority_bonus: float = 0.0
    env: Dict[str, str] = field(default_factory=dict)


@dataclass
class LineageState:
    lineage_id: str
    family: str
    description: str = ""
    pulls: int = 0
    wins: int = 0
    total_gain: float = 0.0
    consecutive_zero_gain: int = 0
    consecutive_failures: int = 0
    cooldown_until_wave: int = 0
    last_wave_id: Optional[str] = None
    last_score: Optional[float] = None
    best_score: Optional[float] = None
    last_seed: int = 0
    status: str = "ACTIVE"  # ACTIVE | COOLDOWN | ERROR_COOLDOWN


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


class EvolutionaryArchive:
    """MAP-Elites / UCB multi-lineage archive with anti-self-lock cooldown recovery."""

    def __init__(
        self,
        state_dir: Path,
        *,
        project_name: str = "project",
        direction: str = "min",
        ucb_c: float = 1.15,
        zero_gain_strike_limit: int = 2,
        cooldown_waves: int = 3,
        initial_best_score: Optional[float] = None,
    ) -> None:
        if direction not in ("min", "max"):
            raise ValueError(f"Unsupported direction: {direction}")
        self.state_dir = Path(state_dir)
        self.archive_path = self.state_dir / "archive.json"
        self.cv_ledger_path = self.state_dir / "cv_ledger.jsonl"
        self.project_name = project_name
        self.direction = direction
        self.ucb_c = float(ucb_c)
        self.zero_gain_strike_limit = max(1, int(zero_gain_strike_limit))
        self.cooldown_waves = max(1, int(cooldown_waves))
        self.total_waves = 0
        self.total_full_cv = 0
        self.total_kept = 0
        self.best_score: Optional[float] = initial_best_score
        self.best_wave_id: Optional[str] = None
        self.best_artifact: Optional[str] = None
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
        self.total_waves = int(data.get("total_waves", 0))
        self.total_full_cv = int(data.get("total_full_cv", 0))
        self.total_kept = int(data.get("total_kept", 0))
        self.best_score = data.get("best_score", self.best_score)
        self.best_wave_id = data.get("best_wave_id")
        self.best_artifact = data.get("best_artifact")
        for lid, raw in (data.get("lineages") or {}).items():
            self.lineages[lid] = LineageState(**raw)

    def register_lineages(self, specs: List[LineageSpec]) -> None:
        for sp in specs:
            if sp.lineage_id not in self.lineages:
                self.lineages[sp.lineage_id] = LineageState(
                    lineage_id=sp.lineage_id,
                    family=sp.family,
                    description=sp.description,
                )
            else:
                self.lineages[sp.lineage_id].family = sp.family
                if sp.description:
                    self.lineages[sp.lineage_id].description = sp.description

    def sync_external_best(self, external_score: Optional[float], artifact: Optional[str] = None) -> bool:
        """Absorb a strictly better frontier produced by peer bots (1+1>2 archive sync)."""
        if external_score is None:
            return False
        if _is_better(external_score, self.best_score, self.direction):
            self.best_score = float(external_score)
            self.best_wave_id = f"peer-sync-{int(time.time())}"
            if artifact:
                self.best_artifact = artifact
            self.save()
            return True
        return False

    def ucb_score(self, st: LineageState, priority_bonus: float = 0.0) -> float:
        if st.pulls == 0:
            return 1e6 + priority_bonus
        win_rate = st.wins / float(st.pulls)
        gain_bonus = math.log1p(max(0.0, st.total_gain)) * 0.25
        explore = self.ucb_c * math.sqrt(math.log(max(2, self.total_waves + 1)) / float(st.pulls))
        fail_penalty = 0.35 * st.consecutive_failures
        return win_rate + gain_bonus + explore + priority_bonus - fail_penalty

    def select_next_lineage(self, specs: List[LineageSpec]) -> Tuple[LineageSpec, bool]:
        """Select highest-UCB eligible lineage. Returns (spec, all_were_in_cooldown).

        Anti-self-lock guarantee: if EVERY lineage is in cooldown, never stall at 0% compute;
        signal `all_were_in_cooldown=True` (so the Scientist gets a pivot wakeup) AND immediately
        re-open the least-recently-failed / highest-EVI lineage with a fresh mutated seed.
        """
        if not specs:
            raise ValueError("No lineages configured")
        self.register_lineages(specs)
        next_wave_idx = self.total_waves + 1
        eligible: List[Tuple[float, LineageSpec]] = []
        for sp in specs:
            st = self.lineages[sp.lineage_id]
            if st.cooldown_until_wave > next_wave_idx:
                st.status = "ERROR_COOLDOWN" if st.consecutive_failures > 0 else "COOLDOWN"
                continue
            st.status = "ACTIVE"
            eligible.append((self.ucb_score(st, sp.priority_bonus), sp))

        if eligible:
            eligible.sort(key=lambda pair: (-pair[0], pair[1].lineage_id))
            return eligible[0][1], False

        # All lineages in cooldown -> anti-self-lock fallback: pick highest UCB & lift cooldown
        ranked = sorted(
            specs,
            key=lambda sp: (
                self.lineages[sp.lineage_id].consecutive_failures,
                -self.ucb_score(self.lineages[sp.lineage_id], sp.priority_bonus),
                sp.lineage_id,
            ),
        )
        chosen = ranked[0]
        self.lineages[chosen.lineage_id].cooldown_until_wave = 0
        self.lineages[chosen.lineage_id].status = "ACTIVE"
        return chosen, True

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
        artifact_path: Optional[str] = None,
        improved_items: Optional[List[str]] = None,
        worker_host: str = "local",
        error: Optional[str] = None,
        notes: str = "",
        source: str = "ucb_lineage",
    ) -> Dict[str, Any]:
        self.total_waves += 1
        st = self.lineages.setdefault(lineage_id, LineageState(lineage_id=lineage_id, family=family))
        st.pulls += 1
        st.last_wave_id = wave_id
        st.last_seed = seed

        parent_score = self.best_score
        kept = False
        gain = 0.0

        if error or not verified or not is_full_cv or candidate_score is None:
            st.consecutive_failures += 1
            st.consecutive_zero_gain += 1
            if st.consecutive_failures >= 2:
                st.cooldown_until_wave = self.total_waves + self.cooldown_waves + 1
                st.status = "ERROR_COOLDOWN"
        else:
            self.total_full_cv += 1
            st.consecutive_failures = 0
            st.last_score = float(candidate_score)
            if st.best_score is None or _is_better(float(candidate_score), st.best_score, self.direction):
                st.best_score = float(candidate_score)
            if _is_better(float(candidate_score), self.best_score, self.direction):
                gain = _improvement_delta(float(candidate_score), self.best_score, self.direction)
                kept = True
                self.total_kept += 1
                self.best_score = float(candidate_score)
                self.best_wave_id = wave_id
                if artifact_path:
                    self.best_artifact = artifact_path
                st.wins += 1
                st.total_gain = round(st.total_gain + gain, 6)
                st.consecutive_zero_gain = 0
                st.cooldown_until_wave = 0
                st.status = "ACTIVE"
            else:
                st.consecutive_zero_gain += 1
                if st.consecutive_zero_gain >= self.zero_gain_strike_limit:
                    st.cooldown_until_wave = self.total_waves + self.cooldown_waves
                    st.status = "COOLDOWN"

        rec = {
            "schema": SCHEMA_CV_REC,
            "wave_id": wave_id,
            "lineage_id": lineage_id,
            "family": family,
            "source": source,
            "at_utc": _utc_now(),
            "elapsed_s": round(elapsed_s, 2),
            "seed": seed,
            "direction": self.direction,
            "parent_score": parent_score,
            "candidate_score": candidate_score,
            "gain": round(gain, 6),
            "is_full_cv": bool(is_full_cv),
            "verified": bool(verified),
            "kept": kept,
            "improved_items": list(improved_items or []),
            "artifact_path": artifact_path,
            "worker_host": worker_host,
            "error": error,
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
            "total_waves": self.total_waves,
            "total_full_cv": self.total_full_cv,
            "total_kept": self.total_kept,
            "kept_rate_pct": round(100.0 * self.total_kept / max(1, self.total_full_cv), 1) if self.total_full_cv else 0.0,
            "best_score": self.best_score,
            "best_wave_id": self.best_wave_id,
            "best_artifact": self.best_artifact,
            "lineages": {lid: asdict(st) for lid, st in sorted(self.lineages.items())},
        }

    def save(self) -> None:
        _atomic_write_json(self.archive_path, self.snapshot())


class EventDrivenRSIDaemon:
    """0-second completion-driven experiment daemon with Scientist proposal queue & event signals."""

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
        self.queue_path = self.state_dir / "scientist_queue.json"
        self.status_path = self.state_dir / "rsi_daemon_status.json"
        self.signal_path = self.state_dir / "NEXT_SCIENTIST_SIGNAL.json"
        self.on_scientist_signal = on_scientist_signal

        self.archive = EvolutionaryArchive(
            self.state_dir,
            project_name=str(config.get("project_name", self.root.name)),
            direction=str(config.get("direction", "min")),
            ucb_c=float(config.get("ucb_c", 1.15)),
            zero_gain_strike_limit=int(config.get("zero_gain_strike_limit", 2)),
            cooldown_waves=int(config.get("cooldown_waves", 3)),
            initial_best_score=config.get("initial_best_score"),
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
            )
            for item in (config.get("lineages") or [])
        ]
        self.archive.register_lineages(self.lineages)
        self.archive.save()
        self.signal_cooldown_seconds = int(config.get("signal_cooldown_seconds", 900))
        self._last_signal_ts = 0.0
        self.total_signals_sent = 0

    def enqueue_proposal(self, prop: ScientistProposal) -> int:
        queue = self._read_queue()
        queue.append(asdict(prop))
        _atomic_write_json(self.queue_path, {"items": queue})
        return len(queue)

    def _read_queue(self) -> List[Dict[str, Any]]:
        if not self.queue_path.is_file():
            return []
        try:
            raw = json.loads(self.queue_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return raw
            return list(raw.get("items") or [])
        except Exception:
            return []

    def _pop_proposal(self) -> Optional[ScientistProposal]:
        queue = self._read_queue()
        if not queue:
            return None
        first = queue.pop(0)
        _atomic_write_json(self.queue_path, {"items": queue})
        return ScientistProposal(
            proposal_id=str(first.get("proposal_id") or f"prop-{int(time.time())}"),
            lineage_id=str(first.get("lineage_id") or "scientist_custom"),
            family=str(first.get("family") or "scientist_custom"),
            hypothesis=str(first.get("hypothesis") or ""),
            command=list(first["command"]),
            timeout_seconds=int(first.get("timeout_seconds", 1800)),
            created_at_utc=str(first.get("created_at_utc") or _utc_now()),
            env=dict(first.get("env") or {}),
        )

    def _sync_external_frontier_if_configured(self) -> None:
        sync_file = self.config.get("external_frontier_status_json")
        if not sync_file:
            return
        fp = Path(sync_file)
        if not fp.is_file():
            return
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            key = str(self.config.get("external_frontier_score_key", "local_frontier_total"))
            val = data.get(key)
            if isinstance(val, (int, float)):
                self.archive.sync_external_best(float(val), artifact=data.get("local_frontier_csv"))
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

    def _emit_scientist_signal(self, event_type: str, summary: Dict[str, Any], force: bool = False) -> bool:
        now = time.time()
        payload = {
            "schema": SCHEMA_SIGNAL,
            "at_utc": _utc_now(),
            "project_name": self.archive.project_name,
            "event_type": event_type,
            "best_score": self.archive.best_score,
            "total_waves": self.archive.total_waves,
            "total_full_cv": self.archive.total_full_cv,
            "total_kept": self.archive.total_kept,
            "summary": summary,
            "archive_lineages": {
                lid: {
                    "pulls": st.pulls, "wins": st.wins, "total_gain": st.total_gain,
                    "zero_streak": st.consecutive_zero_gain, "status": st.status,
                }
                for lid, st in self.archive.lineages.items()
            },
        }
        _atomic_write_json(self.signal_path, payload)

        if not force and (now - self._last_signal_ts) < self.signal_cooldown_seconds:
            return False
        self._last_signal_ts = now
        self.total_signals_sent += 1

        if self.on_scientist_signal is not None:
            ok, _ = self.on_scientist_signal(payload)
            return ok

        notify_cmd = self.config.get("scientist_notify_command")
        if notify_cmd:
            try:
                expanded = [
                    tok.replace("{signal_json}", str(self.signal_path)).replace("{event_type}", event_type)
                    for tok in notify_cmd
                ]
                r = subprocess.run(expanded, capture_output=True, text=True, timeout=20)
                return r.returncode == 0
            except Exception:
                return False
        return True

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
            "queued_scientist_proposals": len(self._read_queue()),
            "total_signals_sent": self.total_signals_sent,
            "best_score": snap["best_score"],
            "best_wave_id": snap["best_wave_id"],
            "total_waves": snap["total_waves"],
            "total_full_cv": snap["total_full_cv"],
            "total_kept": snap["total_kept"],
            "kept_rate_pct": snap["kept_rate_pct"],
            "lineages": snap["lineages"],
        }
        _atomic_write_json(self.status_path, payload)

    def run_one_wave(self) -> Dict[str, Any]:
        """Run a single complete wave: select -> execute -> parse verified full-CV -> archive -> signal."""
        self._sync_external_frontier_if_configured()

        should_yield, reason = self._should_yield()
        if should_yield:
            self._write_status("YIELDING", active_wave=None, note=f"Yielding compute slot: {reason}")
            return {"action": "yielded", "reason": reason}

        prop = self._pop_proposal()
        all_cooldown = False
        if prop is not None:
            lineage_id = prop.lineage_id
            family = prop.family
            raw_cmd = prop.command
            timeout_s = prop.timeout_seconds
            extra_env = prop.env
            source = f"scientist:{prop.proposal_id}"
            hypothesis = prop.hypothesis
        else:
            spec, all_cooldown = self.archive.select_next_lineage(self.lineages)
            lineage_id = spec.lineage_id
            family = spec.family
            raw_cmd = spec.command
            timeout_s = spec.timeout_seconds
            extra_env = spec.env
            source = "ucb_lineage"
            hypothesis = spec.description

        wave_num = self.archive.total_waves + 1
        seed = (wave_num * 1000003 + int(time.time())) & 0xFFFFFFFF
        wave_id = f"w{wave_num:04d}-{lineage_id}-{seed % 100000:05d}"
        wave_dir = self.state_dir / "waves" / wave_id
        wave_dir.mkdir(parents=True, exist_ok=True)
        result_json = wave_dir / "wave_result.json"

        subs = {
            "{wave_id}": wave_id,
            "{wave_dir}": str(wave_dir),
            "{result_json}": str(result_json),
            "{lineage_id}": lineage_id,
            "{family}": family,
            "{seed}": str(seed),
            "{root}": str(self.root),
            "{best_score}": str(self.archive.best_score if self.archive.best_score is not None else ""),
        }
        cmd = [
            _multi_replace(str(tok), subs)
            for tok in raw_cmd
        ]
        env = os.environ.copy()
        env.update({k: _multi_replace(str(v), subs) for k, v in extra_env.items()})
        env["RSI_WAVE_ID"] = wave_id
        env["RSI_LINEAGE_ID"] = lineage_id
        env["RSI_RESULT_JSON"] = str(result_json)
        env["RSI_SEED"] = str(seed)

        self._write_status(
            "RUNNING_WAVE",
            active_wave={
                "wave_id": wave_id, "lineage_id": lineage_id, "family": family,
                "source": source, "seed": seed, "started_at_utc": _utc_now(),
                "hypothesis": hypothesis[:160],
            },
            note=f"Executing {wave_id} ({source})",
        )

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
                # Allow executor to print single JSON object on final stdout line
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
        cand_score = parsed.get("candidate_score")
        if cand_score is not None:
            cand_score = float(cand_score)
        rec = self.archive.record_outcome(
            wave_id=wave_id,
            lineage_id=lineage_id,
            family=family,
            candidate_score=cand_score,
            is_full_cv=bool(parsed.get("is_full_cv", False)),
            verified=bool(parsed.get("verified", False)),
            elapsed_s=elapsed_s,
            seed=seed,
            artifact_path=parsed.get("artifact_path"),
            improved_items=parsed.get("improved_items"),
            worker_host=str(parsed.get("worker_host") or self.config.get("worker_host", "local")),
            error=err or parsed.get("error"),
            notes=str(parsed.get("notes") or hypothesis)[:240],
            source=source,
        )

        # Event-driven 0-second Scientist signaling
        if rec["kept"]:
            self._emit_scientist_signal("NEW_RECORD", rec, force=True)
        elif all_cooldown:
            self._emit_scientist_signal("ALL_COOLDOWN_NEED_PIVOT", rec, force=False)
        elif source.startswith("scientist:"):
            self._emit_scientist_signal("SCIENTIST_PROPOSAL_COMPLETED", rec, force=False)

        self._write_status(
            "READY_NEXT",
            active_wave=None,
            note=f"Last={wave_id} score={rec['candidate_score']} kept={rec['kept']} elapsed={rec['elapsed_s']}s",
        )
        return rec

    def run_forever(self, max_waves: Optional[int] = None) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        inter_wave_pause = float(self.config.get("inter_wave_pause_seconds", 2.0))
        yield_pause = float(self.config.get("yield_pause_seconds", 30.0))
        count = 0
        while max_waves is None or count < max_waves:
            res = self.run_one_wave()
            results.append(res)
            if res.get("action") == "yielded":
                if max_waves is not None:
                    break
                time.sleep(yield_pause)
                continue
            count += 1
            if max_waves is None or count < max_waves:
                time.sleep(inter_wave_pause)
        return results


def _multi_replace(text: str, mapping: Dict[str, str]) -> str:
    out = text
    for k, v in mapping.items():
        if k in out:
            out = out.replace(k, v)
    return out
