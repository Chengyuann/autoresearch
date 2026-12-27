"""Async background job supervisor for long-running autonomous research steps.

Core invariants:
- Exclusive file lock across job state mutations
- Per-resource mutual exclusion (rejects duplicate live jobs on the same resource)
- Job-ID idempotency (re-invoking an existing job_id returns its stored record, never re-runs)
- Bounded wall-clock timeout with process-group termination and NO blind auto-retry
- Explicit failure classification (`TRANSIENT_INFRA`, `CODE_OR_CONTRACT`, `METHOD_FAILURE`)
- Automatic append-only job lifecycle event emission (eliminates manual ledger drift)
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence

from .models import FailureClass


WATCHER_TOKENS = (
    "observe",
    "observer",
    "progress",
    "watch",
    "watcher",
    "poll",
    "poller",
    "monitor",
    "heartbeat",
    "tail -f",
)

TEST_TOKENS = (
    "pytest",
    "unittest",
    "cpu-tests",
    "unit-test",
    "integration-test",
    "full-tests",
    "regression-test",
)

IO_TOKENS = (
    "kaggle-io",
    "transfer",
    "upload",
    "download",
    "submit",
    "sync",
    "fetch",
)


def classify_job_kind(
    job_id: str,
    resource: str,
    command: Sequence[str],
    title: str = "",
) -> str:
    """Classify a job into `watcher`, `test`, `io`, or `compute`.

    Used both to block wasteful long-running polling/watcher daemons and to compute
    Effective Compute Ratio (ECR) in `autoresearch bench`.
    """
    joined_meta = f"{job_id} {resource} {title}".lower()
    joined_cmd = " ".join(str(c) for c in command).lower()
    full = f"{joined_meta} {joined_cmd}"

    if any(tok in joined_meta for tok in WATCHER_TOKENS) or "tail -f" in joined_cmd:
        return "watcher"
    if any(tok in full for tok in TEST_TOKENS):
        return "test"
    if any(tok in joined_meta for tok in IO_TOKENS):
        return "io"
    return "compute"


TRANSIENT_KEYWORDS = (
    "connection reset",
    "timed out",
    "timeout",
    "temporarily unavailable",
    "rate limit",
    "429",
    "502 bad gateway",
    "503 service unavailable",
    "504 gateway",
    "maximum weekly gpu quota",
    "cuda out of memory",
)

CODE_ERROR_KEYWORDS = (
    "syntaxerror",
    "importerror",
    "modulenotfounderror",
    "keyerror",
    "typeerror",
    "attributeerror",
    "filenotfounderror",
    "schema",
    "assertionerror",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def classify_failure(exit_code: Optional[int], timed_out: bool, log_tail: str) -> str:
    """Classify non-zero job exit into actionable failure classes."""
    if not timed_out and exit_code == 0:
        return FailureClass.NONE.value
    low = log_tail.lower()
    if timed_out or any(k in low for k in TRANSIENT_KEYWORDS):
        return FailureClass.TRANSIENT_INFRA.value
    if any(k in low for k in CODE_ERROR_KEYWORDS):
        return FailureClass.CODE_OR_CONTRACT.value
    return FailureClass.METHOD_REFUTED.value


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class JobSupervisor:
    """File-locked detached job runner with automatic event logging."""

    def __init__(self, project_root: Path, state_dir_name: str = ".autoresearch") -> None:
        self.project_root = Path(project_root).resolve()
        self.state_dir = self.project_root / state_dir_name
        self.jobs_dir = self.state_dir / "jobs"
        self.lock_path = self.jobs_dir / ".jobs.lock"
        self.events_path = self.state_dir / "job_events.jsonl"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def locked(self) -> Iterator[None]:
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _job_file(self, job_id: str) -> Path:
        safe_id = "".join(c for c in job_id if c.isalnum() or c in "-_.")
        if not safe_id or safe_id != job_id:
            raise ValueError(f"Invalid job_id (alphanumeric, '-', '_', '.' only): {job_id!r}")
        return self.jobs_dir / f"{safe_id}.json"

    def _log_file(self, job_id: str) -> Path:
        return self.jobs_dir / f"{job_id}.output.log"

    def _save_job(self, record: Dict[str, Any]) -> None:
        path = self._job_file(record["job_id"])
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)

    def _append_event(self, event: Dict[str, Any]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _refresh_liveness(self, record: Dict[str, Any]) -> Dict[str, Any]:
        if record.get("status") in ("starting", "running"):
            pid = record.get("runner_pid")
            child_pid = record.get("child_pid")
            if pid is None:
                # Stale starting state where runner never launched (e.g. crash between save and Popen)
                created_raw = record.get("created_at_utc")
                stale = False
                if created_raw:
                    try:
                        age_s = (datetime.now(timezone.utc) - datetime.fromisoformat(created_raw)).total_seconds()
                        stale = age_s > 60.0
                    except ValueError:
                        stale = False
                if stale:
                    record["status"] = "failed"
                    record["failure_class"] = FailureClass.TRANSIENT_INFRA.value
                    record["failure_reason"] = "Runner process never spawned (stale starting state)"
                    record["finished_at_utc"] = utc_now_iso()
                    self._save_job(record)
                    self._append_event({
                        "at_utc": utc_now_iso(),
                        "event": "job_finished",
                        "job_id": record.get("job_id"),
                        "resource": record.get("resource"),
                        "job_kind": record.get("job_kind", "compute"),
                        "exp_id": record.get("exp_id"),
                        "status": "failed",
                        "exit_code": None,
                        "failure_class": FailureClass.TRANSIENT_INFRA.value,
                        "elapsed_seconds": 0.0,
                    })
            elif not _pid_alive(pid):
                if child_pid and _pid_alive(child_pid):
                    # Child is still occupying the hardware resource -> keep mutex held until child exits!
                    record["status"] = "running"
                    record["failure_reason"] = "Runner exited while child_pid is still alive; holding resource mutex"
                    self._save_job(record)
                else:
                    record["status"] = "failed"
                    record["failure_class"] = FailureClass.TRANSIENT_INFRA.value
                    record["failure_reason"] = "Runner process disappeared unexpectedly"
                    record["finished_at_utc"] = utc_now_iso()
                    self._save_job(record)
                    self._append_event({
                        "at_utc": utc_now_iso(),
                        "event": "job_finished",
                        "job_id": record.get("job_id"),
                        "resource": record.get("resource"),
                        "job_kind": record.get("job_kind", "compute"),
                        "exp_id": record.get("exp_id"),
                        "status": "failed",
                        "exit_code": None,
                        "failure_class": FailureClass.TRANSIENT_INFRA.value,
                        "elapsed_seconds": 0.0,
                    })
        return record

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        path = self._job_file(job_id)
        if not path.is_file():
            return None
        rec = json.loads(path.read_text(encoding="utf-8"))
        return self._refresh_liveness(rec)

    def list_jobs(self) -> List[Dict[str, Any]]:
        jobs: List[Dict[str, Any]] = []
        for p in sorted(self.jobs_dir.glob("*.json")):
            if p.name.endswith(".tmp"):
                continue
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
                jobs.append(self._refresh_liveness(rec))
            except Exception:
                continue
        jobs.sort(key=lambda x: x.get("created_at_utc", ""), reverse=True)
        return jobs

    def start(
        self,
        *,
        job_id: str,
        resource: str,
        command: List[str],
        title: str = "background-job",
        timeout_seconds: int = 7200,
        exp_id: Optional[str] = None,
        detached: bool = True,
        job_kind: Optional[str] = None,
        allow_watcher: bool = False,
    ) -> Dict[str, Any]:
        """Register and launch a bounded job with ID idempotency, resource mutex, and watcher guard."""
        if not resource.strip():
            raise ValueError("resource must be non-empty")
        if not command:
            raise ValueError("command must be non-empty")

        resolved_kind = job_kind or classify_job_kind(job_id, resource, command, title)
        if resolved_kind == "watcher" and not allow_watcher:
            return {
                "action": "blocked_watcher_job",
                "job_kind": resolved_kind,
                "reason": (
                    "Long-running watcher/polling jobs consume background slots without producing "
                    "research signal. Rely on native job_finished events or pass allow_watcher=True explicitly."
                ),
            }

        with self.locked():
            existing = self.get(job_id)
            if existing is not None:
                return {"action": "existing_idempotent", "job": existing}

            for other in self.list_jobs():
                if other.get("resource") == resource and other.get("status") in ("starting", "running"):
                    return {
                        "action": "blocked_resource_busy",
                        "active_job_id": other["job_id"],
                        "job": other,
                    }

            record: Dict[str, Any] = {
                "job_id": job_id,
                "resource": resource,
                "job_kind": resolved_kind,
                "title": title,
                "exp_id": exp_id,
                "command": command,
                "timeout_seconds": int(timeout_seconds),
                "status": "starting",
                "runner_pid": None,
                "child_pid": None,
                "exit_code": None,
                "failure_class": FailureClass.NONE.value,
                "failure_reason": "",
                "created_at_utc": utc_now_iso(),
                "started_at_utc": None,
                "finished_at_utc": None,
                "log_path": str(self._log_file(job_id)),
            }
            self._save_job(record)

            if detached:
                runner_cmd = [
                    sys.executable,
                    "-m",
                    "autoresearch_core.cli",
                    "job",
                    "_run",
                    "--root",
                    str(self.project_root),
                    "--id",
                    job_id,
                ]
                try:
                    proc = subprocess.Popen(
                        runner_cmd,
                        cwd=str(self.project_root),
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                except Exception as exc:
                    record["status"] = "failed"
                    record["failure_class"] = FailureClass.TRANSIENT_INFRA.value
                    record["failure_reason"] = f"Failed to spawn detached runner: {exc}"
                    record["finished_at_utc"] = utc_now_iso()
                    self._save_job(record)
                    self._append_event({
                        "at_utc": utc_now_iso(),
                        "event": "job_finished",
                        "job_id": job_id,
                        "resource": resource,
                        "job_kind": resolved_kind,
                        "exp_id": exp_id,
                        "status": "failed",
                        "exit_code": 127,
                        "failure_class": FailureClass.TRANSIENT_INFRA.value,
                        "elapsed_seconds": 0.0,
                    })
                    return {"action": "spawn_failed", "job": record, "error": str(exc)}
                record["runner_pid"] = proc.pid
                self._save_job(record)
                self._append_event({
                    "at_utc": utc_now_iso(),
                    "event": "job_started",
                    "job_id": job_id,
                    "resource": resource,
                    "job_kind": resolved_kind,
                    "exp_id": exp_id,
                })
                return {"action": "started", "job": record}

        # Synchronous execution path (for tests or short local steps)
        final_rec = self.run_registered(job_id)
        return {"action": "completed_sync", "job": final_rec}

    def run_registered(self, job_id: str) -> Dict[str, Any]:
        """Execute a registered job in its own process group with bounded timeout."""
        with self.locked():
            record = self.get(job_id)
            if record is None:
                raise KeyError(f"Unknown job_id: {job_id}")
            if record.get("status") != "starting":
                # Atomic state-transition guard: prevent double execution of running/terminal jobs (P1-9)
                return record
            record["status"] = "running"
            record["runner_pid"] = os.getpid()
            record["started_at_utc"] = utc_now_iso()
            self._save_job(record)
            cmd = list(record["command"])
            timeout_s = int(record["timeout_seconds"])
            log_path = Path(record["log_path"])

        timed_out = False
        exit_code: Optional[int] = None
        spawn_error: Optional[str] = None
        t0 = time.monotonic()

        with log_path.open("w", encoding="utf-8") as log_f:
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.project_root),
                    stdin=subprocess.DEVNULL,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            except Exception as exc:
                spawn_error = f"Failed to launch command: {exc}"
                log_f.write(spawn_error + "\n")
                exit_code = 127
                proc = None

            if proc is not None:
                with self.locked():
                    rec_live = self.get(job_id) or {}
                    rec_live["child_pid"] = proc.pid
                    self._save_job(rec_live)

                try:
                    exit_code = proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except OSError:
                            pass
                    exit_code = proc.returncode if proc.returncode is not None else 124

        elapsed_s = round(time.monotonic() - t0, 2)
        log_tail = ""
        if log_path.is_file():
            raw = log_path.read_text(encoding="utf-8", errors="replace")
            log_tail = raw[-4000:]

        fail_cls = FailureClass.CODE_OR_CONTRACT.value if spawn_error else classify_failure(exit_code, timed_out, log_tail)
        status = (
            "failed"
            if spawn_error
            else ("succeeded" if (not timed_out and exit_code == 0) else ("timed_out" if timed_out else "failed"))
        )

        with self.locked():
            record = self.get(job_id) or {}
            record["status"] = status
            record["exit_code"] = exit_code
            record["elapsed_seconds"] = elapsed_s
            record["failure_class"] = fail_cls
            record["failure_reason"] = (
                spawn_error
                if spawn_error
                else (
                    f"Timed out after {timeout_s}s"
                    if timed_out
                    else ("" if exit_code == 0 else f"Exit code {exit_code} ({fail_cls})")
                )
            )
            record["finished_at_utc"] = utc_now_iso()
            self._save_job(record)
            self._append_event({
                "at_utc": utc_now_iso(),
                "event": "job_finished",
                "job_id": job_id,
                "resource": record.get("resource"),
                "job_kind": record.get("job_kind", "compute"),
                "exp_id": record.get("exp_id"),
                "status": status,
                "exit_code": exit_code,
                "failure_class": fail_cls,
                "elapsed_seconds": elapsed_s,
            })
            return record

    def prune_old_logs(self, keep_days: int = 7) -> int:
        """Delete terminal job output logs older than `keep_days` to prevent disk bloat."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=keep_days)
        removed = 0
        with self.locked():
            for job in self.list_jobs():
                if job.get("status") not in ("succeeded", "failed", "timed_out"):
                    continue
                fin = job.get("finished_at_utc")
                if not fin:
                    continue
                try:
                    fin_dt = datetime.fromisoformat(fin)
                except ValueError:
                    continue
                if fin_dt < cutoff:
                    lp = Path(job.get("log_path", ""))
                    if lp.is_file():
                        lp.unlink()
                        removed += 1
        return removed
