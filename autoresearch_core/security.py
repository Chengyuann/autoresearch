"""Security, provenance, frozen-contract verification, and quota controls.

Distilled from the best safety controls across all three production frameworks:
- Frozen evaluator / split file SHA-256 verification
- Sensitive-field & private-key scanning before archiving or logging
- Mandatory Git commit binding & clean-tree verification before formal submission
- Per-run cryptographically salted task anonymization for score-only blind tiers
- Quota & concurrency guard with milestone-enforced formal submission checks
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import secrets
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Tuple


SENSITIVE_KEYS = frozenset({
    "access_token",
    "accesstoken",
    "refresh_token",
    "refreshtoken",
    "api_key",
    "apikey",
    "client_secret",
    "app_secret",
    "appsecret",
    "password",
    "authorization",
    "kaggle_key",
    "kaggle_api_token",
    "private_key",
    "secret_key",
    "transfer_key",
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_files(project_root: Path, expected_hashes: Mapping[str, str]) -> List[str]:
    """Verify protected evaluator/split files match frozen SHA-256 digests.

    Returns a list of violation descriptions (empty list means verified).
    """
    violations: List[str] = []
    root_resolved = project_root.resolve()
    for rel_path, expected in expected_hashes.items():
        target = (root_resolved / rel_path).resolve()
        if not target.is_relative_to(root_resolved):
            violations.append(f"Protected path escapes project root: {rel_path}")
            continue
        if not target.is_file():
            violations.append(f"Missing protected file: {rel_path}")
            continue
        actual = sha256_file(target)
        if actual != expected:
            violations.append(
                f"Frozen file modified: {rel_path} (expected={expected[:12]}, actual={actual[:12]})"
            )
    return violations


def scan_sensitive_payload(value: Any, path: str = "$") -> List[str]:
    """Recursively scan JSON-like payloads for accidental credential or private-key leakage."""
    findings: List[str] = []
    if isinstance(value, dict):
        for k, v in value.items():
            key_lower = str(k).lower()
            child_path = f"{path}.{k}"
            if key_lower in SENSITIVE_KEYS and v not in (None, "", False):
                findings.append(f"Sensitive key with non-empty value at {child_path}")
            findings.extend(scan_sensitive_payload(v, child_path))
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            findings.extend(scan_sensitive_payload(item, f"{path}[{idx}]"))
    elif isinstance(value, str):
        if "-----BEGIN " in value and "PRIVATE KEY-----" in value:
            findings.append(f"Private key material detected at {path}")
    return findings


def anonymize_task_id(task_id: str, run_salt: Optional[str] = None) -> Tuple[str, str]:
    """Return `(anon_id, run_salt)` using a fresh per-run random salt.

    Avoids fixed public prefixes that would allow a same-privilege agent to invert hashes.
    """
    salt = run_salt or secrets.token_hex(16)
    digest = hashlib.sha256(f"{salt}:{task_id}".encode("utf-8")).hexdigest()[:16]
    return f"anon_{digest}", salt


@dataclass
class GitSnapshot:
    is_git_repo: bool
    commit_sha: Optional[str]
    is_clean: bool
    branch: Optional[str]
    dirty_files: List[str]


def inspect_git_snapshot(project_root: Path) -> GitSnapshot:
    """Inspect current Git commit SHA and working-tree cleanliness."""
    def _git(*args: str) -> Tuple[int, str]:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=str(project_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=10,
            )
            return proc.returncode, proc.stdout.strip()
        except Exception:
            return 1, ""

    rc_top, _ = _git("rev-parse", "--is-inside-work-tree")
    if rc_top != 0:
        return GitSnapshot(False, None, False, None, [])
    rc_sha, sha = _git("rev-parse", "HEAD")
    rc_br, branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    rc_st, status_out = _git("status", "--porcelain")
    if rc_st != 0:
        dirty = ["<git-status-failed>"]
    else:
        dirty = [ln.strip() for ln in status_out.splitlines() if ln.strip()]
    return GitSnapshot(
        is_git_repo=True,
        commit_sha=sha if rc_sha == 0 else None,
        is_clean=len(dirty) == 0,
        branch=branch if rc_br == 0 else None,
        dirty_files=dirty,
    )


def require_clean_git_snapshot(project_root: Path) -> GitSnapshot:
    """Enforce that formal submissions and certified checkpoints map to a clean Git commit."""
    snap = inspect_git_snapshot(project_root)
    if not snap.is_git_repo or not snap.commit_sha:
        raise RuntimeError(f"Git repository with at least one commit is required in {project_root}")
    if not snap.is_clean:
        sample = ", ".join(snap.dirty_files[:5])
        raise RuntimeError(f"Dirty working tree blocks formal submission/checkpoint: {sample}")
    return snap


@dataclass
class QuotaDecision:
    allowed: bool
    reason: str
    fallback_mode: Optional[str] = None


def check_submission_quota(
    *,
    daily_used: int,
    daily_cap: int,
    total_used: int,
    total_cap: Optional[int],
    active_gpu_slots: int,
    max_gpu_slots: int,
    free_gpu_seconds: Optional[float] = None,
    min_gpu_seconds_required: float = 0.0,
) -> QuotaDecision:
    """Deterministic pre-flight check for formal submissions & GPU scheduling."""
    if daily_used >= daily_cap:
        return QuotaDecision(False, f"Daily formal submission cap reached ({daily_used}/{daily_cap})")
    if total_cap is not None and total_used >= total_cap:
        return QuotaDecision(False, f"Total competition submission cap reached ({total_used}/{total_cap})")
    if active_gpu_slots >= max_gpu_slots:
        return QuotaDecision(
            False,
            f"GPU concurrency cap reached ({active_gpu_slots}/{max_gpu_slots})",
            fallback_mode="cpu_orthogonal_branch",
        )
    if free_gpu_seconds is not None and free_gpu_seconds < min_gpu_seconds_required:
        return QuotaDecision(
            False,
            f"Insufficient free GPU quota ({free_gpu_seconds:.1f}s < {min_gpu_seconds_required:.1f}s)",
            fallback_mode="cpu_orthogonal_branch",
        )
    return QuotaDecision(True, "Quota checks passed")


def seal_artifact_manifest(project_root: Path, relative_files: List[str]) -> Dict[str, Any]:
    """Build a credential-scrubbed SHA-256 manifest for reviewed artifacts."""
    root_resolved = project_root.resolve()
    entries: Dict[str, Dict[str, Any]] = {}
    for rel in relative_files:
        p = (root_resolved / rel).resolve()
        if p.is_symlink() or not p.is_relative_to(root_resolved) or not p.is_file():
            raise ValueError(f"Invalid artifact path: {rel}")
        if p.suffix.lower() == ".json":
            payload = json.loads(p.read_text(encoding="utf-8"))
            leaks = scan_sensitive_payload(payload)
            if leaks:
                raise ValueError(f"Sensitive material found in {rel}: {leaks[0]}")
        entries[rel] = {
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }
    return {"artifact_count": len(entries), "files": entries}
