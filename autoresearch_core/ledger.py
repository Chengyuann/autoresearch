"""Single-source-of-truth experiment ledger, active UCB scheduler, and concise Packet compiler.

Design invariants:
- Append-only `events.jsonl` is the ONLY authoritative experiment state store.
- `NEXT_RESEARCH_PACKET.md` (<100 lines) is strictly compiled one-way from disk state.
- UCB + novelty prior + compute-cost penalty + stagnation demotion actually govern branch/proposal ranking.
- Stale in-flight runs older than `stale_in_flight_hours` are auto-reclassified as `STALE_INCOMPLETE`.
- Explicit formal-submission milestone warning prevents indefinite offline-only loops (`0/N` trap).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .evaluator import (
    compute_tier_score,
    evaluate_promotion_gate,
    select_audit_champion,
)
from .guardrails import (
    ALLOWED_CHURN_RECOVERY_CLASSES,
    run_all_discovery_guardrails,
)
from .knowledge import KnowledgeBase
from .models import (
    BranchConfig,
    ExperimentRecord,
    Proposal,
    SplitTier,
)


def compute_domain_evi(domain_scores: Dict[str, float]) -> Dict[str, float]:
    """Expected Value of Improvement weighting headroom (1 - s_d) and lagging-domain std gradient."""
    if not domain_scores:
        return {}
    mean_s = sum(domain_scores.values()) / len(domain_scores)
    out: Dict[str, float] = {}
    for dom, score in domain_scores.items():
        headroom = max(0.0, 1.0 - float(score))
        lag_bonus = 1.0 + 2.0 * max(0.0, mean_s - float(score))
        out[dom] = round(headroom * lag_bonus, 4)
    return out


def evaluate_frontier_status(
    records: Sequence[ExperimentRecord],
    spec: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Compare best formal public score against an external SOTA / open-frontier benchmark.

    Prevents agents from micro-polishing a dominated local minimum (e.g., grinding 168k -> 167.9k
    while a verified compliant public frontier already stands at 123,875).
    """
    ft = spec.get("frontier_target")
    if not isinstance(ft, dict) or ft.get("score") is None:
        return None
    target = float(ft["score"])
    direction = str(ft.get("direction", "max")).lower()
    if direction not in ("min", "max"):
        direction = "max"
    max_rel_lag = float(ft.get("max_relative_lag", 0.05))
    source = str(ft.get("source", "external_open_frontier"))

    public_recs = [r for r in records if r.formal_public_score is not None]
    if not public_recs:
        return {
            "target_score": target,
            "direction": direction,
            "source": source,
            "max_relative_lag": max_rel_lag,
            "best_public_score": None,
            "best_public_exp_id": None,
            "gap": None,
            "relative_lag": None,
            "beaten": False,
            "frontier_lag_locked": False,
        }

    if direction == "min":
        best = min(public_recs, key=lambda r: float(r.formal_public_score))
        best_val = float(best.formal_public_score)
        gap = round(best_val - target, 6)
        beaten = best_val < target
    else:
        best = max(public_recs, key=lambda r: float(r.formal_public_score))
        best_val = float(best.formal_public_score)
        gap = round(target - best_val, 6)
        beaten = best_val > target

    denom = max(abs(target), 1e-9)
    rel_lag = round(max(0.0, gap / denom), 4)
    return {
        "target_score": target,
        "direction": direction,
        "source": source,
        "max_relative_lag": max_rel_lag,
        "best_public_score": best_val,
        "best_public_exp_id": best.exp_id,
        "gap": gap,
        "relative_lag": rel_lag,
        "beaten": beaten,
        "frontier_lag_locked": rel_lag > max_rel_lag,
    }


def check_candidate_against_frontier(
    candidate_score: Optional[float],
    spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Pre-flight guard blocking formal submissions on candidates far behind external SOTA."""
    ft = spec.get("frontier_target")
    if candidate_score is None or not isinstance(ft, dict) or ft.get("score") is None:
        return {"allowed": True, "reason": "no_frontier_guard_applicable"}
    target = float(ft["score"])
    direction = str(ft.get("direction", "max")).lower()
    max_rel_lag = float(ft.get("max_relative_lag", 0.05))
    cand = float(candidate_score)
    gap = (cand - target) if direction == "min" else (target - cand)
    rel_lag = max(0.0, gap / max(abs(target), 1e-9))
    if rel_lag > max_rel_lag:
        return {
            "allowed": False,
            "reason": (
                f"blocked_frontier_lag: candidate_score={cand} lags frontier_target={target} "
                f"({direction}) by {rel_lag:.1%} > max_relative_lag={max_rel_lag:.1%}. "
                "Rebase onto the verified frontier before spending formal submission quota."
            ),
            "target_score": target,
            "direction": direction,
            "gap": round(gap, 6),
            "relative_lag": round(rel_lag, 4),
        }
    return {
        "allowed": True,
        "reason": "within_frontier_band",
        "target_score": target,
        "direction": direction,
        "gap": round(gap, 6),
        "relative_lag": round(rel_lag, 4),
    }


class ExperimentLedger:
    """Single-source-of-truth experiment DAG, UCB scheduler, and snapshot compiler."""

    def __init__(self, project_root: Path, state_dir_name: str = ".autoresearch") -> None:
        self.project_root = Path(project_root).resolve()
        self.state_dir = self.project_root / state_dir_name
        self.events_path = self.state_dir / "events.jsonl"
        self.spec_path = self.state_dir / "project_spec.json"
        self.proposals_path = self.state_dir / "proposals.json"
        self.graph_path = self.state_dir / "graph.json"
        self.gate_cache_path = self.state_dir / "gate_cache.json"
        self.packet_path = self.state_dir / "NEXT_RESEARCH_PACKET.md"

    def ensure_initialized(self, spec: Optional[Dict[str, Any]] = None) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if not self.events_path.exists():
            self.events_path.touch()
        if not self.proposals_path.exists():
            self.proposals_path.write_text(json.dumps({"proposals": []}, indent=2) + "\n", encoding="utf-8")
        if spec is not None and not self.spec_path.exists():
            self.spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def load_spec(self) -> Dict[str, Any]:
        if not self.spec_path.is_file():
            return {}
        return json.loads(self.spec_path.read_text(encoding="utf-8"))

    def append_record(self, record: ExperimentRecord) -> None:
        self.ensure_initialized()
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

    def load_records(self, stale_in_flight_hours: float = 48.0) -> List[ExperimentRecord]:
        """Load latest state per `exp_id` and expire stale `RUNNING` entries."""
        if not self.events_path.is_file():
            return []
        by_id: Dict[str, ExperimentRecord] = {}
        order: List[str] = []
        for line in self.events_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = ExperimentRecord.from_dict(json.loads(line))
            if rec.exp_id not in by_id:
                order.append(rec.exp_id)
            by_id[rec.exp_id] = rec

        cutoff = datetime.now(timezone.utc) - timedelta(hours=stale_in_flight_hours)
        records: List[ExperimentRecord] = []
        for eid in order:
            rec = by_id[eid]
            if rec.status == "RUNNING":
                try:
                    dt = datetime.fromisoformat(rec.created_at_utc)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    if dt < cutoff:
                        rec.status = "STALE_INCOMPLETE"
                except ValueError:
                    pass
            records.append(rec)
        return records

    def load_proposals(self) -> List[Proposal]:
        if not self.proposals_path.is_file():
            return []
        raw = json.loads(self.proposals_path.read_text(encoding="utf-8"))
        return [Proposal.from_dict(p) for p in raw.get("proposals", [])]

    def save_proposals(self, proposals: Sequence[Proposal]) -> None:
        self.ensure_initialized()
        payload = {"proposals": [p.to_dict() for p in proposals]}
        self.proposals_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def _branch_stats_and_ucb(
        self,
        records: Sequence[ExperimentRecord],
        spec: Dict[str, Any],
    ) -> Dict[str, Dict[str, Any]]:
        ucb_cfg = spec.get("ucb", {})
        c_exp = float(ucb_cfg.get("exploration_weight", 0.04))
        cost_pen = float(ucb_cfg.get("cost_penalty_per_hour", 0.01))
        branch_defs = {
            k: BranchConfig.from_dict({"name": k, **v})
            for k, v in spec.get("branches", {}).items()
        }
        # Only track declared branches (prevents single-node branch proliferation like b5..b27)
        names = list(branch_defs.keys())
        for r in records:
            if r.branch not in branch_defs and r.branch not in names:
                names.append(r.branch)

        completed_total = sum(1 for r in records if r.status == "COMPLETED")
        stats: Dict[str, Dict[str, Any]] = {}

        for bname in names:
            bcfg = branch_defs.get(bname, BranchConfig(name=bname, description="Undeclared branch"))
            b_recs = [r for r in records if r.branch == bname and r.status == "COMPLETED"]
            n_runs = len(b_recs)

            best_audit = None
            best_explore = None
            stagnation = 0
            running_best_audit = -1e9
            running_best_explore = -1e9
            avg_hours = sum(r.compute_hours for r in b_recs) / n_runs if n_runs else 0.5

            for r in b_recs:
                s_aud = compute_tier_score(r, SplitTier.AUDIT)
                s_exp = compute_tier_score(r, SplitTier.EXPLORE)
                if s_aud is not None and (best_audit is None or s_aud > best_audit):
                    best_audit = s_aud
                if s_exp is not None and (best_explore is None or s_exp > best_explore):
                    best_explore = s_exp
                # Track stagnation strictly within comparable split tier (never compare Audit vs Explore!)
                if s_aud is not None:
                    if s_aud > running_best_audit + 1e-6:
                        running_best_audit = s_aud
                        stagnation = 0
                    else:
                        stagnation += 1
                elif s_exp is not None:
                    if s_exp > running_best_explore + 1e-6:
                        running_best_explore = s_exp
                        stagnation = 0
                    else:
                        stagnation += 1

            base_val = best_audit if best_audit is not None else (best_explore if best_explore is not None else 0.0)
            explore_bonus = c_exp * math.sqrt(math.log(max(2, completed_total + 1)) / (n_runs + 1))
            stag_penalty = 0.05 * max(0, stagnation - bcfg.stagnation_limit + 1)
            ucb_score = round(base_val + explore_bonus + bcfg.novelty_prior - cost_pen * avg_hours - stag_penalty, 4)

            stagnated = stagnation >= bcfg.stagnation_limit
            hard_cut = bool(spec.get("hard_stagnation_cut", True))
            budget_locked = bool(stagnated and hard_cut)

            stats[bname] = {
                "description": bcfg.description,
                "runs": n_runs,
                "best_audit_score": best_audit,
                "best_explore_score": best_explore,
                "stagnation": stagnation,
                "stagnation_limit": bcfg.stagnation_limit,
                "stagnated": stagnated,
                "budget_locked": budget_locked,
                "budget_share_cap": 0.0 if budget_locked else 1.0,
                "ucb_score": ucb_score,
                "required_for_ensemble": bcfg.required_for_ensemble,
                "is_ensemble": bcfg.is_ensemble,
            }
        return stats

    def admit_proposal(self, proposal: Proposal, snapshot: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Enforce hard stagnation budget cut and pending-audit backpressure before launching a run."""
        snap = snapshot if snapshot is not None else self.build_snapshot()
        pending_audits = int(snap.get("pending_same_split_audits", 0))
        max_pending = int(snap.get("max_pending_audits", 3))
        backpressure = bool(snap.get("audit_backpressure", False))
        branch_stats = snap.get("branch_stats", {})
        b_info = branch_stats.get(proposal.branch, {})
        budget_locked = bool(b_info.get("budget_locked", False))

        # Recommend highest-UCB unlocked branch as fallback
        unlocked = [
            (bn, bs)
            for bn, bs in branch_stats.items()
            if not bs.get("budget_locked") and bn != proposal.branch
        ]
        unlocked.sort(key=lambda kv: -float(kv[1].get("ucb_score", 0.0)))
        suggested_branch = unlocked[0][0] if unlocked else None

        f_status = snap.get("frontier_status") or {}
        if f_status.get("frontier_lag_locked") and proposal.change_class not in (
            "frontier_rebase",
            "structural_pivot",
            "audit_certification",
        ):
            return {
                "admitted": False,
                "admission_status": "BLOCKED_FRONTIER_LAG",
                "reason": (
                    f"Best public score ({f_status.get('best_public_score')}) lags external frontier "
                    f"{f_status.get('target_score')} ({f_status.get('direction')}) by "
                    f"{float(f_status.get('relative_lag') or 0.0):.1%} > cap "
                    f"{float(f_status.get('max_relative_lag') or 0.05):.1%}. "
                    "Stop micro-polishing a dominated baseline and submit a `change_class='frontier_rebase'` "
                    "or `'structural_pivot'` proposal anchored to the verified frontier."
                ),
                "pending_same_split_audits": pending_audits,
                "max_pending_audits": max_pending,
                "branch_budget_locked": budget_locked,
                "frontier_lag_locked": True,
                "suggested_branch": suggested_branch,
            }

        dg = snap.get("discovery_guardrails") or {}
        churn = dg.get("code_churn") or {}
        if churn.get("blocked") and proposal.change_class not in (
            *ALLOWED_CHURN_RECOVERY_CLASSES,
            "frontier_rebase",
            "structural_pivot",
        ):
            return {
                "admitted": False,
                "admission_status": "BLOCKED_UNSCORED_CODE_CHURN",
                "reason": str(churn.get("reason") or "Unscored code churn exceeded threshold."),
                "pending_same_split_audits": pending_audits,
                "max_pending_audits": max_pending,
                "branch_budget_locked": budget_locked,
                "discovery_guardrails": dg,
                "suggested_branch": suggested_branch,
            }

        cv_lb = dg.get("cv_lb_divergence") or {}
        if cv_lb.get("diverged") and proposal.change_class not in (
            "validation_recalibration",
            "audit_certification",
            "structural_pivot",
            "frontier_rebase",
        ):
            return {
                "admitted": False,
                "admission_status": "BLOCKED_CV_LB_DIVERGENCE",
                "reason": (
                    f"Local CV ({cv_lb.get('latest_local_cv')}) diverged from Online LB "
                    f"({cv_lb.get('latest_online_lb')}) by abs_gap={cv_lb.get('abs_gap')} / "
                    f"rel_gap={cv_lb.get('rel_gap')}. Submit `change_class='validation_recalibration'` "
                    "to realign the validation split before routine tuning."
                ),
                "pending_same_split_audits": pending_audits,
                "max_pending_audits": max_pending,
                "branch_budget_locked": budget_locked,
                "discovery_guardrails": dg,
                "suggested_branch": suggested_branch,
            }

        if backpressure and proposal.change_class != "audit_certification":
            return {
                "admitted": False,
                "admission_status": "BLOCKED_AUDIT_BACKPRESSURE",
                "reason": (
                    f"{pending_audits} completed experiments are stuck in PENDING_SAME_SPLIT_AUDIT "
                    f"(cap={max_pending}). Certify an existing candidate on the frozen Tier-2 audit "
                    "split (`change_class='audit_certification'`) before opening new exploration."
                ),
                "pending_same_split_audits": pending_audits,
                "max_pending_audits": max_pending,
                "branch_budget_locked": budget_locked,
                "suggested_branch": suggested_branch,
            }

        if budget_locked and proposal.change_class not in ("structural_pivot", "audit_certification"):
            return {
                "admitted": False,
                "admission_status": "BLOCKED_STAGNATION_CUT",
                "reason": (
                    f"Branch '{proposal.branch}' hit hard stagnation cut "
                    f"(stagnation={b_info.get('stagnation')}/{b_info.get('stagnation_limit')}, "
                    "budget_share_cap=0.0). Pivot to an unlocked branch or submit a documented "
                    "`change_class='structural_pivot'`."
                ),
                "pending_same_split_audits": pending_audits,
                "max_pending_audits": max_pending,
                "branch_budget_locked": True,
                "suggested_branch": suggested_branch,
            }

        kb_conflict = KnowledgeBase(self.project_root).check_proposal_conflict(proposal.title)
        return {
            "admitted": True,
            "admission_status": "ADMITTED",
            "reason": "Passed audit backpressure, discovery guardrails, and hard stagnation budget checks.",
            "pending_same_split_audits": pending_audits,
            "max_pending_audits": max_pending,
            "branch_budget_locked": budget_locked,
            "kb_conflict_warning": kb_conflict["warning"] if kb_conflict.get("has_conflict") else "",
            "suggested_branch": suggested_branch,
        }

    @staticmethod
    def _gate_cache_key(
        rec: ExperimentRecord,
        parent: Optional[ExperimentRecord],
        domain_weights: Optional[Dict[str, float]],
        direction: str,
    ) -> str:
        payload = {
            "v": 2,
            "direction": direction,
            "domain_weights": domain_weights,
            "rec": {
                "exp_id": rec.exp_id,
                "parent_exp_id": rec.parent_exp_id,
                "narrow_pattern_hits": rec.narrow_pattern_hits,
                "ast_branches": rec.ast_branches,
                "splits": rec.splits,
            },
            "parent": (
                {
                    "exp_id": parent.exp_id,
                    "ast_branches": parent.ast_branches,
                    "splits": parent.splits,
                }
                if parent is not None
                else None
            ),
        }
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def build_snapshot(self) -> Dict[str, Any]:
        """Compile authoritative `graph.json` and concise `<100` line `NEXT_RESEARCH_PACKET.md`."""
        self.ensure_initialized()
        spec = self.load_spec()
        stale_h = float(spec.get("stale_in_flight_hours", 48.0))
        domain_weights = spec.get("domain_weights")
        metric_direction = str(spec.get("metric_direction", "max")).lower()
        if metric_direction not in ("max", "min"):
            metric_direction = "max"
        records = self.load_records(stale_in_flight_hours=stale_h)
        by_id = {r.exp_id: r for r in records}

        # P2-2: Reuse cached paired-bootstrap gate results for unchanged (rec, parent) pairs -> O(1) incremental
        old_cache: Dict[str, Dict[str, Any]] = {}
        if self.gate_cache_path.is_file():
            try:
                raw_c = json.loads(self.gate_cache_path.read_text(encoding="utf-8"))
                if isinstance(raw_c, dict):
                    old_cache = raw_c
            except Exception:
                old_cache = {}
        new_cache: Dict[str, Dict[str, Any]] = {}
        cache_dirty = False

        gate_by_id: Dict[str, Dict[str, Any]] = {}
        nodes_out: List[Dict[str, Any]] = []
        for rec in records:
            parent = by_id.get(rec.parent_exp_id) if rec.parent_exp_id else None
            ckey = self._gate_cache_key(rec, parent, domain_weights, metric_direction)
            cached = old_cache.get(ckey)
            if isinstance(cached, dict) and "gate" in cached:
                gate_info = cached
            else:
                gate_info = evaluate_promotion_gate(
                    rec, parent, domain_weights=domain_weights, direction=metric_direction,
                )
                cache_dirty = True
            new_cache[ckey] = gate_info
            gate_by_id[rec.exp_id] = gate_info

            exp_sp = rec.get_split(SplitTier.EXPLORE)
            aud_sp = rec.get_split(SplitTier.AUDIT)
            nodes_out.append({
                "exp_id": rec.exp_id,
                "parent_exp_id": rec.parent_exp_id,
                "branch": rec.branch,
                "git_commit": rec.git_commit[:8] if rec.git_commit else None,
                "status": rec.status,
                "failure_class": rec.failure_class,
                "explore_mean": round(exp_sp.mean_score, 4) if (exp_sp and exp_sp.mean_score is not None) else None,
                "audit_mean": round(aud_sp.mean_score, 4) if (aud_sp and aud_sp.mean_score is not None) else None,
                "audit_reg_score": compute_tier_score(rec, SplitTier.AUDIT, direction=metric_direction),
                "explore_reg_score": compute_tier_score(rec, SplitTier.EXPLORE, direction=metric_direction),
                "gate": gate_info["gate"],
                "compared_tier": gate_info["compared_tier"],
                "paired": gate_info["paired"],
                "delta_ast_branches": gate_info["delta_ast_branches"],
                "formal_public_score": rec.formal_public_score,
            })

        if cache_dirty or len(new_cache) != len(old_cache):
            tmp_c = self.gate_cache_path.with_suffix(".json.tmp")
            tmp_c.write_text(json.dumps(new_cache, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp_c.replace(self.gate_cache_path)

        audit_champion = select_audit_champion(records, gate_by_id, direction=metric_direction)

        # Best explore-only diagnostic (explicitly labeled non-champion)
        explore_candidates = [
            r for r in records
            if r.status == "COMPLETED"
            and compute_tier_score(r, SplitTier.EXPLORE, direction=metric_direction) is not None
            and not gate_by_id[r.exp_id]["gate"].startswith("BLOCKED_")
        ]
        explore_best = (
            min(explore_candidates, key=lambda r: float(compute_tier_score(r, SplitTier.EXPLORE, direction="min") or 1e18), default=None)
            if metric_direction == "min"
            else max(explore_candidates, key=lambda r: float(compute_tier_score(r, SplitTier.EXPLORE, direction="max") or -1e9), default=None)
        )

        # Domain EVI computed from Audit champion (or explore best if no audit yet)
        ref_node = audit_champion or explore_best
        ref_doms: Dict[str, float] = {}
        if ref_node:
            sp_ref = ref_node.get_split(SplitTier.AUDIT) or ref_node.get_split(SplitTier.EXPLORE)
            if sp_ref and sp_ref.domain_scores:
                ref_doms = sp_ref.domain_scores
        domain_evi = compute_domain_evi(ref_doms)

        # Branch stats with real UCB & stagnation
        branch_stats = self._branch_stats_and_ucb(records, spec)

        # Oracle union & hard unsolved core on explore split
        task_best: Dict[str, float] = {}
        for r in records:
            if r.status != "COMPLETED":
                continue
            sp = r.get_split(SplitTier.EXPLORE)
            if sp and sp.per_task:
                for tid, row in sp.per_task.items():
                    sc = float(row.get("score", 0.0))
                    if tid not in task_best or sc > task_best[tid]:
                        task_best[tid] = sc
        oracle_union = round(sum(task_best.values()) / len(task_best), 4) if task_best else None
        hard_unsolved = sorted(tid for tid, sc in task_best.items() if sc <= 0.0)

        # Pending same-split audit backpressure (prevents indefinite uncertified exploration)
        pending_same_split_audits = sum(
            1 for n in nodes_out
            if n["status"] == "COMPLETED" and n["gate"] == "PENDING_SAME_SPLIT_AUDIT"
        )
        max_pending_audits = int(spec.get("max_pending_audits", 3))
        audit_backpressure = pending_same_split_audits >= max_pending_audits

        # External SOTA / open-frontier lag guard
        frontier_status = evaluate_frontier_status(records, spec)
        frontier_lag_locked = bool(frontier_status and frontier_status.get("frontier_lag_locked"))

        # v0.8.0 Discovery-First guardrails (CV-LB divergence, unscored code churn, time-to-first-score)
        discovery_guardrails = run_all_discovery_guardrails(
            self.project_root,
            direction=metric_direction,
            max_commits_without_cv=int(spec.get("max_commits_without_cv", 5)),
            max_lines_without_cv=int(spec.get("max_lines_without_cv", 3000)),
            deadline_minutes=float(spec.get("first_score_deadline_minutes", 30.0)),
        )

        # Active proposals filtered strictly by unified `proposal_id` (fixes exp_id mismatch bug)
        completed_proposal_ids = {
            r.proposal_id for r in records if r.proposal_id and r.status == "COMPLETED"
        }
        completed_exp_ids = {r.exp_id for r in records if r.status == "COMPLETED"}
        ranked_proposals: List[Dict[str, Any]] = []
        for prop in self.load_proposals():
            if prop.status in ("COMPLETED", "PRUNED"):
                continue
            if prop.proposal_id in completed_proposal_ids or prop.proposal_id in completed_exp_ids:
                continue
            b_info = branch_stats.get(prop.branch, {})
            b_ucb = b_info.get("ucb_score", 0.0)
            stagnated = b_info.get("stagnated", False)
            budget_locked = b_info.get("budget_locked", False)
            evi_w = domain_evi.get(prop.target_domain, max(domain_evi.values(), default=0.25))
            roi = (prop.expected_gain / max(0.1, prop.estimated_hours)) * (0.5 + evi_w)
            priority = round(roi + 0.25 * b_ucb - (0.20 if stagnated else 0.0), 4)

            if frontier_lag_locked and prop.change_class not in ("frontier_rebase", "structural_pivot", "audit_certification"):
                admission_status = "BLOCKED_FRONTIER_LAG"
            elif audit_backpressure and prop.change_class != "audit_certification":
                admission_status = "BLOCKED_AUDIT_BACKPRESSURE"
            elif budget_locked and prop.change_class not in ("structural_pivot", "audit_certification"):
                admission_status = "BLOCKED_STAGNATION_CUT"
            else:
                admission_status = "ADMITTED"

            ranked_proposals.append({
                **prop.to_dict(),
                "branch_stagnated": stagnated,
                "branch_budget_locked": budget_locked,
                "admission_status": admission_status,
                "domain_evi": evi_w,
                "priority_score": priority,
            })
        ranked_proposals.sort(
            key=lambda x: (0 if x["admission_status"] == "ADMITTED" else 1, -x["priority_score"])
        )

        # Formal submission milestone check
        formal_used = sum(1 for r in records if r.formal_submission_ref)
        formal_budget = spec.get("formal_submission_budget_total")
        audit_verified_count = sum(1 for n in nodes_out if n["gate"] == "ELIGIBLE_AUDIT")
        milestone_warn = None
        if formal_budget and formal_used == 0 and audit_verified_count >= int(spec.get("first_submit_after_audits", 2)):
            milestone_warn = (
                f"0/{formal_budget} formal submissions used despite {audit_verified_count} "
                "Audit-verified candidates — schedule an end-to-end submission verification!"
            )

        snapshot = {
            "schema": "autoresearch-vnext-graph-v1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "project": spec.get("project_name", self.project_root.name),
            "audit_champion": (
                {
                    "exp_id": audit_champion.exp_id,
                    "git_commit": audit_champion.git_commit,
                    "audit_mean": audit_champion.get_split(SplitTier.AUDIT).mean_score,
                    "audit_reg_score": compute_tier_score(audit_champion, SplitTier.AUDIT),
                    "explore_mean": (
                        audit_champion.get_split(SplitTier.EXPLORE).mean_score
                        if audit_champion.get_split(SplitTier.EXPLORE)
                        else None
                    ),
                }
                if audit_champion
                else None
            ),
            "explore_best_diagnostic": (
                {
                    "exp_id": explore_best.exp_id,
                    "explore_mean": explore_best.get_split(SplitTier.EXPLORE).mean_score,
                }
                if explore_best
                else None
            ),
            "formal_submissions_used": formal_used,
            "formal_submission_budget_total": formal_budget,
            "milestone_warning": milestone_warn,
            "frontier_status": frontier_status,
            "discovery_guardrails": discovery_guardrails,
            "pending_same_split_audits": pending_same_split_audits,
            "max_pending_audits": max_pending_audits,
            "audit_backpressure": audit_backpressure,
            "domain_evi": domain_evi,
            "oracle_union_explore": oracle_union,
            "hard_unsolved_count": len(hard_unsolved),
            "hard_unsolved_sample": hard_unsolved[:10],
            "in_flight": [n for n in nodes_out if n["status"] == "RUNNING"],
            "branch_stats": branch_stats,
            "nodes": nodes_out,
            "ranked_proposals": ranked_proposals,
        }

        self.graph_path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self.packet_path.write_text(self.render_packet(snapshot), encoding="utf-8")
        return snapshot

    def render_packet(self, snap: Dict[str, Any]) -> str:
        """Render concise `<100` line packet for bounded-context agent ticks."""
        ac = snap.get("audit_champion")
        eb = snap.get("explore_best_diagnostic")
        lines = [
            f"# {snap['project']} — Research Packet",
            "",
            f"- **Updated (UTC)**: `{snap['generated_at_utc']}`",
            (
                f"- **Audit Champion (Tier-2)**: `{ac['exp_id']}` (`audit={ac['audit_mean']:.4f}`, "
                f"`reg={ac['audit_reg_score']:.4f}`, `git={str(ac.get('git_commit') or '-')[:8]}`)"
                if ac
                else "- **Audit Champion (Tier-2)**: `NONE (no candidate has passed Audit gate yet)`"
            ),
            (
                f"- **Explore Best (Tier-1 Diagnostic Only)**: `{eb['exp_id']}` (`explore={eb['explore_mean']:.4f}`)"
                if eb
                else "- **Explore Best (Tier-1 Diagnostic Only)**: `NONE`"
            ),
            f"- **Formal Submissions**: `{snap['formal_submissions_used']}/{snap.get('formal_submission_budget_total') or '?'}`"
            + (f" | **WARNING**: {snap['milestone_warning']}" if snap.get("milestone_warning") else ""),
            *(
                [
                    (
                        f"- **External Frontier Target**: `{snap['frontier_status']['target_score']}` "
                        f"({snap['frontier_status']['direction']}, `{snap['frontier_status']['source']}`) | "
                        f"Own Best Public: `{snap['frontier_status']['best_public_score']}` | "
                        f"Gap: `{snap['frontier_status']['gap']}` (`{float(snap['frontier_status']['relative_lag'] or 0.0):.1%}` lag)"
                        + (
                            " | **FRONTIER_LAG_LOCKED**: Rebase onto verified frontier before micro-polishing!"
                            if snap["frontier_status"].get("frontier_lag_locked")
                            else (" | **BEATEN**" if snap["frontier_status"].get("beaten") else "")
                        )
                    )
                ]
                if snap.get("frontier_status")
                else []
            ),
            (
                f"- **Audit Backpressure**: `ACTIVE` (`{snap['pending_same_split_audits']}/{snap['max_pending_audits']}` "
                "pending same-split audits — certify Tier-2 Audit before new exploration!)"
                if snap.get("audit_backpressure")
                else f"- **Pending Audits**: `{snap.get('pending_same_split_audits', 0)}/{snap.get('max_pending_audits', 3)}`"
            ),
            *(
                [
                    f"- **Discovery Guardrails**: `BLOCKED` ({', '.join(snap['discovery_guardrails'].get('blocking_reasons') or [])})"
                ]
                if snap.get("discovery_guardrails") and not snap["discovery_guardrails"].get("ok", True)
                else []
            ),
            f"- **Domain EVI**: `{snap['domain_evi']}` | **Explore Oracle Union**: `{snap['oracle_union_explore']}` (Unsolved: `{snap['hard_unsolved_count']}`)",
            "",
            "## Recent Experiments (Last 12)",
            "",
            "| Exp ID | Parent | Branch | Explore | Audit | Gate | Paired CI95 | ΔAST | LB |",
            "| :--- | :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: |",
        ]

        for n in snap["nodes"][-12:]:
            e_s = f"{n['explore_mean']:.4f}" if n["explore_mean"] is not None else "-"
            a_s = f"{n['audit_mean']:.4f}" if n["audit_mean"] is not None else "-"
            lb_s = f"{n['formal_public_score']:.4f}" if n["formal_public_score"] is not None else "-"
            d_ast = f"{n['delta_ast_branches']:+d}" if n["delta_ast_branches"] is not None else "-"
            p = n.get("paired")
            p_s = f"+{p['wins']}/-{p['losses']} [{p['ci95_low']:+.3f},{p['ci95_high']:+.3f}]" if p else "-"
            lines.append(
                f"| `{n['exp_id']}` | `{n['parent_exp_id'] or '-'}` | `{n['branch']}` | "
                f"`{e_s}` | `{a_s}` | `{n['gate']}` | `{p_s}` | `{d_ast}` | `{lb_s}` |"
            )

        lines.extend(["", "## Branch UCB & Stagnation", ""])
        for bname, bs in sorted(snap["branch_stats"].items(), key=lambda kv: -kv[1]["ucb_score"])[:8]:
            flag = "STAGNATION_LOCKED" if bs.get("budget_locked") else ("STAGNATED" if bs["stagnated"] else "ACTIVE")
            lines.append(
                f"- `{bname}` ({flag}, cap=`{bs.get('budget_share_cap', 1.0):.1f}`): runs=`{bs['runs']}`, ucb=`{bs['ucb_score']:.4f}`, "
                f"audit=`{bs['best_audit_score']}`, explore=`{bs['best_explore_score']}`, stag=`{bs['stagnation']}`"
            )

        lines.extend(["", "## Next Proposals (Ranked by Admission + EVI + UCB)", ""])
        if snap["ranked_proposals"]:
            for idx, p in enumerate(snap["ranked_proposals"][:5], 1):
                adm = p.get("admission_status", "ADMITTED")
                lines.append(
                    f"{idx}. `{p['proposal_id']}` [{adm}] [{p['branch']} / {p['target_domain']}] "
                    f"priority=`{p['priority_score']}` (~{p['estimated_hours']}h): {p['title']}"
                )
        else:
            lines.append("- No open proposals queued.")

        lines.append("")
        return "\n".join(lines)
