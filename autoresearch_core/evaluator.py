"""Anti-overfitting evaluation engine, AST static auditor, and strict same-tier gates.

Designed to prevent adaptive overfitting and cross-split ranking inversions:
1. Strict Same-Tier Comparability:
   - `explore` is compared ONLY against `explore`.
   - `audit` is compared ONLY against `audit`.
   - Parent-child promotion uses ONLY the highest common completed split; if missing,
     returns `PENDING_SAME_SPLIT_AUDIT` (never compares child explore vs parent audit).
   - Global champion strictly requires a completed `audit`-tier evaluation.
2. Stratified Equal-Weight Paired Bootstrap:
   - Resamples within each domain separately so multi-domain official equal-weight scoring
     is preserved even when domain task counts differ (e.g. 30/60/60).
3. True AST Docstring Stripping & Configurable Pattern Checks:
   - Removes actual AST docstring nodes before scanning for narrow overfit patterns.
"""
from __future__ import annotations

import ast
from collections import defaultdict
import hashlib
import random
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .models import ExperimentRecord, SplitResult, SplitTier


def _strip_docstrings_and_comments(tree: ast.AST, raw_src: str) -> str:
    """Return AST-unparsed or comment/docstring-free source representation for pattern auditing."""
    docstring_lines: set = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_node = node.body[0]
                start = getattr(doc_node, "lineno", 0)
                end = getattr(doc_node, "end_lineno", start)
                for ln in range(start, end + 1):
                    docstring_lines.add(ln)

    cleaned: List[str] = []
    for idx, line in enumerate(raw_src.splitlines(), start=1):
        if idx in docstring_lines:
            continue
        cleaned.append(line.split("#", 1)[0])
    return "\n".join(cleaned)


def audit_python_source(
    src: str,
    *,
    parent_src: Optional[str] = None,
    narrow_patterns: Sequence[str] = (),
    public_corpus_blob: Optional[str] = None,
    min_corpus_support: int = 5,
    ignore_literal_words: Iterable[str] = (),
) -> Dict[str, Any]:
    """Compute AST branch complexity, docstring-free narrow pattern hits, and corpus support."""
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return {
            "parse_ok": False,
            "error": str(exc),
            "ast_branches": None,
            "delta_ast_branches": None,
            "narrow_pattern_hits": 0,
            "low_support_literals": 0,
            "source_sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(),
        }

    def _profile(ast_tree: ast.AST, text: str) -> Tuple[int, set]:
        branches = 0
        literals: set = set()
        for node in ast.walk(ast_tree):
            if isinstance(node, (ast.If, ast.IfExp)):
                branches += 1
            elif isinstance(node, ast.BoolOp):
                branches += max(1, len(node.values) - 1)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                val = node.value.strip().lower()
                if 4 <= len(val) <= 48 and re.fullmatch(r"[a-z0-9][a-z0-9 \-_]+[a-z0-9]", val):
                    literals.add(val)
        return branches, literals

    ast_branches, str_literals = _profile(tree, src)
    code_clean = _strip_docstrings_and_comments(tree, src)
    narrow_hits = sum(1 for pat in narrow_patterns if re.search(pat, code_clean, flags=re.I))

    delta_branches: Optional[int] = None
    low_support = 0
    low_support_samples: List[str] = []

    if parent_src is not None:
        try:
            p_tree = ast.parse(parent_src)
            p_branches, p_literals = _profile(p_tree, parent_src)
            delta_branches = ast_branches - p_branches
            added = sorted(str_literals - p_literals)
            if public_corpus_blob is not None and added:
                corpus_low = public_corpus_blob.lower()
                ignore_set = {w.lower() for w in ignore_literal_words}
                for lit in added:
                    if set(lit.split()) & ignore_set:
                        continue
                    hits = corpus_low.count(lit)
                    if hits < min_corpus_support:
                        low_support += 1
                        if len(low_support_samples) < 8:
                            low_support_samples.append(f"{lit}({hits})")
        except SyntaxError:
            pass

    return {
        "parse_ok": True,
        "lines": len(src.splitlines()),
        "ast_branches": ast_branches,
        "delta_ast_branches": delta_branches,
        "narrow_pattern_hits": narrow_hits,
        "low_support_literals": low_support,
        "low_support_samples": low_support_samples,
        "source_sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(),
    }


def stratified_paired_bootstrap(
    cand_per_task: Dict[str, Dict[str, Any]],
    parent_per_task: Dict[str, Dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    domain_weights: Optional[Dict[str, float]] = None,
    direction: str = "max",
) -> Optional[Dict[str, Any]]:
    """Domain-stratified equal-weight paired bootstrap vs parent.

    Preserves official multi-domain equal-weight evaluation even when domains have
    unequal task counts (e.g. 30 ALF / 60 WS / 60 HP).
    Positive `weighted_delta` ALWAYS indicates candidate improved over parent
    regardless of whether `direction` is `"max"` or `"min"`.
    """
    if direction not in ("max", "min"):
        raise ValueError(f"Unsupported direction: {direction}")
    common = sorted(set(cand_per_task) & set(parent_per_task))
    if not common:
        return None

    by_domain: Dict[str, List[float]] = defaultdict(list)
    wins = losses = ties = 0
    for tid in common:
        c_row = cand_per_task[tid]
        p_row = parent_per_task[tid]
        dom = str(c_row.get("domain") or p_row.get("domain") or "default")
        raw_diff = float(c_row["score"]) - float(p_row["score"])
        diff = (-raw_diff) if direction == "min" else raw_diff
        by_domain[dom].append(diff)
        if diff > 1e-6:
            wins += 1
        elif diff < -1e-6:
            losses += 1
        else:
            ties += 1

    domains = sorted(by_domain.keys())
    if domain_weights:
        w_raw = {d: float(domain_weights.get(d, 0.0)) for d in domains}
        w_sum = sum(w_raw.values()) or 1.0
        weights = {d: w_raw[d] / w_sum for d in domains}
    else:
        weights = {d: 1.0 / len(domains) for d in domains}

    point_delta = sum(
        weights[d] * (sum(by_domain[d]) / len(by_domain[d]))
        for d in domains
    )

    if wins == 0 and losses == 0:
        return {
            "n": len(common),
            "domains": len(domains),
            "wins": 0,
            "ties": ties,
            "losses": 0,
            "weighted_delta": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
        }

    rng = random.Random(seed)
    boot_vals: List[float] = []
    for _ in range(n_boot):
        acc = 0.0
        for d in domains:
            diffs_d = by_domain[d]
            k = len(diffs_d)
            acc += weights[d] * (sum(diffs_d[rng.randrange(k)] for _ in range(k)) / k)
        boot_vals.append(acc)
    boot_vals.sort()
    ci_lo = boot_vals[int(0.025 * n_boot)]
    ci_hi = boot_vals[int(0.975 * n_boot)]

    return {
        "n": len(common),
        "domains": len(domains),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "weighted_delta": round(point_delta, 6),
        "ci95_low": round(ci_lo, 6),
        "ci95_high": round(ci_hi, 6),
    }


def compute_tier_score(
    record: ExperimentRecord,
    tier: SplitTier,
    *,
    std_penalty: float = 0.02,
    gen_gap_penalty: float = 0.20,
    rule_penalty: float = 0.005,
    direction: str = "max",
) -> Optional[float]:
    """Compute regularized score strictly within ONE split tier (never cross-tier)."""
    if direction not in ("max", "min"):
        raise ValueError(f"Unsupported direction: {direction}")
    sp = record.get_split(tier)
    if not sp or not sp.complete or sp.mean_score is None:
        return None
    mean_s = float(sp.mean_score)
    std_s = float(sp.cross_domain_std) if sp.cross_domain_std is not None else 0.0

    # Generalization gap is measured against explore split when evaluating audit/lockbox
    gen_gap = 0.0
    if tier in (SplitTier.AUDIT, SplitTier.LOCKBOX):
        exp_sp = record.get_split(SplitTier.EXPLORE)
        if exp_sp and exp_sp.complete and exp_sp.mean_score is not None:
            if direction == "min":
                gen_gap = max(0.0, mean_s - float(exp_sp.mean_score))
            else:
                gen_gap = max(0.0, float(exp_sp.mean_score) - mean_s)

    pen_rules = float(record.narrow_pattern_hits + record.low_support_literals)
    penalty = gen_gap_penalty * gen_gap + std_penalty * std_s + rule_penalty * pen_rules
    if direction == "min":
        return round(mean_s + penalty, 6)
    return round(mean_s - penalty, 6)


def evaluate_promotion_gate(
    cand: ExperimentRecord,
    parent: Optional[ExperimentRecord],
    *,
    min_ci95_low_for_complexity_add: float = -0.005,
    domain_weights: Optional[Dict[str, float]] = None,
    direction: str = "max",
) -> Dict[str, Any]:
    """Strict same-tier promotion decision vs parent.

    Guarantees that a candidate NEVER passes by comparing its `explore` score against
    its parent's harder `audit` score, and never bypasses gates via a missing parent_exp_id.
    """
    if direction not in ("max", "min"):
        raise ValueError(f"Unsupported direction: {direction}")
    if cand.narrow_pattern_hits > 0:
        return {
            "gate": "BLOCKED_NARROW_PATTERNS",
            "compared_tier": None,
            "paired": None,
            "delta_ast_branches": None,
            "reason": f"Found {cand.narrow_pattern_hits} narrow overfit pattern hit(s)",
        }

    if parent is None:
        if cand.parent_exp_id:
            return {
                "gate": "BLOCKED_MISSING_PARENT",
                "compared_tier": None,
                "paired": None,
                "delta_ast_branches": None,
                "reason": f"Declared parent_exp_id={cand.parent_exp_id!r} was not found in ledger",
            }
        has_audit = bool(cand.get_split(SplitTier.AUDIT) and cand.get_split(SplitTier.AUDIT).complete)
        return {
            "gate": "ELIGIBLE_AUDIT" if has_audit else "ELIGIBLE_EXPLORE_ONLY",
            "compared_tier": SplitTier.AUDIT.value if has_audit else SplitTier.EXPLORE.value,
            "paired": None,
            "delta_ast_branches": None,
            "reason": "Root / baseline candidate",
        }

    delta_ast: Optional[int] = None
    if cand.ast_branches is not None and parent.ast_branches is not None:
        delta_ast = cand.ast_branches - parent.ast_branches

    # Select ONLY the highest split tier completed by BOTH candidate and parent
    common_tier: Optional[SplitTier] = None
    for tier in (SplitTier.AUDIT, SplitTier.EXPLORE):
        c_sp = cand.get_split(tier)
        p_sp = parent.get_split(tier)
        if (
            c_sp and c_sp.complete and c_sp.mean_score is not None
            and p_sp and p_sp.complete and p_sp.mean_score is not None
        ):
            common_tier = tier
            break

    if common_tier is None:
        return {
            "gate": "PENDING_SAME_SPLIT_AUDIT",
            "compared_tier": None,
            "paired": None,
            "delta_ast_branches": delta_ast,
            "reason": "Candidate and parent share no completed common evaluation split",
        }

    c_sp = cand.get_split(common_tier)
    p_sp = parent.get_split(common_tier)
    assert c_sp is not None and p_sp is not None and c_sp.mean_score is not None and p_sp.mean_score is not None

    paired = None
    if c_sp.per_task and p_sp.per_task:
        overlap = set(c_sp.per_task.keys()) & set(p_sp.per_task.keys())
        if not overlap:
            return {
                "gate": "BLOCKED_DISJOINT_TASKS",
                "compared_tier": common_tier.value,
                "paired": None,
                "delta_ast_branches": delta_ast,
                "reason": f"Candidate and parent have 0 overlapping tasks on {common_tier.value}; cannot compare",
            }
        paired = stratified_paired_bootstrap(
            c_sp.per_task,
            p_sp.per_task,
            domain_weights=domain_weights,
            direction=direction,
        )

    raw_delta = float(c_sp.mean_score) - float(p_sp.mean_score)
    score_delta = (-raw_delta) if direction == "min" else raw_delta

    # Hard rule 1: if same-tier score failed to beat parent while AST branches grew -> BLOCK
    if score_delta <= 1e-6 and (delta_ast or 0) > 0:
        return {
            "gate": "BLOCKED_FLAT_OR_REGRESSED_COMPLEXITY",
            "compared_tier": common_tier.value,
            "paired": paired,
            "delta_ast_branches": delta_ast,
            "reason": (
                f"Same-tier ({common_tier.value}) delta {score_delta:+.4f} <= 0 "
                f"while AST branches increased by {delta_ast:+d}"
            ),
        }

    # Hard rule 1b: strict regression blocks promotion even when AST complexity did not grow (P1-6)
    if score_delta < -1e-6:
        return {
            "gate": "BLOCKED_REGRESSION",
            "compared_tier": common_tier.value,
            "paired": paired,
            "delta_ast_branches": delta_ast,
            "reason": f"Same-tier ({common_tier.value}) mean score regressed by {score_delta:+.4f}",
        }

    # Hard rule 2: if paired bootstrap shows significant regression -> BLOCK
    if paired is not None and paired["ci95_high"] < 0.0:
        return {
            "gate": "BLOCKED_STATISTICAL_REGRESSION",
            "compared_tier": common_tier.value,
            "paired": paired,
            "delta_ast_branches": delta_ast,
            "reason": (
                f"Paired 95% CI on {common_tier.value} is strictly negative "
                f"[{paired['ci95_low']:+.4f}, {paired['ci95_high']:+.4f}]"
            ),
        }

    # Hard rule 3: if complexity increased, require CI lower bound not severely negative
    if paired is not None and (delta_ast or 0) > 0 and paired["ci95_low"] < min_ci95_low_for_complexity_add:
        return {
            "gate": "BLOCKED_NOISY_COMPLEXITY",
            "compared_tier": common_tier.value,
            "paired": paired,
            "delta_ast_branches": delta_ast,
            "reason": (
                f"AST branches grew by {delta_ast:+d} with wide downside CI95_low={paired['ci95_low']:+.4f}"
            ),
        }

    gate_label = "ELIGIBLE_AUDIT" if common_tier == SplitTier.AUDIT else "ELIGIBLE_EXPLORE_ONLY"
    return {
        "gate": gate_label,
        "compared_tier": common_tier.value,
        "paired": paired,
        "delta_ast_branches": delta_ast,
        "reason": f"Passed same-tier ({common_tier.value}) gate with delta {score_delta:+.4f}",
    }


def select_audit_champion(
    records: Sequence[ExperimentRecord],
    gate_by_id: Dict[str, Dict[str, Any]],
    *,
    direction: str = "max",
) -> Optional[ExperimentRecord]:
    """Select global champion strictly from Audit-verified eligible candidates."""
    if direction not in ("max", "min"):
        raise ValueError(f"Unsupported direction: {direction}")
    eligible: List[Tuple[Tuple[float, float, float], ExperimentRecord]] = []
    for rec in records:
        if rec.status != "COMPLETED":
            continue
        gate = gate_by_id.get(rec.exp_id, {}).get("gate", "")
        if gate != "ELIGIBLE_AUDIT":
            continue
        audit_sp = rec.get_split(SplitTier.AUDIT)
        audit_reg = compute_tier_score(rec, SplitTier.AUDIT, direction=direction)
        if audit_sp is None or not audit_sp.complete or audit_sp.mean_score is None or audit_reg is None:
            continue
        neg_std = -(float(audit_sp.cross_domain_std) if audit_sp.cross_domain_std is not None else 9.0)
        sign = -1.0 if direction == "min" else 1.0
        eligible.append(((sign * audit_reg, sign * float(audit_sp.mean_score), neg_std), rec))
    if not eligible:
        return None
    eligible.sort(key=lambda item: item[0], reverse=True)
    return eligible[0][1]


def double_checked_acceptance(
    candidates: Dict[str, Dict[str, Dict[str, Any]]],
    parent_per_task: Dict[str, Dict[str, Any]],
    *,
    direction: str = "max",
    mode: str = "consensus",
    min_gain: float = 1e-6,
    seed: int = 42,
    domain_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Double-Checked Acceptance gate countering the Winner's Curse (arXiv:2612.35155).

    Deterministically splits common tasks into two domain-stratified disjoint halves
    (half_a, half_b), selects the top candidate independently on each half, and
    cross-evaluates each winner on the opposite half to obtain an unbiased out-of-sample
    gain estimate and detect selection confirmation bias.
    """
    if direction not in ("max", "min"):
        raise ValueError(f"Unsupported direction: {direction}")
    if mode not in ("consensus", "argmax"):
        raise ValueError(f"Unsupported mode: {mode}")

    if not candidates:
        return {
            "accepted": False,
            "winner_id": None,
            "mode": mode,
            "winner_a": None,
            "winner_b": None,
            "cross_gain_a": 0.0,
            "cross_gain_b": 0.0,
            "unbiased_cross_gain": 0.0,
            "pooled_best_id": None,
            "pooled_best_gain": 0.0,
            "confirmation_bias_estimate": 0.0,
            "winner_curse_detected": False,
            "n_common_tasks": 0,
            "reason": "no_candidates",
        }

    cand_ids = sorted(candidates.keys())
    common_set = set(parent_per_task.keys())
    for cid in cand_ids:
        common_set &= set(candidates[cid].keys())
    common = sorted(common_set)

    if len(common) < 2:
        return {
            "accepted": False,
            "winner_id": None,
            "mode": mode,
            "winner_a": None,
            "winner_b": None,
            "cross_gain_a": 0.0,
            "cross_gain_b": 0.0,
            "unbiased_cross_gain": 0.0,
            "pooled_best_id": None,
            "pooled_best_gain": 0.0,
            "confirmation_bias_estimate": 0.0,
            "winner_curse_detected": False,
            "n_common_tasks": len(common),
            "reason": "insufficient_common_tasks",
        }

    task_domain: Dict[str, str] = {}
    by_domain: Dict[str, List[str]] = defaultdict(list)
    for tid in common:
        p_dom = parent_per_task[tid].get("domain")
        if p_dom:
            dom = str(p_dom)
        else:
            dom = "default"
            for cid in cand_ids:
                c_dom = candidates[cid][tid].get("domain")
                if c_dom:
                    dom = str(c_dom)
                    break
        task_domain[tid] = dom
        by_domain[dom].append(tid)

    rng = random.Random(seed)
    half_a: List[str] = []
    half_b: List[str] = []
    for dom in sorted(by_domain.keys()):
        tasks_d = list(by_domain[dom])
        rng.shuffle(tasks_d)
        mid = len(tasks_d) // 2
        half_a.extend(tasks_d[:mid])
        half_b.extend(tasks_d[mid : 2 * mid])
        if len(tasks_d) % 2 == 1:
            if len(half_a) <= len(half_b):
                half_a.append(tasks_d[-1])
            else:
                half_b.append(tasks_d[-1])

    def _subset_delta(cid: str, task_ids: Sequence[str]) -> float:
        cand_tasks = candidates[cid]
        dom_diffs: Dict[str, List[float]] = defaultdict(list)
        for tid in task_ids:
            raw_diff = float(cand_tasks[tid]["score"]) - float(parent_per_task[tid]["score"])
            diff = (-raw_diff) if direction == "min" else raw_diff
            dom_diffs[task_domain[tid]].append(diff)
        doms = sorted(dom_diffs.keys())
        if not doms:
            return 0.0
        if domain_weights:
            w_raw = {d: float(domain_weights.get(d, 0.0)) for d in doms}
            w_sum = sum(w_raw.values()) or 1.0
            weights = {d: w_raw[d] / w_sum for d in doms}
        else:
            weights = {d: 1.0 / len(doms) for d in doms}
        return sum(weights[d] * (sum(dom_diffs[d]) / len(dom_diffs[d])) for d in doms)

    deltas_a = {cid: _subset_delta(cid, half_a) for cid in cand_ids}
    deltas_b = {cid: _subset_delta(cid, half_b) for cid in cand_ids}
    deltas_pooled = {cid: _subset_delta(cid, common) for cid in cand_ids}

    winner_a = max(cand_ids, key=lambda cid: deltas_a[cid])
    cross_gain_a = deltas_b[winner_a]
    winner_b = max(cand_ids, key=lambda cid: deltas_b[cid])
    cross_gain_b = deltas_a[winner_b]

    unbiased_cross_gain = round(0.5 * (cross_gain_a + cross_gain_b), 6)
    pooled_best_id = max(cand_ids, key=lambda cid: deltas_pooled[cid])
    pooled_best_gain = round(deltas_pooled[pooled_best_id], 6)
    confirmation_bias_estimate = round(pooled_best_gain - unbiased_cross_gain, 6)
    winner_curse_detected = bool(pooled_best_gain > min_gain and unbiased_cross_gain <= min_gain)

    if mode == "consensus":
        accepted = bool(
            winner_a == winner_b
            and cross_gain_a > min_gain
            and cross_gain_b > min_gain
        )
        winner_id = winner_a if accepted else None
        if accepted:
            reason = "consensus_cross_validated"
        elif winner_a != winner_b:
            reason = "split_disagreement_winners_curse" if winner_curse_detected else "split_disagreement"
        else:
            reason = "insufficient_cross_gain"
    else:
        if cross_gain_a >= cross_gain_b:
            best_cross_id, best_cross_gain = winner_a, cross_gain_a
        else:
            best_cross_id, best_cross_gain = winner_b, cross_gain_b
        accepted = bool(best_cross_gain > min_gain and unbiased_cross_gain > 0.0)
        winner_id = best_cross_id if accepted else None
        if accepted:
            reason = "argmax_cross_validated"
        elif winner_curse_detected:
            reason = "winners_curse_rejected"
        else:
            reason = "insufficient_cross_gain"

    return {
        "accepted": accepted,
        "winner_id": winner_id,
        "mode": mode,
        "winner_a": winner_a,
        "winner_b": winner_b,
        "cross_gain_a": round(cross_gain_a, 6),
        "cross_gain_b": round(cross_gain_b, 6),
        "unbiased_cross_gain": unbiased_cross_gain,
        "pooled_best_id": pooled_best_id,
        "pooled_best_gain": pooled_best_gain,
        "confirmation_bias_estimate": confirmation_bias_estimate,
        "winner_curse_detected": winner_curse_detected,
        "n_common_tasks": len(common),
        "reason": reason,
    }
