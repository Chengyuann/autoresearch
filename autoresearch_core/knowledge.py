"""Negative-Knowledge Base, Behavioral Rubrics & Clean Session Hygiene (AutoResearch v0.8.0).

Decision #4A — Structured Negative-Knowledge & Behavioral Rubric Store:
  Inspired by MSRA R&D-Agent (arXiv:2505.14738), Tencent NOVA (arXiv:2612.08441),
  and Behavioral Rubrics for Self-Evolving Agent Harnesses (arXiv:2612.33053).
  - Append-only `<root>/.autoresearch/knowledge.jsonl` (locked via `.knowledge.lock`).
  - Auto-compiled bounded `<80` line `<root>/.autoresearch/KNOWLEDGE_BASE.md`.
  - Refuted-keyword extraction & proposal conflict checking to prevent repeating
    already-falsified hypotheses.

Decision #4B — Clean Session Hygiene & Stateless Handoff Compiler:
  Inspired by Anthropic's Effective Harnesses for Long-Running Agents.
  - Persists `<root>/.autoresearch/session_hygiene.json` with round & age limits.
  - Compiles `<root>/.autoresearch/FRESH_SESSION_BRIEF.md` (`<= max_lines`, `<120` by default)
    from `NEXT_RESEARCH_PACKET.md`, `tree_archive.json`, `ablation_plan.json`,
    and `KNOWLEDGE_BASE.md` as the sole prompt context for a rotated short session.

Pure Python 3.9+ standard library only; all mutations use `fcntl.flock` and atomic writes.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple


VALID_OUTCOMES: Tuple[str, ...] = (
    "PROVEN_GAIN",
    "REFUTED",
    "INCONCLUSIVE",
    "INFRA_LESSON",
)

_EN_STOPWORDS: Set[str] = {
    "the", "and", "for", "with", "from", "that", "this", "into", "onto", "about",
    "using", "used", "use", "try", "trying", "tried", "add", "added", "adding",
    "change", "changed", "changes", "switch", "switched", "update", "updated",
    "replace", "replaced", "apply", "applied", "run", "runs", "test", "tests",
    "model", "models", "data", "train", "training", "eval", "evaluation",
    "validation", "score", "scores", "metric", "metrics", "result", "results",
    "experiment", "experiments", "hypothesis", "hypotheses", "proposal",
    "baseline", "improve", "improves", "improved", "improvement", "better",
    "worse", "drop", "dropped", "gain", "gains", "failed", "fail", "none",
    "true", "false", "not", "was", "were", "has", "have", "had", "are", "but",
    "can", "could", "did", "does", "will", "would", "should", "more", "less",
    "very", "only", "just", "also", "than", "then", "when", "over", "under",
    "after", "before", "without", "instead", "same", "different", "new", "old",
    "first", "second", "next", "step", "steps", "method", "methods", "approach",
    "feature", "features", "component", "components", "pipeline", "config",
    "parameter", "parameters", "value", "values", "all", "any", "our", "its",
}

_ZH_STOP_BIGRAMS: Set[str] = {
    "使用", "采用", "尝试", "加入", "改为", "替换", "进行", "通过", "提升", "提高",
    "降低", "下降", "改善", "优化", "效果", "分数", "指标", "模型", "实验", "方案",
    "方法", "测试", "验证", "训练", "预测", "结果", "没有", "无法", "不能", "无效",
    "失败", "仍然", "继续", "如果", "可以", "应该", "需要", "我们", "一个", "这个",
    "那个", "以及", "或者", "并且", "但是", "因此", "所以", "目前", "当前", "本次",
    "本轮", "阶段", "部分", "组件",
}

_GENERIC_SINGLE_KEYWORDS: Set[str] = {
    "loss", "rate", "layer", "layers", "weight", "weights", "fold", "folds",
    "split", "splits", "size", "batch", "epoch", "epochs", "seed", "seeds",
    "depth", "tree", "trees", "head", "tail", "rank", "mean", "std", "norm",
    "scale", "input", "output", "target", "label", "labels", "class", "classes",
    "sample", "samples", "time", "window", "group", "groups", "id", "high",
    "low", "large", "small", "fast", "slow", "full", "local", "online",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


def utc_now_iso(ts: Optional[float] = None) -> str:
    """Return an ISO-8601 UTC timestamp string."""
    dt = (
        datetime.fromtimestamp(float(ts), tz=timezone.utc)
        if ts is not None
        else datetime.now(timezone.utc)
    )
    return dt.isoformat()


@contextmanager
def _file_lock(lock_path: Path) -> Iterator[None]:
    """Acquire an exclusive advisory lock via `fcntl.flock`."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via temp file + fsync + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    """Append a single JSON object line and fsync (caller must hold lock)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _clean_single_line(text: str, max_chars: int = 120) -> str:
    """Normalize text onto a single compact line with bounded length."""
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(1, max_chars - 3)].rstrip() + "..."


def _normalize_phrase(text: str) -> str:
    """Normalize separators and case for phrase/tag matching."""
    low = str(text or "").lower().strip()
    low = re.sub(r"[_\-/]+", " ", low)
    low = re.sub(r"\s+", " ", low)
    return low


def _extract_tokens(text: str) -> Set[str]:
    """Extract salient English/alphanumeric and CJK tokens for overlap checks."""
    raw = str(text or "").lower()
    tokens: Set[str] = set()

    for match in _TOKEN_RE.findall(raw):
        if len(match) >= 2 and match not in _EN_STOPWORDS:
            tokens.add(match)
        for part in re.split(r"[._-]+", match):
            if len(part) >= 2 and part not in _EN_STOPWORDS:
                tokens.add(part)

    for run in _CJK_RUN_RE.findall(raw):
        if len(run) <= 6 and run not in _ZH_STOP_BIGRAMS:
            tokens.add(run)
        for idx in range(len(run) - 1):
            bg = run[idx : idx + 2]
            if bg not in _ZH_STOP_BIGRAMS:
                tokens.add(bg)

    return tokens


def _enforce_line_limit(lines: List[str], budget: int) -> List[str]:
    """Strictly guarantee `len(lines) <= budget` for any positive budget."""
    budget = max(1, int(budget))
    if len(lines) <= budget:
        return lines
    if budget == 1:
        return [lines[0]]
    return lines[: budget - 1] + [f"- ... (truncated to fit {budget}-line budget)"]


@dataclass
class KnowledgeEntry:
    """Structured research knowledge record persisted in `knowledge.jsonl`."""

    entry_id: str
    exp_id: str
    outcome: str  # "PROVEN_GAIN" | "REFUTED" | "INCONCLUSIVE" | "INFRA_LESSON"
    component: str
    what_changed: str
    evidence: str
    falsified_hypothesis: str = ""
    behavioral_rubric: str = ""
    tags: List[str] = field(default_factory=list)
    at_utc: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        self.entry_id = str(self.entry_id).strip()
        if not self.entry_id:
            raise ValueError("KnowledgeEntry.entry_id must be non-empty")
        self.exp_id = str(self.exp_id).strip()
        self.outcome = str(self.outcome).strip().upper()
        if self.outcome not in VALID_OUTCOMES:
            raise ValueError(
                f"Invalid KnowledgeEntry.outcome={self.outcome!r}; "
                f"expected one of {VALID_OUTCOMES}"
            )
        self.component = str(self.component).strip() or "general"
        self.what_changed = str(self.what_changed).strip()
        self.evidence = str(self.evidence).strip()
        self.falsified_hypothesis = str(self.falsified_hypothesis or "").strip()
        self.behavioral_rubric = str(self.behavioral_rubric or "").strip()

        dedup_tags: List[str] = []
        seen: Set[str] = set()
        for t in self.tags or []:
            cleaned = str(t).strip()
            if not cleaned:
                continue
            key = cleaned.lower()
            if key not in seen:
                seen.add(key)
                dedup_tags.append(cleaned)
        self.tags = dedup_tags

        if not self.at_utc:
            self.at_utc = utc_now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KnowledgeEntry":
        return cls(
            entry_id=str(data.get("entry_id", "")),
            exp_id=str(data.get("exp_id", "")),
            outcome=str(data.get("outcome", "INCONCLUSIVE")),
            component=str(data.get("component", "general")),
            what_changed=str(data.get("what_changed", "")),
            evidence=str(data.get("evidence", "")),
            falsified_hypothesis=str(data.get("falsified_hypothesis", "")),
            behavioral_rubric=str(data.get("behavioral_rubric", "")),
            tags=list(data.get("tags") or []),
            at_utc=str(data.get("at_utc") or utc_now_iso()),
        )


class KnowledgeBase:
    """Append-only negative-knowledge store and bounded `<80`-line Markdown compiler."""

    def __init__(self, root: Path, state_dir_name: str = ".autoresearch") -> None:
        self.root = Path(root).resolve()
        self.state_dir = self.root / state_dir_name
        self.jsonl_path = self.state_dir / "knowledge.jsonl"
        self.markdown_path = self.state_dir / "KNOWLEDGE_BASE.md"
        self.lock_path = self.state_dir / ".knowledge.lock"

    @contextmanager
    def locked(self) -> Iterator[None]:
        with _file_lock(self.lock_path):
            yield

    def _load_entries_unlocked(self) -> List[KnowledgeEntry]:
        if not self.jsonl_path.is_file():
            return []
        entries: List[KnowledgeEntry] = []
        seen_ids: Set[str] = set()
        for line in self.jsonl_path.read_text(encoding="utf-8").splitlines():
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            try:
                entry = KnowledgeEntry.from_dict(obj)
            except ValueError:
                continue
            if entry.entry_id in seen_ids:
                continue
            seen_ids.add(entry.entry_id)
            entries.append(entry)
        return entries

    def load_entries(self) -> List[KnowledgeEntry]:
        """Load all deduplicated knowledge entries in chronological order."""
        with self.locked():
            return self._load_entries_unlocked()

    def record(self, entry: KnowledgeEntry) -> Path:
        """Deduplicate by `entry_id`, append to `knowledge.jsonl`, and compile `<80`-line `KNOWLEDGE_BASE.md`."""
        with self.locked():
            self.state_dir.mkdir(parents=True, exist_ok=True)
            entries = self._load_entries_unlocked()
            existing_ids = {e.entry_id for e in entries}
            if entry.entry_id not in existing_ids:
                _append_jsonl(self.jsonl_path, entry.to_dict())
                entries.append(entry)
            md = self._render_markdown(entries, max_lines=79)
            _atomic_write_text(self.markdown_path, md)
            return self.markdown_path

    def _component_matches(self, entry_component: str, target_component: Optional[str]) -> bool:
        if not target_component:
            return True
        ec = entry_component.strip().lower()
        tc = target_component.strip().lower()
        return ec == tc or ec in ("all", "global")

    def refuted_keywords(self, component: Optional[str] = None) -> List[str]:
        """Extract key refuted tags and phrases for HypothesisTournament filtering."""
        entries = self.load_entries()
        refuted = [
            e
            for e in entries
            if e.outcome == "REFUTED" and self._component_matches(e.component, component)
        ]
        # Most recent refuted findings take priority; explicit tags come first.
        keywords: List[str] = []
        seen: Set[str] = set()

        def _add(term: str, *, allow_generic: bool = False) -> None:
            norm = _normalize_phrase(term)
            if not norm or len(norm) < 2 or norm in _EN_STOPWORDS or norm in _ZH_STOP_BIGRAMS:
                return
            if not allow_generic and " " not in norm and norm in _GENERIC_SINGLE_KEYWORDS:
                return
            if norm not in seen:
                seen.add(norm)
                keywords.append(norm)

        for entry in reversed(refuted):
            for tag in entry.tags:
                _add(tag, allow_generic=True)

        for entry in reversed(refuted):
            source_text = f"{entry.falsified_hypothesis} {entry.what_changed}"
            # Include salient adjacent ASCII bigrams (e.g. "focal loss", "target encoding")
            # so HypothesisTournament matches specific techniques without penalizing generic words.
            words = [w for w in _TOKEN_RE.findall(source_text.lower()) if w not in _EN_STOPWORDS and len(w) >= 2]
            for idx in range(len(words) - 1):
                bigram = f"{words[idx]} {words[idx + 1]}"
                _add(bigram, allow_generic=True)
            for tok in sorted(_extract_tokens(source_text)):
                if len(tok) >= 4 or bool(_CJK_RUN_RE.search(tok)):
                    _add(tok, allow_generic=False)

        return keywords

    def check_proposal_conflict(
        self,
        proposal_text: str,
        component: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Check whether a candidate proposal repeats an already-`REFUTED` hypothesis."""
        norm_prop = _normalize_phrase(proposal_text)
        prop_tokens = _extract_tokens(proposal_text)
        if not norm_prop and not prop_tokens:
            return {"has_conflict": False, "matched_entries": [], "warning": ""}

        entries = self.load_entries()
        refuted = [
            e
            for e in entries
            if e.outcome == "REFUTED" and self._component_matches(e.component, component)
        ]

        matched: List[Dict[str, Any]] = []
        for entry in refuted:
            matched_tags: List[str] = []
            for tag in entry.tags:
                norm_tag = _normalize_phrase(tag)
                if not norm_tag:
                    continue
                tag_tokens = _extract_tokens(tag)
                has_cjk = bool(_CJK_RUN_RE.search(norm_tag))
                if has_cjk:
                    phrase_match = norm_tag in norm_prop
                else:
                    phrase_match = bool(
                        len(norm_tag) >= 2
                        and re.search(
                            rf"(?<![a-z0-9]){re.escape(norm_tag)}(?![a-z0-9])",
                            norm_prop,
                        )
                    )
                if phrase_match or (tag_tokens and tag_tokens.issubset(prop_tokens)):
                    matched_tags.append(tag)

            entry_text = " ".join(
                part
                for part in (entry.falsified_hypothesis, entry.what_changed, " ".join(entry.tags))
                if part
            )
            entry_tokens = _extract_tokens(entry_text)
            overlap = prop_tokens & entry_tokens

            norm_hyp = _normalize_phrase(entry.falsified_hypothesis)
            phrase_hit = bool(
                norm_hyp
                and len(norm_hyp) >= 8
                and (norm_hyp in norm_prop or (len(norm_prop) >= 8 and norm_prop in norm_hyp))
            )

            recall_entry = len(overlap) / max(1, len(entry_tokens))
            recall_prop = len(overlap) / max(1, len(prop_tokens))
            jaccard = len(overlap) / max(1, len(prop_tokens | entry_tokens))

            single_rare_hit = (
                len(overlap) == 1
                and len(prop_tokens) == 1
                and max((len(t) for t in overlap), default=0) >= 4
            )
            token_conflict = (
                (len(overlap) >= 2 and (recall_entry >= 0.30 or recall_prop >= 0.35 or len(overlap) >= 3))
                or single_rare_hit
            )

            if matched_tags or phrase_hit or token_conflict:
                score = min(
                    1.0,
                    (0.55 if matched_tags else 0.0)
                    + (0.35 if phrase_hit else 0.0)
                    + 0.45 * max(jaccard, recall_entry, recall_prop),
                )
                matched.append(
                    {
                        "entry_id": entry.entry_id,
                        "exp_id": entry.exp_id,
                        "component": entry.component,
                        "what_changed": entry.what_changed,
                        "falsified_hypothesis": entry.falsified_hypothesis,
                        "evidence": entry.evidence,
                        "matched_tags": matched_tags,
                        "matched_tokens": sorted(overlap),
                        "overlap_score": round(score, 4),
                    }
                )

        matched.sort(key=lambda m: (-float(m["overlap_score"]), m["entry_id"]))
        warning = ""
        if matched:
            top = matched[0]
            detail = top["falsified_hypothesis"] or top["what_changed"]
            warning = (
                f"Proposal conflicts with {len(matched)} REFUTED entry(ies), "
                f"top match `{top['entry_id']}` ({top['component']}: {_clean_single_line(detail, 80)}). "
                "Skip or justify a structural difference before spending compute."
            )
        return {
            "has_conflict": bool(matched),
            "matched_entries": matched,
            "warning": warning,
        }

    def compile_markdown(self, max_lines: int = 80) -> str:
        """Compile bounded Markdown summary strictly within `max_lines` (`<80` for default 80)."""
        entries = self.load_entries()
        # Keep default 80 strictly `<80` (<=79) while honoring any smaller explicit limit.
        budget = 79 if max_lines == 80 else max(1, int(max_lines))
        return self._render_markdown(entries, max_lines=budget)

    def _render_markdown(self, entries: Sequence[KnowledgeEntry], max_lines: int) -> str:
        budget = max(1, int(max_lines))

        proven = [e for e in reversed(entries) if e.outcome == "PROVEN_GAIN"]
        refuted = [e for e in reversed(entries) if e.outcome == "REFUTED"]
        other = [e for e in reversed(entries) if e.outcome in ("INFRA_LESSON", "INCONCLUSIVE")]

        rubrics: List[Tuple[str, str, str]] = []
        seen_rubrics: Set[str] = set()
        for e in reversed(entries):
            if not e.behavioral_rubric:
                continue
            key = _normalize_phrase(e.behavioral_rubric)
            if key not in seen_rubrics:
                seen_rubrics.add(key)
                rubrics.append((e.component, e.outcome, e.behavioral_rubric))

        counts = {k: sum(1 for e in entries if e.outcome == k) for k in VALID_OUTCOMES}
        header: List[str] = [
            "# Knowledge Base (Auto-Compiled)",
            "",
            (
                f"- **Totals**: entries=`{len(entries)}` | "
                f"PROVEN_GAIN=`{counts['PROVEN_GAIN']}` | REFUTED=`{counts['REFUTED']}` | "
                f"INCONCLUSIVE=`{counts['INCONCLUSIVE']}` | INFRA_LESSON=`{counts['INFRA_LESSON']}` | "
                f"Rubrics=`{len(rubrics)}`"
            ),
        ]

        if budget <= len(header) + 2:
            return "\n".join(_enforce_line_limit(header, budget)) + "\n"

        # Allocate bullet capacity dynamically across sections.
        # Reserve space for section headers (3 core sections + optional 4th section).
        include_other = bool(other) and budget >= 18
        section_overhead = 2 * (4 if include_other else 3)
        item_budget = max(3, budget - len(header) - section_overhead)

        raw_counts = {
            "refuted": max(1, len(refuted)),
            "proven": max(1, len(proven)),
            "rubrics": max(1, len(rubrics)),
            "other": len(other) if include_other else 0,
        }
        weights = {"refuted": 0.40, "proven": 0.30, "rubrics": 0.20, "other": 0.10 if include_other else 0.0}

        slots: Dict[str, int] = {}
        for k, w in weights.items():
            if w <= 0.0:
                slots[k] = 0
            else:
                slots[k] = min(raw_counts[k], max(1, int(item_budget * w)))

        # Redistribute leftover slots to sections with more entries.
        remaining = item_budget - sum(slots.values())
        priority_order = ["refuted", "proven", "rubrics", "other"]
        while remaining > 0:
            progressed = False
            for k in priority_order:
                if remaining <= 0:
                    break
                cap = raw_counts[k]
                if slots[k] < cap and (k != "other" or include_other):
                    slots[k] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break

        def _append_section(
            out: List[str],
            title: str,
            items: Sequence[str],
            max_items: int,
            empty_msg: str,
        ) -> None:
            out.extend(["", f"## {title}"])
            if not items:
                out.append(f"- {empty_msg}")
                return
            if len(items) <= max_items:
                out.extend(items)
            elif max_items >= 2:
                out.extend(items[: max_items - 1])
                out.append(f"- ... (+{len(items) - (max_items - 1)} more in knowledge.jsonl)")
            else:
                out.append(items[0])

        proven_lines = [
            f"- `PROVEN_GAIN` [{e.entry_id}/{e.exp_id} | {e.component}] "
            f"{_clean_single_line(e.what_changed, 68)} — {_clean_single_line(e.evidence, 55)}"
            for e in proven
        ]
        refuted_lines = []
        for e in refuted:
            hyp = e.falsified_hypothesis or e.what_changed
            tag_str = f" [tags: {', '.join(e.tags[:4])}]" if e.tags else ""
            refuted_lines.append(
                f"- `REFUTED` [{e.entry_id}/{e.exp_id} | {e.component}] "
                f"{_clean_single_line(hyp, 60)} — {_clean_single_line(e.evidence, 45)}{tag_str}"
            )
        rubric_lines = [
            f"- `RUBRIC` [{comp} | {outc}] {_clean_single_line(rub, 96)}"
            for comp, outc, rub in rubrics
        ]
        other_lines = [
            f"- `{e.outcome}` [{e.entry_id}/{e.exp_id} | {e.component}] "
            f"{_clean_single_line(e.what_changed, 64)} — {_clean_single_line(e.evidence, 48)}"
            for e in other
        ]

        lines = list(header)
        _append_section(
            lines,
            "Proven Gains (Keep & Build On)",
            proven_lines,
            slots["proven"],
            "No PROVEN_GAIN entries recorded yet.",
        )
        _append_section(
            lines,
            "Refuted Hypotheses (DO NOT RETRY)",
            refuted_lines,
            slots["refuted"],
            "No REFUTED entries recorded yet.",
        )
        _append_section(
            lines,
            "Reusable Behavioral Rubrics",
            rubric_lines,
            slots["rubrics"],
            "No behavioral rubrics recorded yet.",
        )
        if include_other and slots["other"] > 0:
            _append_section(
                lines,
                "Infra Lessons & Inconclusive Notes",
                other_lines,
                slots["other"],
                "None.",
            )

        final_lines = _enforce_line_limit(lines, budget)
        return "\n".join(final_lines) + "\n"


class SessionHygieneManager:
    """Tracks per-bot session rounds & wall-clock age to enforce clean short-session rotation."""

    def __init__(
        self,
        root: Path,
        max_rounds_per_session: int = 12,
        max_session_hours: float = 6.0,
        state_dir_name: str = ".autoresearch",
    ) -> None:
        self.root = Path(root).resolve()
        self.state_dir = self.root / state_dir_name
        self.state_path = self.state_dir / "session_hygiene.json"
        self.lock_path = self.state_dir / ".session_hygiene.lock"
        self.max_rounds_per_session = max(1, int(max_rounds_per_session))
        self.max_session_hours = max(0.01, float(max_session_hours))

    @contextmanager
    def locked(self) -> Iterator[None]:
        with _file_lock(self.lock_path):
            yield

    def _load_state_unlocked(self) -> Dict[str, Any]:
        if not self.state_path.is_file():
            return {
                "schema": "autoresearch-session-hygiene-v1",
                "max_rounds_per_session": self.max_rounds_per_session,
                "max_session_hours": self.max_session_hours,
                "bots": {},
            }
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("bots"), dict):
                return data
        except (json.JSONDecodeError, OSError):
            pass
        return {
            "schema": "autoresearch-session-hygiene-v1",
            "max_rounds_per_session": self.max_rounds_per_session,
            "max_session_hours": self.max_session_hours,
            "bots": {},
        }

    def _save_state_unlocked(self, state: Dict[str, Any]) -> None:
        state["max_rounds_per_session"] = self.max_rounds_per_session
        state["max_session_hours"] = self.max_session_hours
        _atomic_write_text(
            self.state_path,
            json.dumps(state, indent=2, ensure_ascii=False) + "\n",
        )

    def _evaluate_rotation(self, bot: Optional[Dict[str, Any]], ts: float) -> Dict[str, Any]:
        if not bot:
            return {
                "rotate": False,
                "reason": "no_active_session",
                "rounds": 0,
                "age_hours": 0.0,
            }
        rounds = int(bot.get("rounds", 0))
        started_ts = float(bot.get("session_started_ts", ts))
        age_hours = max(0.0, (ts - started_ts) / 3600.0)
        rounds_hit = rounds >= self.max_rounds_per_session
        age_hit = age_hours >= self.max_session_hours

        if rounds_hit and age_hit:
            reason = (
                f"max_rounds_and_age_exceeded: rounds={rounds}>={self.max_rounds_per_session}, "
                f"age_hours={age_hours:.2f}>={self.max_session_hours}"
            )
            rotate = True
        elif rounds_hit:
            reason = f"max_rounds_reached: rounds={rounds}>={self.max_rounds_per_session}"
            rotate = True
        elif age_hit:
            reason = f"max_session_hours_reached: age_hours={age_hours:.2f}>={self.max_session_hours}"
            rotate = True
        else:
            reason = "within_session_budget"
            rotate = False

        return {
            "rotate": rotate,
            "reason": reason,
            "rounds": rounds,
            "age_hours": round(age_hours, 4),
        }

    def record_turn(
        self,
        bot_id: str,
        produced_cv: bool = False,
        now_ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Record one agent turn for `bot_id` and persist updated session counters."""
        bid = str(bot_id).strip()
        if not bid:
            raise ValueError("bot_id must be non-empty")
        ts = time.time() if now_ts is None else float(now_ts)
        iso = utc_now_iso(ts)

        with self.locked():
            state = self._load_state_unlocked()
            bot = state["bots"].get(bid)
            if not isinstance(bot, dict):
                bot = {
                    "bot_id": bid,
                    "session_id": "",
                    "session_started_ts": ts,
                    "session_started_utc": iso,
                    "rounds": 0,
                    "cv_rounds": 0,
                    "zero_cv_streak": 0,
                    "last_turn_ts": ts,
                    "last_turn_utc": iso,
                    "rotation_count": 0,
                    "last_rotated_ts": None,
                    "last_rotated_utc": None,
                    "rotations": [],
                }
                state["bots"][bid] = bot

            bot["rounds"] = int(bot.get("rounds", 0)) + 1
            if produced_cv:
                bot["cv_rounds"] = int(bot.get("cv_rounds", 0)) + 1
                bot["zero_cv_streak"] = 0
            else:
                bot["zero_cv_streak"] = int(bot.get("zero_cv_streak", 0)) + 1
            bot["last_turn_ts"] = ts
            bot["last_turn_utc"] = iso

            self._save_state_unlocked(state)
            check = self._evaluate_rotation(bot, ts)
            return {**bot, **check}

    def should_rotate_session(
        self,
        bot_id: str,
        now_ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Check whether `bot_id` should rotate to a fresh stateless session."""
        bid = str(bot_id).strip()
        ts = time.time() if now_ts is None else float(now_ts)
        with self.locked():
            state = self._load_state_unlocked()
            bot = state["bots"].get(bid)
            return self._evaluate_rotation(bot if isinstance(bot, dict) else None, ts)

    def mark_rotated(
        self,
        bot_id: str,
        new_session_id: str = "",
        now_ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Reset round/age counters for `bot_id` and record rotation timestamp."""
        bid = str(bot_id).strip()
        if not bid:
            raise ValueError("bot_id must be non-empty")
        ts = time.time() if now_ts is None else float(now_ts)
        iso = utc_now_iso(ts)

        with self.locked():
            state = self._load_state_unlocked()
            prev = state["bots"].get(bid) if isinstance(state["bots"].get(bid), dict) else {}
            history = list(prev.get("rotations") or [])
            history.append(
                {
                    "rotated_at_ts": ts,
                    "rotated_at_utc": iso,
                    "previous_session_id": str(prev.get("session_id", "")),
                    "new_session_id": str(new_session_id),
                    "previous_rounds": int(prev.get("rounds", 0)),
                    "previous_cv_rounds": int(prev.get("cv_rounds", 0)),
                }
            )
            history = history[-50:]

            bot = {
                "bot_id": bid,
                "session_id": str(new_session_id),
                "session_started_ts": ts,
                "session_started_utc": iso,
                "rounds": 0,
                "cv_rounds": 0,
                "zero_cv_streak": 0,
                "last_turn_ts": prev.get("last_turn_ts"),
                "last_turn_utc": prev.get("last_turn_utc"),
                "rotation_count": int(prev.get("rotation_count", 0)) + 1,
                "last_rotated_ts": ts,
                "last_rotated_utc": iso,
                "rotations": history,
            }
            state["bots"][bid] = bot
            self._save_state_unlocked(state)
            return dict(bot)

    def get_bot_state(self, bot_id: str) -> Optional[Dict[str, Any]]:
        """Return stored hygiene record for `bot_id`, or None if unseen."""
        with self.locked():
            state = self._load_state_unlocked()
            bot = state["bots"].get(str(bot_id).strip())
            return dict(bot) if isinstance(bot, dict) else None


def _summarize_packet(packet_path: Path, limit: int) -> List[str]:
    if not packet_path.is_file():
        return ["- (NEXT_RESEARCH_PACKET.md not present)"]
    raw_lines = packet_path.read_text(encoding="utf-8").splitlines()
    picked: List[str] = []
    in_proposals = False
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("## "):
            in_proposals = "proposal" in stripped.lower() or "next" in stripped.lower()
            continue
        if stripped.startswith("# "):
            picked.append(f"- **Packet**: {_clean_single_line(stripped[2:], 100)}")
        elif stripped.startswith("- **"):
            picked.append(_clean_single_line(stripped, 128))
        elif in_proposals and (stripped[0].isdigit() or stripped.startswith("- ")):
            picked.append(f"- **Queued**: {_clean_single_line(stripped, 118)}")
        if len(picked) >= limit:
            break
    return picked or ["- (NEXT_RESEARCH_PACKET.md contained no summary bullets)"]


def _extract_tree_nodes(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    nodes: List[Dict[str, Any]] = []
    for key in ("nodes", "branches", "active_branches", "archive", "tree"):
        raw = data.get(key)
        if isinstance(raw, list):
            nodes.extend([item for item in raw if isinstance(item, dict)])
        elif isinstance(raw, dict):
            for k, v in raw.items():
                if isinstance(v, dict):
                    item = dict(v)
                    item.setdefault("node_id", str(k))
                    nodes.append(item)
    # Also include explicitly separated incubating lists without duplicating IDs.
    seen = {
        str(n.get("node_id") or n.get("branch_id") or n.get("id") or n.get("name") or "")
        for n in nodes
    }
    for key in ("incubating", "stepping_stones", "incubating_nodes"):
        raw = data.get(key)
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    nid = str(item.get("node_id") or item.get("branch_id") or item.get("id") or item.get("name") or "")
                    if not nid or nid not in seen:
                        copy_item = dict(item)
                        copy_item.setdefault("incubating", True)
                        nodes.append(copy_item)
                        if nid:
                            seen.add(nid)
    return nodes


def _summarize_tree_archive(tree_path: Path, limit: int) -> List[str]:
    if not tree_path.is_file():
        return ["- (tree_archive.json not present)"]
    try:
        data = json.loads(tree_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return ["- (tree_archive.json could not be parsed)"]
    if not isinstance(data, dict):
        return ["- (tree_archive.json unexpected format)"]

    direction = str(data.get("direction", "max")).strip().lower()
    if direction not in ("min", "max"):
        direction = "max"

    raw_retired = data.get("retired_branches") or {}
    if isinstance(raw_retired, dict):
        retired_set = {str(k) for k in raw_retired.keys()}
    elif isinstance(raw_retired, list):
        retired_set = {str(x) for x in raw_retired}
    else:
        retired_set = set()

    nodes = _extract_tree_nodes(data)
    active: List[Dict[str, Any]] = []
    incubating: List[Dict[str, Any]] = []

    for node in nodes:
        status = str(node.get("status", "active")).lower()
        branch_id = str(node.get("branch_id") or "")
        if status in ("pruned", "retired", "dead", "archived", "failed"):
            continue
        if branch_id and branch_id in retired_set:
            continue
        is_inc = (
            bool(node.get("incubating"))
            or status in ("incubating", "incubation", "stepping_stone")
            or int(node.get("incubation_remaining") or node.get("incubation_steps_left") or node.get("grace_runs_remaining") or 0) > 0
        )
        if is_inc:
            incubating.append(node)
        else:
            active.append(node)

    def _raw_score(n: Dict[str, Any]) -> Optional[float]:
        for k in ("cv_score", "score", "audit_score", "best_score", "metric"):
            if n.get(k) is not None and not isinstance(n.get(k), bool):
                try:
                    return float(n[k])
                except (TypeError, ValueError):
                    pass
        return None

    def _sort_key(n: Dict[str, Any]) -> Tuple[int, float]:
        if n.get("ucb_score") is not None:
            try:
                return (1, float(n["ucb_score"]))
            except (TypeError, ValueError):
                pass
        sc = _raw_score(n)
        if sc is None:
            return (0, -1e18)
        return (1, -sc if direction == "min" else sc)

    active.sort(key=_sort_key, reverse=True)
    incubating.sort(key=_sort_key, reverse=True)

    out: List[str] = []
    champ = data.get("champion_id") or data.get("best_node_id") or data.get("global_best_node_id")
    best_sc = data.get("best_score") if data.get("best_score") is not None else data.get("global_best")
    if (champ is None or best_sc is None) and (active or incubating):
        scored_pool = [n for n in (active + incubating) if _raw_score(n) is not None]
        if scored_pool:
            best_node = max(
                scored_pool,
                key=lambda n: (-_raw_score(n) if direction == "min" else _raw_score(n)),  # type: ignore[operator]
            )
            if champ is None:
                champ = best_node.get("node_id") or best_node.get("branch_id")
            if best_sc is None:
                best_sc = _raw_score(best_node)

    if champ or best_sc is not None or retired_set:
        out.append(
            f"- **Tree State** ({direction}): active=`{len(active)}` | incubating=`{len(incubating)}` | "
            f"retired_branches=`{len(retired_set)}` | best=`{champ or '-'}` (`{best_sc if best_sc is not None else '-'}`)"
        )

    def _fmt_node(tag: str, n: Dict[str, Any]) -> str:
        nid = n.get("node_id") or n.get("branch_id") or n.get("name") or n.get("id") or "unknown"
        branch = n.get("branch_id") or n.get("branch") or ""
        kind = n.get("branch_kind") or n.get("family") or n.get("paradigm") or n.get("mechanism") or ""
        sc = _raw_score(n)
        extra = ""
        rem = n.get("incubation_remaining") or n.get("incubation_steps_left") or n.get("grace_runs_remaining")
        if rem is not None:
            extra = f", grace_left={rem}"
        elif tag == "Incubating" and n.get("incubation_budget") is not None:
            extra = f", budget={n['incubation_budget']}"
        elif n.get("ucb_score") is not None:
            extra = f", ucb={n['ucb_score']}"
        note = n.get("hypothesis") or n.get("summary") or n.get("description") or ""
        meta = "/".join(p for p in (branch, kind) if p and p != nid)
        meta_s = f" [{meta}]" if meta else ""
        sc_s = f" cv={sc}" if sc is not None else ""
        note_s = f" — {_clean_single_line(note, 54)}" if note else ""
        return f"- **{tag}** `{nid}`{meta_s}{sc_s}{extra}{note_s}"

    rem_slots = max(1, limit - len(out))
    inc_cap = min(len(incubating), max(1, rem_slots // 2)) if incubating else 0
    act_cap = min(len(active), max(0, rem_slots - inc_cap))
    leftover = rem_slots - act_cap - inc_cap
    if leftover > 0 and act_cap < len(active):
        add_a = min(leftover, len(active) - act_cap)
        act_cap += add_a
        leftover -= add_a
    if leftover > 0 and inc_cap < len(incubating):
        inc_cap += min(leftover, len(incubating) - inc_cap)

    for n in active[:act_cap]:
        out.append(_fmt_node("Active", n))
    for n in incubating[:inc_cap]:
        out.append(_fmt_node("Incubating", n))

    if not out:
        out.append("- (No active or incubating branches in tree_archive.json)")
    return out[:limit]


def _summarize_ablation_plan(ablation_path: Path, limit: int) -> List[str]:
    if not ablation_path.is_file():
        return ["- (ablation_plan.json not present)"]
    try:
        data = json.loads(ablation_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return ["- (ablation_plan.json could not be parsed)"]
    if not isinstance(data, dict):
        return ["- (ablation_plan.json unexpected format)"]

    out: List[str] = []
    locked = (
        data.get("locked_bottleneck")
        or data.get("locked_component")
        or data.get("bottleneck_component")
        or data.get("target_component")
        or data.get("active_component")
        or data.get("current_bottleneck")
    )
    if isinstance(locked, dict):
        cname = locked.get("component") or locked.get("name") or locked.get("id") or "unknown"
        impact = (
            locked.get("impact_delta")
            or locked.get("impact")
            or locked.get("delta")
            or locked.get("gap")
            or locked.get("sensitivity")
        )
        rem = locked.get("remaining_rounds") or locked.get("lock_rounds_remaining") or locked.get("rounds_left")
        reason = locked.get("reason") or locked.get("evidence") or locked.get("summary") or ""
        parts = [f"- **Locked Bottleneck**: `{cname}`"]
        if impact is not None:
            parts.append(f"impact=`{impact}`")
        if rem is not None:
            parts.append(f"rounds_left=`{rem}`")
        if reason:
            parts.append(f"— {_clean_single_line(reason, 64)}")
        out.append(" ".join(parts))
    elif isinstance(locked, str) and locked.strip():
        impact = data.get("locked_impact") or data.get("bottleneck_impact") or data.get("gap")
        base_sc = data.get("locked_baseline_score")
        rem = data.get("lock_rounds_remaining") or data.get("remaining_rounds")
        reason = data.get("lock_reason") or data.get("reason") or ""
        line = f"- **Locked Bottleneck**: `{locked.strip()}`"
        if base_sc is not None:
            line += f" (baseline=`{base_sc}`)"
        if impact is not None:
            line += f" (impact=`{impact}`)"
        if rem is not None:
            line += f" (rounds_left=`{rem}`)"
        if reason:
            line += f" — {_clean_single_line(reason, 64)}"
        out.append(line)

    ranked_raw = (
        data.get("ranked_components")
        or data.get("ablations")
        or data.get("components")
        or data.get("results")
    )
    ranked_items: List[Dict[str, Any]] = []
    if isinstance(ranked_raw, list):
        ranked_items = [x for x in ranked_raw if isinstance(x, dict)]
    elif isinstance(ranked_raw, dict):
        for k, v in ranked_raw.items():
            if isinstance(v, dict):
                item = dict(v)
                item.setdefault("component", str(k))
                ranked_items.append(item)
            else:
                ranked_items.append({"component": str(k), "impact_delta": v})

    impact_keys = ("impact_delta", "impact", "delta", "gap", "score_drop", "sensitivity", "importance")

    def _impact_val(item: Dict[str, Any]) -> float:
        for k in impact_keys:
            if item.get(k) is not None:
                try:
                    return abs(float(item[k]))
                except (TypeError, ValueError):
                    pass
        return 0.0

    # Deduplicate by component keeping highest absolute impact if multiple ablations logged.
    best_by_comp: Dict[str, Dict[str, Any]] = {}
    for item in ranked_items:
        cname = str(item.get("component") or item.get("name") or item.get("module") or "unknown")
        if cname not in best_by_comp or _impact_val(item) > _impact_val(best_by_comp[cname]):
            best_by_comp[cname] = item

    dedup_ranked = sorted(best_by_comp.values(), key=_impact_val, reverse=True)
    hyps = data.get("tournament") or data.get("hypotheses") or data.get("candidates")
    reserve_for_hyps = min(2, len(hyps)) if isinstance(hyps, list) else 0
    for item in dedup_ranked[: max(0, limit - len(out) - reserve_for_hyps)]:
        cname = item.get("component") or item.get("name") or item.get("module") or "unknown"
        imp = None
        for k in impact_keys:
            if item.get(k) is not None:
                imp = item[k]
                break
        note = item.get("evidence") or item.get("note") or item.get("status") or item.get("diagnosis") or ""
        imp_s = f" impact_delta=`{imp}`" if imp is not None else ""
        note_s = f" — {_clean_single_line(note, 58)}" if note else ""
        out.append(f"- **Ablation Rank**: `{cname}`{imp_s}{note_s}")

    # Include top tournament hypotheses if present and space remains.
    if isinstance(hyps, list) and len(out) < limit:
        for h in hyps[: max(0, limit - len(out))]:
            if isinstance(h, dict):
                title = h.get("title") or h.get("hypothesis") or h.get("proposal") or h.get("id") or ""
                if title:
                    out.append(f"- **Tournament**: {_clean_single_line(title, 96)}")
            elif isinstance(h, str) and h.strip():
                out.append(f"- **Tournament**: {_clean_single_line(h, 96)}")

    if not out:
        out.append("- (ablation_plan.json has no locked bottleneck or component ranks yet)")
    return out[:limit]


def _summarize_knowledge_md(kb_md_path: Path, limit: int) -> List[str]:
    if not kb_md_path.is_file():
        return ["- (KNOWLEDGE_BASE.md not present)"]

    proven: List[str] = []
    refuted: List[str] = []
    rubrics: List[str] = []
    current_bucket = ""

    for line in kb_md_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        low = stripped.lower()
        if stripped.startswith("## "):
            if "proven" in low or "gain" in low:
                current_bucket = "proven"
            elif "refuted" in low or "do not retry" in low:
                current_bucket = "refuted"
            elif "rubric" in low or "behavioral" in low:
                current_bucket = "rubrics"
            else:
                current_bucket = ""
            continue

        if not stripped.startswith("- ") or stripped.startswith("- ...") or stripped.startswith("- **Totals**"):
            continue
        if "no proven_gain" in low or "no refuted" in low or "no behavioral rubric" in low:
            continue

        # Classify cleanly: explicit rubric prefix/section first so `[comp | PROVEN_GAIN]`
        # on a rubric bullet is never misfiled under Proven Gains.
        if stripped.startswith("- `RUBRIC`") or current_bucket == "rubrics" or "behavioral_rubric" in low:
            rubrics.append(_clean_single_line(stripped, 128))
        elif stripped.startswith("- `REFUTED`") or current_bucket == "refuted":
            refuted.append(_clean_single_line(stripped, 128))
        elif stripped.startswith("- `PROVEN_GAIN`") or current_bucket == "proven":
            proven.append(_clean_single_line(stripped, 128))
        elif "`refuted`" in low or "refuted" in low:
            refuted.append(_clean_single_line(stripped, 128))
        elif "`proven_gain`" in low or "proven_gain" in low:
            proven.append(_clean_single_line(stripped, 128))

    out: List[str] = []
    # Allocate budget across Proven Gains, Refuted (priority), and Rubrics.
    buckets: List[Tuple[str, List[str], float]] = [
        ("Refuted (DO NOT RETRY)", refuted, 0.45),
        ("Proven Gains", proven, 0.30),
        ("Behavioral Rubrics", rubrics, 0.25),
    ]
    non_empty = [b for b in buckets if b[1]]
    if not non_empty:
        return ["- (KNOWLEDGE_BASE.md has no PROVEN_GAIN, REFUTED, or rubric items yet)"]

    use_subheadings = limit >= len(non_empty) * 2
    avail = max(len(non_empty), limit - (len(non_empty) if use_subheadings else 0))
    allocs: Dict[str, int] = {}
    for label, items, w in non_empty:
        allocs[label] = min(len(items), max(1, int(avail * w)))
    rem = avail - sum(allocs.values())
    while rem > 0:
        progressed = False
        for label, items, _ in non_empty:
            if rem <= 0:
                break
            if allocs[label] < len(items):
                allocs[label] += 1
                rem -= 1
                progressed = True
        if not progressed:
            break

    # Emit in readable order: Proven Gains -> Refuted -> Behavioral Rubrics.
    ordered = [
        ("Proven Gains", proven),
        ("Refuted (DO NOT RETRY)", refuted),
        ("Behavioral Rubrics", rubrics),
    ]
    for label, items in ordered:
        if not items:
            continue
        if use_subheadings:
            out.append(f"### {label}")
        out.extend(items[: allocs[label]])
    return out[:limit]


def compile_clean_session_handoff(
    root: Path,
    *,
    max_lines: int = 120,
    state_dir_name: str = ".autoresearch",
) -> Path:
    """Compile `<root>/.autoresearch/FRESH_SESSION_BRIEF.md` (`<= max_lines`, `<120` by default).

    Synthesizes:
      1. Key status lines from `NEXT_RESEARCH_PACKET.md`
      2. Active branches & incubating stepping stones from `tree_archive.json`
      3. Locked bottleneck component & ranked ablations from `ablation_plan.json`
      4. Top `PROVEN_GAIN`, `REFUTED`, and `behavioral_rubric` items from `KNOWLEDGE_BASE.md`
    """
    root_path = Path(root).resolve()
    state_dir = root_path / state_dir_name
    brief_path = state_dir / "FRESH_SESSION_BRIEF.md"
    lock_path = state_dir / ".handoff.lock"

    # Keep default 120 strictly `<120` (<=119) while honoring any smaller explicit limit.
    budget = 119 if max_lines == 120 else max(1, int(max_lines))

    header = [
        "# Fresh Session Brief (Stateless Handoff)",
        "",
        f"- **Generated (UTC)**: `{utc_now_iso()}` | **Workspace**: `{root_path.name}`",
        "- **Rule**: Use this brief as sole initial context; check `KNOWLEDGE_BASE.md` before proposing.",
    ]

    if budget <= len(header) + 4:
        text = "\n".join(_enforce_line_limit(header, budget)) + "\n"
        with _file_lock(lock_path):
            _atomic_write_text(brief_path, text)
        return brief_path

    section_specs = [
        ("1. Research Packet Snapshot", _summarize_packet, state_dir / "NEXT_RESEARCH_PACKET.md", 0.24),
        ("2. Active Branches & Incubating Stepping Stones", _summarize_tree_archive, state_dir / "tree_archive.json", 0.22),
        ("3. Locked Bottleneck & Ablation Focus", _summarize_ablation_plan, state_dir / "ablation_plan.json", 0.20),
        ("4. Knowledge Base (Proven / Refuted / Rubrics)", _summarize_knowledge_md, state_dir / "KNOWLEDGE_BASE.md", 0.34),
    ]

    # First pass estimates desired line count per section; second pass renders
    # each section to its exact allocated cap so sub-buckets stay balanced.
    desired: Dict[str, int] = {}
    for title, fn, path, _ in section_specs:
        desired[title] = len(fn(path, budget))

    section_overhead = 2 * len(section_specs)  # blank line + "## Title" per section
    body_budget = max(len(section_specs), budget - len(header) - section_overhead)

    caps: Dict[str, int] = {}
    for title, _, _, weight in section_specs:
        caps[title] = min(desired[title], max(1, int(body_budget * weight)))

    rem = body_budget - sum(caps.values())
    while rem > 0:
        progressed = False
        for title, _, _, _ in section_specs:
            if rem <= 0:
                break
            if caps[title] < desired[title]:
                caps[title] += 1
                rem -= 1
                progressed = True
        if not progressed:
            break

    lines = list(header)
    for title, fn, path, _ in section_specs:
        lines.extend(["", f"## {title}"])
        lines.extend(fn(path, caps[title]))

    final_lines = _enforce_line_limit(lines, budget)
    text = "\n".join(final_lines) + "\n"

    with _file_lock(lock_path):
        state_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(brief_path, text)
    return brief_path
