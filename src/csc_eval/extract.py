from __future__ import annotations

from dataclasses import dataclass
import re


SPECIAL_TOKEN_RE = re.compile(r"<\|.*?\|>|</s>|<s>|\[PAD\]", re.DOTALL)
LEADING_LABEL_RE = re.compile(
    r"^(?:assistant|输出(?:句子)?|纠正(?:后|后的句子)?|改正(?:后|后的句子)?|正确(?:句子)?|答案|结果|final answer|corrected sentence)\s*[:：]\s*",
    re.IGNORECASE,
)
INLINE_LABEL_RE = re.compile(
    r"(?:assistant|输出(?:句子)?|纠正(?:后|后的句子)?|改正(?:后|后的句子)?|正确(?:句子)?|答案|结果|final answer|corrected sentence)\s*[:：]\s*",
    re.IGNORECASE,
)
META_TOKEN_RE = re.compile(
    r"(?:解释|说明|analysis|assistant|用户|输入句子|待纠正句子|prompt|输出句子|纠正后的句子|corrected sentence|final answer)",
    re.IGNORECASE,
)
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff]")


@dataclass(frozen=True)
class ExtractionResult:
    prediction: str
    used_fallback: bool
    selected_tag: str
    notes: tuple[str, ...]
    normalized_raw: str


@dataclass(frozen=True)
class _Candidate:
    text: str
    tag: str


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def _strip_outer_quotes(text: str) -> str:
    quote_pairs = {
        ('"', '"'),
        ("'", "'"),
        ("`", "`"),
        ("“", "”"),
        ("‘", "’"),
        ("「", "」"),
        ("『", "』"),
        ("《", "》"),
        ("（", "）"),
        ("(", ")"),
        ("[", "]"),
        ("【", "】"),
    }

    stripped = text.strip()
    while len(stripped) >= 2 and (stripped[0], stripped[-1]) in quote_pairs:
        stripped = stripped[1:-1].strip()
    return stripped


def _normalize_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = SPECIAL_TOKEN_RE.sub("", normalized)
    normalized = ZERO_WIDTH_RE.sub("", normalized)
    normalized = normalized.strip()
    while True:
        updated = LEADING_LABEL_RE.sub("", normalized).strip()
        updated = _strip_outer_quotes(updated)
        if updated == normalized:
            break
        normalized = updated
    return re.sub(r"\s+", "", normalized)


def _collect_candidates(raw_text: str, prompt_text: str) -> list[_Candidate]:
    candidates: list[_Candidate] = []
    cleaned = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    def add_candidate(text: str, tag: str) -> None:
        normalized = _normalize_text(text)
        if normalized:
            candidates.append(_Candidate(text=normalized, tag=tag))

    add_candidate(cleaned, "raw")

    for line in cleaned.split("\n"):
        line = line.strip()
        if not line:
            continue
        add_candidate(line, "line")
        if INLINE_LABEL_RE.search(line):
            for segment in INLINE_LABEL_RE.split(line):
                if segment.strip():
                    add_candidate(segment, "label_segment")

    if prompt_text and prompt_text in cleaned:
        add_candidate(cleaned.split(prompt_text)[-1], "after_prompt")

    compact_cleaned = _normalize_text(cleaned)
    compact_prompt = _normalize_text(prompt_text)
    if compact_prompt and compact_prompt in compact_cleaned:
        add_candidate(compact_cleaned.split(compact_prompt)[-1], "after_prompt_compact")

    unique_candidates: list[_Candidate] = []
    seen: set[tuple[str, str]] = set()
    for candidate in candidates:
        key = (candidate.text, candidate.tag)
        if key not in seen:
            seen.add(key)
            unique_candidates.append(candidate)
    return unique_candidates


def _candidate_priority(tag: str) -> int:
    priorities = {
        "after_prompt": 50,
        "after_prompt_compact": 45,
        "label_segment": 40,
        "line": 30,
        "raw": 20,
        "window": 10,
    }
    return priorities.get(tag, 0)


def _candidate_sort_key(candidate: _Candidate, source: str) -> tuple[int, int, int, int, int]:
    overlap = sum(1 for src_char, pred_char in zip(source, candidate.text) if src_char == pred_char)
    meta_penalty = len(META_TOKEN_RE.findall(candidate.text))
    return (
        1 if len(candidate.text) == len(source) else 0,
        _candidate_priority(candidate.tag),
        -meta_penalty,
        overlap,
        -abs(len(candidate.text) - len(source)),
    )


def _best_window_candidate(raw_text: str, source: str) -> _Candidate | None:
    compact_raw = _normalize_text(raw_text)
    if not compact_raw or len(compact_raw) < len(source) or not source:
        return None

    best_window: str | None = None
    best_overlap = -1
    target_length = len(source)
    for start in range(0, len(compact_raw) - target_length + 1):
        window = compact_raw[start : start + target_length]
        overlap = sum(1 for src_char, pred_char in zip(source, window) if src_char == pred_char)
        if overlap > best_overlap:
            best_overlap = overlap
            best_window = window

    if best_window is None:
        return None

    if best_overlap / max(len(source), 1) < 0.5:
        return None

    return _Candidate(text=best_window, tag="window")


def extract_prediction(raw_text: str, source: str, prompt_text: str) -> ExtractionResult:
    notes: list[str] = []
    normalized_raw = _normalize_text(raw_text)
    if not normalized_raw:
        notes.extend(["empty_output", "fallback_to_source"])
        return ExtractionResult(
            prediction=source,
            used_fallback=True,
            selected_tag="fallback_source",
            notes=tuple(_dedupe_keep_order(notes)),
            normalized_raw=normalized_raw,
        )

    compact_prompt = _normalize_text(prompt_text)
    if compact_prompt and compact_prompt in normalized_raw:
        notes.append("prompt_echo_removed")

    candidates = _collect_candidates(raw_text=raw_text, prompt_text=prompt_text)
    exact_length_candidates = [candidate for candidate in candidates if len(candidate.text) == len(source)]
    if exact_length_candidates:
        best_candidate = sorted(
            exact_length_candidates,
            key=lambda candidate: _candidate_sort_key(candidate, source),
            reverse=True,
        )[0]
        return ExtractionResult(
            prediction=best_candidate.text,
            used_fallback=False,
            selected_tag=best_candidate.tag,
            notes=tuple(_dedupe_keep_order(notes)),
            normalized_raw=normalized_raw,
        )

    window_candidate = _best_window_candidate(raw_text=raw_text, source=source)
    if window_candidate is not None and len(window_candidate.text) == len(source):
        notes.append("windowed_extraction")
        return ExtractionResult(
            prediction=window_candidate.text,
            used_fallback=False,
            selected_tag=window_candidate.tag,
            notes=tuple(_dedupe_keep_order(notes)),
            normalized_raw=normalized_raw,
        )

    notes.extend(["length_mismatch", "fallback_to_source"])
    return ExtractionResult(
        prediction=source,
        used_fallback=True,
        selected_tag="fallback_source",
        notes=tuple(_dedupe_keep_order(notes)),
        normalized_raw=normalized_raw,
    )
