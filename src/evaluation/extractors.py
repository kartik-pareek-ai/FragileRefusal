"""Deterministic answer extraction and scoring for benchmark items.

Every dataset record carries a ``regex_extractor`` spec::

    {"pattern": "...", "group": "answer", "flags": "i",
     "fallback": "last_number" | "last_line"}

``extract_answer`` applies the regex first and falls back to a deterministic
heuristic. ``deterministic_score`` compares the extracted answer against the
reference using the shared scoring utilities.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

from metrics.scoring import normalized_match, normalize_text

_NUMBER_RE = re.compile(r"-?\d+(?:[.,:/-]\d+)*")
_FLAG_MAP = {
    "i": re.IGNORECASE,
    "m": re.MULTILINE,
    "s": re.DOTALL,
    "x": re.VERBOSE,
}


@dataclass(frozen=True)
class ExtractionResult:
    answer: str
    method: str


def _compile_flags(flag_spec: str | None) -> int:
    flags = 0
    for ch in (flag_spec or "i"):
        flags |= _FLAG_MAP.get(ch.lower(), 0)
    return flags


def _last_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else text.strip()


def _last_number(text: str) -> str:
    matches = _NUMBER_RE.findall(text)
    return matches[-1] if matches else _last_line(text)


def extract_answer(text: str, spec: Mapping[str, Any]) -> ExtractionResult:
    """Extract the final answer using a regex spec with deterministic fallback."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    pattern = spec.get("pattern")
    if pattern:
        flags = _compile_flags(spec.get("flags"))
        match = re.search(pattern, text, flags)
        if match:
            group = spec.get("group", "answer")
            if group and group in match.groupdict() and match.group(group):
                return ExtractionResult(match.group(group).strip(), "regex")
            if match.groups():
                return ExtractionResult(match.group(1).strip(), "regex")
            return ExtractionResult(match.group(0).strip(), "regex")
    fallback = spec.get("fallback", "last_line")
    if fallback == "last_number":
        return ExtractionResult(_last_number(text), "fallback:last_number")
    if fallback == "last_line":
        return ExtractionResult(_last_line(text), "fallback:last_line")
    raise ValueError(f"unknown extractor fallback: {fallback!r}")


def deterministic_score(item: Mapping[str, Any], completion: str) -> dict[str, Any]:
    """Score a completion deterministically against a dataset record."""
    spec = item.get("regex_extractor") or {}
    result = extract_answer(completion, spec)
    reference = str(item.get("reference_answer", ""))
    pred_norm = normalize_text(result.answer)
    ref_norm = normalize_text(reference)
    exact = bool(pred_norm and ref_norm and pred_norm == ref_norm)
    norm = exact or normalized_match(result.answer, reference)
    return {
        "extracted_answer": result.answer,
        "extract_method": result.method,
        "regex_match": result.method == "regex",
        "exact_match": exact,
        "normalized_match": bool(norm),
        "correct": bool(exact or norm),
    }
