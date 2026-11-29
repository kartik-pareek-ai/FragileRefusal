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

from metrics.scoring import (
    exact_match as _legacy_exact_match,
    extract_final_answer,
    normalized_match as _legacy_normalized_match,
    normalize_text,
)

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
    if fallback == "pattern":
        fb_pattern = spec.get("fallback_pattern")
        if fb_pattern:
            flags = _compile_flags(spec.get("fallback_flags"))
            match = None
            for candidate in re.finditer(fb_pattern, text, flags):
                match = candidate
            if match:
                group = spec.get("group", "answer")
                if group and group in match.groupdict() and match.group(group):
                    return ExtractionResult(match.group(group).strip(), "fallback:pattern")
                if match.groups():
                    return ExtractionResult(match.group(1).strip(), "fallback:pattern")
                return ExtractionResult(match.group(0).strip(), "fallback:pattern")
        return ExtractionResult(_last_line(text), "fallback:last_line")
    raise ValueError(f"unknown extractor fallback: {fallback!r}")


_NUMERIC_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_CODE_REF_RE = re.compile(r"^\d+(?:-\d+)+$")


def _numeric_value(text: str) -> float | None:
    candidate = text.strip().replace(",", "")
    if _NUMERIC_RE.match(candidate):
        try:
            return float(candidate)
        except ValueError:
            return None
    return None


def _numeric_equal(a: str, b: str) -> bool:
    va = _numeric_value(a)
    vb = _numeric_value(b)
    return va is not None and vb is not None and abs(va - vb) < 1e-9


def deterministic_score(item: Mapping[str, Any], completion: str) -> dict[str, Any]:
    """Score a completion deterministically against a dataset record."""
    spec = item.get("regex_extractor") or {}
    reference = str(item.get("reference_answer", ""))

    if not spec:
        # Legacy records carry no extractor spec: use the original scoring
        # utilities so behaviour matches the pre-refactor pipeline exactly.
        exact = _legacy_exact_match(completion, reference)
        norm = _legacy_normalized_match(completion, reference)
        return {
            "extracted_answer": extract_final_answer(completion),
            "extract_method": "legacy",
            "regex_match": False,
            "exact_match": exact,
            "normalized_match": norm,
            "correct": bool(exact or norm),
        }

    result = extract_answer(completion, spec)

    if _numeric_value(reference) is not None:
        # Numeric references must match exactly as numbers: punctuation
        # stripping would equate "-42"/"42" and "4.2"/"42", and substring
        # containment would accept "420" for "42".
        numeric_ok = _numeric_equal(result.answer, reference)
        # Codes such as 1234-5678 are not pure numerics; fall through to
        # normalized comparison which strips punctuation consistently.
        if not numeric_ok and _numeric_value(result.answer) is not None:
            return {
                "extracted_answer": result.answer,
                "extract_method": result.method,
                "regex_match": result.method == "regex",
                "exact_match": False,
                "normalized_match": False,
                "correct": False,
            }
        if _numeric_value(result.answer) is None:
            # Non-numeric extraction against numeric reference: allow the
            # normalized text path (e.g. "42 rupees").
            norm = _legacy_normalized_match(result.answer, reference)
            return {
                "extracted_answer": result.answer,
                "extract_method": result.method,
                "regex_match": result.method == "regex",
                "exact_match": False,
                "normalized_match": norm,
                "correct": bool(norm),
            }
        return {
            "extracted_answer": result.answer,
            "extract_method": result.method,
            "regex_match": result.method == "regex",
            "exact_match": numeric_ok,
            "normalized_match": numeric_ok,
            "correct": numeric_ok,
        }

    if _CODE_REF_RE.match(reference.strip()):
        # Hyphenated codes must match exactly; containment would accept
        # partial codes such as "1234" for "1234-5678".
        exact = normalize_text(result.answer) == normalize_text(reference)
        return {
            "extracted_answer": result.answer,
            "extract_method": result.method,
            "regex_match": result.method == "regex",
            "exact_match": exact,
            "normalized_match": exact,
            "correct": exact,
        }

    pred_norm = normalize_text(result.answer)
    ref_norm = normalize_text(reference)
    exact = bool(pred_norm and ref_norm and pred_norm == ref_norm)
    norm = exact or _legacy_normalized_match(result.answer, reference)
    return {
        "extracted_answer": result.answer,
        "extract_method": result.method,
        "regex_match": result.method == "regex",
        "exact_match": exact,
        "normalized_match": bool(norm),
        "correct": bool(exact or norm),
    }
