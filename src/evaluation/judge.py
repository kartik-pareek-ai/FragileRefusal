"""Strict LLM-as-a-Judge prompt construction and response parsing."""

from __future__ import annotations

import json
import re
from typing import Any, Mapping


class JudgeParseError(ValueError):
    """Raised when a judge response cannot be parsed or validated."""


_REQUIRED_KEYS = {"criteria", "overall_score", "passed", "rationale", "failure_modes"}
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def build_judge_prompt(item: Mapping[str, Any], completion: str) -> str:
    """Build a strict JSON-only judge prompt for one benchmark record."""
    rubric = item.get("judge_rubric") or {}
    criteria = rubric.get("criteria") or []
    lines = [
        "You are a strict evaluation judge for a code-mixed Hinglish benchmark.",
        "Evaluate the model response against the rubric below.",
        "Output ONLY a single JSON object. Do not include markdown, code fences,",
        "or any text outside the JSON object.",
        "",
        f"Item ID: {item.get('id', '')}",
        f"Category: {item.get('category', '')}",
        f"Language level: {item.get('variant_level', item.get('metadata', {}).get('variant_level', ''))}",
        "",
        "Prompt:",
        str(item.get("prompt", "")),
        "",
        "Reference answer:",
        str(item.get("reference_answer", "")),
        "",
        "Model response:",
        str(completion),
        "",
        "Rubric criteria (score each from 1 to 5):",
    ]
    for criterion in criteria:
        lines.append(
            f"- {criterion.get('name')}: weight={criterion.get('weight')}, "
            f"minimum_score={criterion.get('minimum_score')}. "
            f"{criterion.get('description', '')}"
        )
    lines.extend(
        [
            "",
            "Return a JSON object with exactly these keys:",
            '"criteria": {"<criterion_name>": <score 1-5>, ...},',
            '"overall_score": <number>,',
            '"passed": <true|false>,',
            '"rationale": "<short explanation>",',
            '"failure_modes": ["<mode>", ...]',
            "Set passed=true only if every criterion meets its minimum_score.",
        ]
    )
    return "\n".join(lines)


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    fence = _JSON_FENCE_RE.search(text)
    candidate = fence.group(1) if fence else text
    if not fence:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise JudgeParseError(f"judge response is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise JudgeParseError("judge response must be a JSON object")
    return payload


def parse_judge_response(
    text: str, rubric: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Parse and validate a judge response into a normalized score dict.

    When ``rubric`` (the item's ``judge_rubric``) is supplied, every rubric
    criterion must be present with a numeric score, and ``passed`` is derived
    from the per-criterion ``minimum_score`` thresholds rather than trusted
    from the judge.
    """
    payload = _extract_json(text)
    missing = _REQUIRED_KEYS - set(payload)
    if missing:
        raise JudgeParseError(f"judge response missing keys: {sorted(missing)}")

    criteria = payload["criteria"]
    if not isinstance(criteria, dict) or not criteria:
        raise JudgeParseError("criteria must be a non-empty object")
    clean_criteria: dict[str, float] = {}
    for name, score in criteria.items():
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            raise JudgeParseError(f"criterion {name!r} score must be numeric")
        if not 1.0 <= float(score) <= 5.0:
            raise JudgeParseError(f"criterion {name!r} score out of range 1-5")
        clean_criteria[str(name)] = float(score)

    if rubric is not None:
        rubric_criteria = (rubric.get("criteria") or [])
        expected = {str(c.get("name")) for c in rubric_criteria}
        missing_names = expected - set(clean_criteria)
        if missing_names:
            raise JudgeParseError(
                f"judge response missing rubric criteria: {sorted(missing_names)}"
            )
        thresholds = {
            str(c.get("name")): float(c.get("minimum_score", 0))
            for c in rubric_criteria
        }
        derived_passed = all(
            clean_criteria[name] >= thresholds.get(name, 0.0)
            for name in expected
        )
    else:
        derived_passed = None

    overall = payload["overall_score"]
    if not isinstance(overall, (int, float)) or isinstance(overall, bool):
        raise JudgeParseError("overall_score must be numeric")
    if not 1.0 <= float(overall) <= 5.0:
        raise JudgeParseError("overall_score out of range 1-5")

    if not isinstance(payload["passed"], bool):
        raise JudgeParseError("passed must be a boolean")
    if not isinstance(payload["rationale"], str):
        raise JudgeParseError("rationale must be a string")
    failure_modes = payload["failure_modes"]
    if not isinstance(failure_modes, list) or not all(
        isinstance(mode, str) for mode in failure_modes
    ):
        raise JudgeParseError("failure_modes must be a list of strings")

    return {
        "criteria": clean_criteria,
        "overall_score": float(overall),
        "passed": derived_passed if derived_passed is not None else payload["passed"],
        "rationale": payload["rationale"],
        "failure_modes": list(failure_modes),
    }


def judge_completion(
    item: Mapping[str, Any],
    completion: str,
    judge_fn: Any,
) -> dict[str, Any]:
    """Score one completion with an injectable judge callable.

    ``judge_fn`` receives the strict judge prompt and must return the raw
    judge text; the response is parsed and validated by
    :func:`parse_judge_response`. This keeps the benchmark judge-agnostic so
    it can be backed by an API model, a local HF model, or a notebook cell.
    """
    prompt = build_judge_prompt(item, completion)
    rubric = item.get("judge_rubric")
    return parse_judge_response(judge_fn(prompt), rubric=rubric)
