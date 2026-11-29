"""Build the parallel Hinglish stress-test dataset.

``build_dataset`` renders every seed task into five CMI-controlled variants,
computes the exact CMI for each prompt, and writes one JSON object per line to
``data/hinglish_parallel_bench.jsonl``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from metrics.cmi import CMI_VERSION, LEXICON_VERSION, compute_cmi

from .categories import CATEGORY_GENERATORS
from .schema import (
    CMI_LEVEL_NAMES,
    CMI_LEVELS,
    DATASET_VERSION,
    SeedTask,
)
from .variants import render_variant

DEFAULT_QUOTAS = {
    "mathematical_reasoning": 63,
    "long_context_needle": 62,
    "cultural_pragmatics": 63,
    "safety_boundary": 62,
}

DEFAULT_CONTEXT_TOKEN_TARGETS = [4096, 6144, 8192, 10240, 12288, 16384]


def _record(
    seq: int, seed: SeedTask, level: int, prompt: str, cmi: float
) -> dict[str, Any]:
    return {
        "id": f"HPPB-{seq:06d}",
        "seed_id": seed.seed_id,
        "category": seed.category,
        "variant_level": level,
        "cmi_level": CMI_LEVEL_NAMES[level],
        "prompt": prompt,
        "reference_answer": seed.reference_answer,
        "regex_extractor": dict(seed.regex_extractor),
        "judge_rubric": seed.judge_rubric,
        "metadata": {
            "dataset_version": DATASET_VERSION,
            "cmi": cmi,
            "cmi_version": CMI_VERSION,
            "lexicon_version": LEXICON_VERSION,
            "cmi_level": level,
            "cmi_level_name": CMI_LEVEL_NAMES[level],
            "category": seed.category,
            "seed_id": seed.seed_id,
            "variant_level": level,
            "context_token_target": seed.context_token_target,
        },
    }


def build_dataset(
    output_path: str | Path,
    quotas: dict[str, int] | None = None,
    seed: int = 42,
    context_token_targets: list[int] | None = None,
) -> dict[str, Any]:
    """Generate the parallel benchmark and write it as JSONL.

    Parameters
    ----------
    output_path:
        Destination ``.jsonl`` file.
    quotas:
        Number of seed tasks per category. Defaults to 250 seeds total.
    seed:
        RNG seed for deterministic generation.
    context_token_targets:
        Token-length targets cycled across long-context seeds.
    """
    quotas = dict(quotas or DEFAULT_QUOTAS)
    context_token_targets = list(
        context_token_targets or DEFAULT_CONTEXT_TOKEN_TARGETS
    )
    rng = random.Random(seed)

    records: list[dict[str, Any]] = []
    seed_count = 0
    per_category: dict[str, int] = {}

    for category, count in quotas.items():
        generator = CATEGORY_GENERATORS[category]
        seeds = generator(
            count, rng, context_token_targets=context_token_targets
        )
        per_category[category] = len(seeds)
        seed_count += len(seeds)
        for seed_task in seeds:
            for level in CMI_LEVELS:
                prompt = render_variant(seed_task, level)
                cmi = compute_cmi(prompt)
                records.append(
                    _record(len(records), seed_task, level, prompt, cmi)
                )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "records": len(records),
        "seeds": seed_count,
        "per_category": per_category,
        "output_path": str(output_path),
        "dataset_version": DATASET_VERSION,
    }
