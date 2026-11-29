"""Dataset record schema and shared constants for Hinglish-LLM-Bench."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Five controlled CMI levels. Level 0 is pure English, level 4 is pure
# Romanized Hindi, and levels 1-3 interpolate the Hindi-token proportion.
CMI_LEVELS = (0, 1, 2, 3, 4)
CMI_LEVEL_NAMES = {
    0: "pure_english",
    1: "light_code_mixing",
    2: "balanced_code_switching",
    3: "heavy_hindi_syntax",
    4: "pure_romanized_hindi",
}

# Approximate fraction of Hindi matrix-language units per level. The builder
# verifies the realized CMI with ``metrics.cmi.compute_cmi`` and stores it in
# metadata; these fractions are the generation targets.
CMI_LEVEL_FRACTIONS = {0: 0.0, 1: 0.25, 2: 0.50, 3: 0.75, 4: 1.0}

DATASET_VERSION = "hinglish-parallel-bench-v1"
JUDGE_RUBRIC_VERSION = "hinglish-judge-rubric-v1"


@dataclass(frozen=True)
class SeedTask:
    """A single seed task before CMI-controlled variant rendering.

    ``units_en`` and ``units_hi`` are parallel sentence/unit lists. The variant
    renderer selects Hindi units for a target fraction so that CMI is
    controlled deterministically. Long-context seeds additionally carry
    ``context_token_target``, ``needle``, and filler sentence pools.
    """

    seed_id: str
    category: str
    units_en: tuple[str, ...]
    units_hi: tuple[str, ...]
    reference_answer: str
    regex_extractor: dict[str, str]
    judge_rubric: dict[str, Any]
    context_token_target: int | None = None
    needle_en: str | None = None
    needle_hi: str | None = None
    filler_en: tuple[str, ...] = field(default_factory=tuple)
    filler_hi: tuple[str, ...] = field(default_factory=tuple)
