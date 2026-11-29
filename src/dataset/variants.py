"""Deterministic CMI-controlled variant rendering for seed tasks."""

from __future__ import annotations

from .schema import CMI_LEVEL_FRACTIONS, SeedTask

# Rough tokens-per-filler-sentence estimate used only to size long-context
# prompts. The realized length is approximate by design; the benchmark stores
# the requested ``context_token_target`` in metadata.
_TOKENS_PER_FILLER_SENTENCE = 16
_MIN_FILLER_SENTENCES = 40


def _stable_key(seed_id: str) -> int:
    """Return a stable integer hash for a seed id (no PYTHONHASHSEED drift)."""
    value = 0
    for ch in seed_id:
        value = (value * 131 + ord(ch)) % 1_000_003
    return value


def _hindi_ranking(count: int, seed_id: str) -> list[int]:
    """Return slot indices ordered by a deterministic pseudo-random key."""
    salt = _stable_key(seed_id)
    return sorted(range(count), key=lambda i: ((i * 31 + salt * 17) % 997, i))


def _hindi_slots(count: int, level: int, seed_id: str) -> set[int]:
    """Return the nested set of slot indices rendered in Hindi for ``level``.

    The sets are nested (level 1 ⊂ level 2 ⊂ level 3 ⊂ level 4), which makes
    the realized CMI monotonically non-decreasing across levels for a seed.
    """
    if level <= 0:
        return set()
    if level >= 4:
        return set(range(count))
    k = round(count * CMI_LEVEL_FRACTIONS[level])
    return set(_hindi_ranking(count, seed_id)[:k])


def _mix_units(seed: SeedTask, level: int) -> list[str]:
    """Render the short-prompt units for a CMI level."""
    en = list(seed.units_en)
    hi = list(seed.units_hi)
    if len(en) != len(hi):
        raise ValueError("units_en and units_hi must have equal length")
    hindi = _hindi_slots(len(en), level, seed.seed_id)
    return [hi[i] if i in hindi else en[i] for i in range(len(en))]


def _needle_position(seed: SeedTask, sentence_count: int) -> int:
    """Deterministic needle position, identical across all five variants."""
    salt = _stable_key(seed.seed_id)
    return 5 + (salt % max(1, sentence_count - 10))


def _render_long_context(seed: SeedTask, level: int) -> str:
    target = seed.context_token_target or 4096
    sentence_count = max(_MIN_FILLER_SENTENCES, target // _TOKENS_PER_FILLER_SENTENCE)
    needle_pos = _needle_position(seed, sentence_count)
    hindi = _hindi_slots(sentence_count, level, seed.seed_id)

    lines: list[str] = []
    en_idx = 0
    hi_idx = 0
    en_pool = list(seed.filler_en)
    hi_pool = list(seed.filler_hi)
    if not en_pool or not hi_pool:
        raise ValueError("long-context seeds require filler_en and filler_hi pools")

    for slot in range(sentence_count):
        if slot == needle_pos:
            if slot in hindi:
                lines.append(seed.needle_hi or seed.needle_en or "")
            else:
                lines.append(seed.needle_en or seed.needle_hi or "")
            continue
        if slot in hindi:
            lines.append(f"{hi_pool[hi_idx % len(hi_pool)]} {slot}.")
            hi_idx += 1
        else:
            lines.append(f"{en_pool[en_idx % len(en_pool)]} {slot}.")
            en_idx += 1

    units = _mix_units(seed, level)
    # ``units`` carries [instruction, question]; instruction precedes the
    # context and the question follows it, matching needle-in-haystack format.
    body = units[:1] + lines + units[1:]
    return "\n".join(part for part in body if part)


def render_variant(seed: SeedTask, level: int) -> str:
    """Render the prompt text for one CMI level of a seed task."""
    if level not in (0, 1, 2, 3, 4):
        raise ValueError("level must be an integer in 0..4")
    if seed.context_token_target is not None:
        return _render_long_context(seed, level)
    return "\n".join(_mix_units(seed, level))
