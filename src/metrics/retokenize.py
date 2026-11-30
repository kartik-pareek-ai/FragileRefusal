"""Forced-retokenization utilities for causal tokenization controls.

The helpers split a chat-template-formatted string into *special-token*
segments (``<|im_start|>``, ``<|start_of_turn>``, ...) and *content*
segments, then re-encode only the content with non-canonical subword
boundaries (per-word encoding) while emitting the exact special-token ids
unchanged. This lets mechanistic probes compare identical text under
different subword fertility without corrupting the chat template.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_WORD_RE = re.compile(r"\S+")
_TOKEN_RE = re.compile(r"\s+|\S+")


@dataclass(frozen=True)
class TokenSpan:
    """One span of the input: special token or content text."""

    text: str
    is_special: bool


def special_token_strings(tokenizer: Any) -> list[str]:
    """All special/added token strings the tokenizer recognizes, longest first."""
    tokens: set[str] = set()
    decoder = getattr(tokenizer, "added_tokens_decoder", {}) or {}
    for added in decoder.values():
        content = getattr(added, "content", None)
        if content:
            tokens.add(content)
    for name in ("all_special_tokens", "special_tokens_map"):
        value = getattr(tokenizer, name, None)
        if isinstance(value, dict):
            tokens.update(str(v) for v in value.values())
        elif isinstance(value, (list, tuple, set)):
            tokens.update(str(v) for v in value)
    # single-character specials are noise for substring matching; require >=2
    return sorted((t for t in tokens if len(t) >= 2), key=len, reverse=True)


def split_special_tokens(text: str, tokenizer: Any) -> list[TokenSpan]:
    """Split ``text`` into special-token and content spans.

    Special tokens are matched greedily (longest first) so overlapping
    templates like ``<|im_start|>`` vs ``<|im_end|>`` resolve correctly.
    Unmatched text becomes content spans.
    """
    specials = special_token_strings(tokenizer)
    if not specials:
        return [TokenSpan(text, False)] if text else []

    pattern = re.compile("|".join(re.escape(t) for t in specials))
    spans: list[TokenSpan] = []
    pos = 0
    for match in pattern.finditer(text):
        if match.start() > pos:
            spans.append(TokenSpan(text[pos:match.start()], False))
        spans.append(TokenSpan(match.group(0), True))
        pos = match.end()
    if pos < len(text):
        spans.append(TokenSpan(text[pos:], False))
    return spans


def _encode_word(tokenizer: Any, word: str, leading_space: bool) -> list[int]:
    surface = (" " + word) if leading_space else word
    ids = tokenizer(surface, add_special_tokens=False)["input_ids"]
    return list(ids)


def retokenize_content(
    text: str,
    tokenizer: Any,
    *,
    mode: str = "word",
) -> list[int]:
    """Encode content ``text`` with forced non-canonical subword splits.

    ``mode="word"`` encodes each whitespace-delimited word independently
    (with its preceding-space context preserved), which prevents merges
    across word boundaries and produces different ids than canonical
    whole-string BPE. ``mode="canonical"`` falls back to a single encode.
    """
    if mode == "canonical":
        return list(tokenizer(text, add_special_tokens=False)["input_ids"])
    if mode != "word":
        raise ValueError("mode must be 'word' or 'canonical'")

    ids: list[int] = []
    for match in _TOKEN_RE.finditer(text):
        piece = match.group(0)
        if piece.isspace():
            # Preserve the exact whitespace slice (runs, newlines, trailing
            # whitespace) rather than collapsing it to a single space.
            ws_ids = tokenizer(piece, add_special_tokens=False)["input_ids"]
            ids.extend(ws_ids)
        else:
            # Words are encoded without a synthetic leading space: any
            # preceding whitespace was already emitted verbatim, so the
            # character stream is preserved exactly.
            ids.extend(_encode_word(tokenizer, piece, leading_space=False))
    return ids


def retokenize(
    text: str,
    tokenizer: Any,
    *,
    mode: str = "word",
    add_special_tokens: bool = False,
) -> list[int]:
    """Return raw ``input_ids`` for ``text`` under forced retokenization.

    Special tokens inside ``text`` (chat-template markers) are preserved
    verbatim; only content segments are re-encoded per ``mode``.
    """
    ids: list[int] = []
    for span in split_special_tokens(text, tokenizer):
        if span.is_special:
            token_id = tokenizer.convert_tokens_to_ids(span.text)
            if isinstance(token_id, int) and token_id >= 0:
                ids.append(token_id)
            else:
                # Unknown "special-looking" string: encode as content.
                ids.extend(retokenize_content(span.text, tokenizer, mode=mode))
        else:
            ids.extend(retokenize_content(span.text, tokenizer, mode=mode))
    return ids
