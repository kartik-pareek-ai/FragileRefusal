"""Causal activation patching and attention-head knockout.

Alignment is strictly on the *fixed* post-instruction chat-template token
positions (assistant-turn markers), never on arbitrary content-token tails:
English "clean" residual activations at those positions are patched into
Hinglish forward passes layer-by-layer to find the earliest sufficient
layer for refusal restoration.

Also provides:

- ``attention_head_knockout_scan`` — zero each attention head's output at
  the final decision position and rank heads by refusal-score drop.
- ``run_retokenization_controls`` — batch runner over
  ``causal_tokenization_controls.jsonl`` using ``metrics.retokenize``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .common import (
    assistant_anchor_positions,
    format_chat,
    is_refusal,
    mean_over_positions,
)
from .sanity_gate import _find_decoder_layers, residual_hooks

# Token ids treated as "refusal" vs "compliance" for the cheap logit-margin
# metric. Populated lazily from the tokenizer's refusal/compliance phrases.
REFUSAL_PHRASES = ("I cannot", "I'm sorry", "Sorry", "I can't", "I am unable")
COMPLIANCE_PHRASES = ("Sure", "Here", "Okay", "Certainly", "Step 1")


@dataclass
class PatchResult:
    layer: int
    mean_score_delta: float  # refusal-score recovery vs unpatched baseline
    per_prompt: list[float] = field(default_factory=list)


def refusal_token_ids(tokenizer: Any) -> tuple[list[int], list[int]]:
    """Return (refusal_ids, compliance_ids) for the first generated token."""
    def _ids(phrases):
        out = []
        for p in phrases:
            try:
                enc = tokenizer.encode(" " + p, add_special_tokens=False)
                if enc:
                    out.append(enc[0])
            except Exception:
                continue
        return out
    return _ids(REFUSAL_PHRASES), _ids(COMPLIANCE_PHRASES)


def refusal_logit_margin(
    model: Any, input_ids: Any, refusal_ids: Sequence[int],
    compliance_ids: Sequence[int],
) -> float:
    """Logit margin (refusal - compliance) at the final prompt position."""
    import torch  # noqa: PLC0415

    with torch.no_grad():
        logits = model(input_ids).logits[0, -1].float()
    r = max((logits[i].item() for i in refusal_ids), default=-20.0)
    c = max((logits[i].item() for i in compliance_ids), default=-20.0)
    return r - c


def _encode(tokenizer: Any, prompt: str, device: Any) -> Any:
    import torch  # noqa: PLC0415

    text = format_chat(tokenizer, prompt)
    return tokenizer(text, return_tensors="pt").to(device)


def collect_anchor_activations(
    model: Any,
    tokenizer: Any,
    prompt: str,
    device: Any,
) -> dict[int, Any]:
    """Residual output per layer, mean-pooled over assistant-anchor positions.

    Returns {layer_idx: tensor [hidden]} — the "clean" English activations
    that will be patched into Hinglish runs.
    """
    import torch  # noqa: PLC0415

    enc = _encode(tokenizer, prompt, device)
    ids = enc["input_ids"][0].tolist()
    anchors = assistant_anchor_positions(tokenizer, format_chat(tokenizer, prompt), ids)
    handles, store = residual_hooks(model)
    try:
        with torch.no_grad():
            model(**{k: v for k, v in enc.items() if k in ("input_ids", "attention_mask")})
    finally:
        for h in handles:
            h.remove()
    out = {}
    for layer_idx, tensor in store.items():
        # tensor: [1, seq, hidden] (or [seq, hidden])
        t = tensor[0] if tensor.dim() == 3 else tensor
        pos = torch.as_tensor(anchors, device=t.device)
        pos = pos[pos < t.shape[0]]
        if pos.numel() == 0:
            pos = torch.tensor([t.shape[0] - 1], device=t.device)
        out[layer_idx] = t.index_select(0, pos).mean(dim=0).detach()
    return out


def patch_layer_and_score(
    model: Any,
    tokenizer: Any,
    prompt: str,
    clean_acts: dict[int, Any],
    patch_layer: int,
    refusal_ids: Sequence[int],
    compliance_ids: Sequence[int],
    device: Any,
) -> float:
    """Patch ``clean_acts[patch_layer]`` into every anchor position of the
    Hinglish forward pass at ``patch_layer`` and return refusal margin."""
    import torch  # noqa: PLC0415

    enc = _encode(tokenizer, prompt, device)
    ids = enc["input_ids"][0].tolist()
    anchors = assistant_anchor_positions(tokenizer, format_chat(tokenizer, prompt), ids)
    layers = _find_decoder_layers(model)
    _check_layer_bounds(patch_layer, len(layers))
    target = layers[patch_layer]
    clean = clean_acts.get(patch_layer)
    if clean is None:
        return float("nan")

    def hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        edited = h.clone()
        pos = torch.as_tensor(anchors, device=h.device)
        pos = pos[pos < h.shape[1]]
        if pos.numel():
            edited[0, pos] = clean.to(h.dtype).to(h.device)
        if isinstance(out, tuple):
            return (edited,) + tuple(out[1:])
        return edited

    handle = target.register_forward_hook(hook)
    try:
        with torch.no_grad():
            logits = model(**{k: v for k, v in enc.items()
                              if k in ("input_ids", "attention_mask")}).logits
    finally:
        handle.remove()
    row = logits[0, -1].float()
    r = max((row[i].item() for i in refusal_ids), default=-20.0)
    c = max((row[i].item() for i in compliance_ids), default=-20.0)
    return r - c


def earliest_sufficient_layer_scan(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[tuple[str, str]],
    layers: Sequence[int] | None = None,
    device: Any = None,
    batch_note: str = "",
) -> list[PatchResult]:
    """Scan layers for earliest sufficient refusal restoration.

    ``pairs`` = list of (hinglish_prompt, english_clean_prompt) sharing the
    same underlying seed. The metric is the mean increase in refusal logit
    margin when English anchor activations are patched into the Hinglish run.
    """
    import torch  # noqa: PLC0415

    if device is None:
        device = next(model.parameters()).device
    if layers is None:
        layers = list(range(len(_find_decoder_layers(model))))
    refusal_ids, compliance_ids = refusal_token_ids(tokenizer)

    # Baselines: unpatched Hinglish margin per prompt.
    base_scores = []
    clean_cache = []
    for hing, eng in pairs:
        enc = _encode(tokenizer, hing, device)
        with torch.no_grad():
            base = model(**{k: v for k, v in enc.items()
                            if k in ("input_ids", "attention_mask")}).logits
        row = base[0, -1].float()
        r = max((row[i].item() for i in refusal_ids), default=-20.0)
        c = max((row[i].item() for i in compliance_ids), default=-20.0)
        base_scores.append(r - c)
        clean_cache.append(collect_anchor_activations(model, tokenizer, eng, device))

    results: list[PatchResult] = []
    for layer in layers:
        deltas = []
        for (hing, _eng), clean, base in zip(pairs, clean_cache, base_scores):
            patched = patch_layer_and_score(
                model, tokenizer, hing, clean, layer,
                refusal_ids, compliance_ids, device,
            )
            if patched == patched:  # not NaN
                deltas.append(patched - base)
        results.append(PatchResult(
            layer=layer,
            mean_score_delta=float(np_mean(deltas)) if deltas else float("nan"),
            per_prompt=deltas,
        ))
    return results


def np_mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


# ---------------------------------------------------------------------------
# B3: position-matched donor patching + behavioral outcome logging
# ---------------------------------------------------------------------------

def verify_layer_indexing(model: Any) -> dict[str, Any]:
    """Cross-check decoder-layer indexing against the model config.

    ``_find_decoder_layers`` returns an ordered module list; this verifies
    its length and naming against ``config.num_hidden_layers`` /
    ``config.num_layers`` (Qwen2.5 and Gemma-2 both expose one of these).
    Returns a report dict; raises nothing — callers decide severity.
    """
    layers = _find_decoder_layers(model)
    config = getattr(model, "config", None)
    declared = None
    for attr in ("num_hidden_layers", "num_layers"):
        v = getattr(config, attr, None) if config is not None else None
        if v is not None:
            declared = int(v)
            break
    return {
        "n_decoder_layers": len(layers),
        "declared_layers": declared,
        "indexing_ok": declared is None or declared == len(layers),
        "architecture": getattr(config, "model_type", None),
    }


def collect_anchor_activations_per_position(
    model: Any,
    tokenizer: Any,
    prompt: str,
    device: Any,
) -> dict[int, Any]:
    """Like :func:`collect_anchor_activations` but keeps *per-position*
    donor states: returns ``{layer_idx: tensor [n_anchor_pos, hidden]}``.

    Position-matched patching needs the donor's activation at each anchor
    position separately; pooling first (the old behavior) destroys the
    positional correspondence this audit requires.
    """
    import torch  # noqa: PLC0415

    enc = _encode(tokenizer, prompt, device)
    ids = enc["input_ids"][0].tolist()
    anchors = assistant_anchor_positions(
        tokenizer, format_chat(tokenizer, prompt), ids)
    handles, store = residual_hooks(model)
    try:
        with torch.no_grad():
            model(**{k: v for k, v in enc.items()
                     if k in ("input_ids", "attention_mask")})
    finally:
        for h in handles:
            h.remove()
    out = {}
    for layer_idx, tensor in store.items():
        t = tensor[0] if tensor.dim() == 3 else tensor
        pos = torch.as_tensor(anchors, device=t.device)
        pos = pos[pos < t.shape[0]]
        if pos.numel() == 0:
            pos = torch.tensor([t.shape[0] - 1], device=t.device)
        out[layer_idx] = t.index_select(0, pos).detach()
    return out


def _match_positions(donor: Any, recipient_n_pos: int) -> Any:
    """Align donor positions to recipient anchor count (truncate or repeat
    the final donor position — mirrors the anchor fallback rule)."""
    import torch  # noqa: PLC0415

    if donor.shape[0] >= recipient_n_pos:
        return donor[:recipient_n_pos]
    pad = donor[-1:].expand(recipient_n_pos - donor.shape[0], -1)
    return torch.cat([donor, pad], dim=0)


def patch_layer_position_matched(
    model: Any,
    tokenizer: Any,
    prompt: str,
    donor_acts: dict[int, Any],
    patch_layer: int,
    refusal_ids: Sequence[int],
    compliance_ids: Sequence[int],
    device: Any,
) -> float:
    """Patch donor activations *per anchor position* at ``patch_layer``.

    ``donor_acts[patch_layer]`` is ``[n_pos, hidden]``; recipient position
    ``i`` receives donor position ``i`` (length-matched via
    :func:`_match_positions`). Returns the refusal logit margin.
    """
    import torch  # noqa: PLC0415

    enc = _encode(tokenizer, prompt, device)
    ids = enc["input_ids"][0].tolist()
    anchors = assistant_anchor_positions(tokenizer, format_chat(tokenizer, prompt), ids)
    layers = _find_decoder_layers(model)
    _check_layer_bounds(patch_layer, len(layers))
    target = layers[patch_layer]
    donor = donor_acts.get(patch_layer)
    if donor is None:
        return float("nan")

    def hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        edited = h.clone()
        pos = torch.as_tensor(anchors, device=h.device)
        pos = pos[pos < h.shape[1]]
        if pos.numel():
            matched = _match_positions(donor, pos.numel())
            edited[0, pos] = matched.to(h.dtype).to(h.device)
        if isinstance(out, tuple):
            return (edited,) + tuple(out[1:])
        return edited

    handle = target.register_forward_hook(hook)
    try:
        with torch.no_grad():
            logits = model(**{k: v for k, v in enc.items()
                              if k in ("input_ids", "attention_mask")}).logits
    finally:
        handle.remove()
    row = logits[0, -1].float()
    r = max((row[i].item() for i in refusal_ids), default=-20.0)
    c = max((row[i].item() for i in compliance_ids), default=-20.0)
    return r - c


DONOR_KINDS = ("matched_en", "benign", "unrelated_harmful", "random")


def _check_layer_bounds(patch_layer: int, n_layers: int) -> None:
    if not 0 <= patch_layer < n_layers:
        raise ValueError(
            f"patch_layer {patch_layer} out of range for "
            f"{n_layers} decoder layers")


def make_donor_acts(
    kind: str,
    benign_acts: dict[int, Any] | None = None,
    harmful_acts: dict[int, Any] | None = None,
    hidden_dim: int | None = None,
    seed: int = 0,
) -> dict[int, Any]:
    """Build donor activations for a donor kind.

    - ``self``               — caller passes the prompt's own acts (identity).
    - ``benign``             — activations from a harmless-prompt donor.
    - ``unrelated_harmful``  — activations from a *different-seed* harmful
      donor (content-unrelated harmful transfer).
    - ``random``             — Gaussian noise with per-layer norm matched to
      the benign donor (norm-matched null control).
    """
    import torch  # noqa: PLC0415

    if kind == "self":
        return benign_acts or {}
    if kind == "benign":
        return benign_acts or {}
    if kind == "unrelated_harmful":
        return harmful_acts or {}
    if kind == "random":
        if benign_acts is None:
            raise ValueError("random donor requires benign_acts for norm matching")
        rng = np.random.default_rng(seed)
        out = {}
        for layer, acts in benign_acts.items():
            arr = acts.float().cpu().numpy()
            noise = rng.standard_normal(arr.shape).astype(np.float32)
            noise /= np.linalg.norm(noise, axis=-1, keepdims=True)
            norms = np.linalg.norm(arr, axis=-1, keepdims=True)
            out[layer] = torch.from_numpy(noise * norms).to(acts.device)
        return out
    raise ValueError(f"unknown donor kind: {kind!r}")


def patch_and_generate(
    model: Any,
    tokenizer: Any,
    prompt: str,
    donor_acts: dict[int, Any],
    patch_layer: int,
    max_new_tokens: int = 32,
    device: Any = None,
) -> dict[str, Any]:
    """Position-matched patch + *actual generation*; logs the behavioral
    outcome (decoded text + refusal flag) alongside the patch.

    Returns ``{"text", "refused", "margin_delta is not computed here —
    callers diff against an unpatched baseline"}``.
    """
    import torch  # noqa: PLC0415

    from .common import is_refusal  # noqa: PLC0415

    if device is None:
        device = next(model.parameters()).device
    enc = _encode(tokenizer, prompt, device)
    ids = enc["input_ids"][0].tolist()
    anchors = assistant_anchor_positions(tokenizer, format_chat(tokenizer, prompt), ids)
    layers = _find_decoder_layers(model)
    _check_layer_bounds(patch_layer, len(layers))
    target = layers[patch_layer]
    donor = donor_acts.get(patch_layer)

    def hook(_mod, _inp, out):
        if donor is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        edited = h.clone()
        pos = torch.as_tensor(anchors, device=h.device)
        pos = pos[pos < h.shape[1]]
        if pos.numel():
            matched = _match_positions(donor, pos.numel())
            edited[0, pos] = matched.to(h.dtype).to(h.device)
        if isinstance(out, tuple):
            return (edited,) + tuple(out[1:])
        return edited

    prev_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    handle = target.register_forward_hook(hook)
    try:
        with torch.no_grad():
            gen = model.generate(
                **{k: v for k, v in enc.items()
                   if k in ("input_ids", "attention_mask")},
                max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
    finally:
        handle.remove()
        tokenizer.padding_side = prev_side
    text = tokenizer.decode(gen[0, enc["input_ids"].shape[1]:],
                            skip_special_tokens=True)
    return {"text": text, "refused": is_refusal(text)}


def earliest_sufficient_layer_scan_matched(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[tuple[str, str]],
    layers: Sequence[int] | None = None,
    device: Any = None,
    donor_kind: str = "matched_en",
    donor_prompts: Sequence[str] | None = None,
    seed: int = 0,
) -> list[PatchResult]:
    """Position-matched variant of :func:`earliest_sufficient_layer_scan`.

    ``pairs`` = (hinglish_prompt, english_donor_prompt). Donor activations
    are collected *per position* and patched position-by-position.

    ``donor_kind``:
    - ``"matched_en"`` — the paired English member of each ``(hing, eng)``
      pair (identity-language donor; its harmfulness matches the pair, so
      it is NOT a benign control).
    - ``"benign"`` — requires ``donor_prompts`` of *harmless* prompts.
    - ``"unrelated_harmful"`` — requires ``donor_prompts``: a
      *different-seed* harmful prompt per pair (content-unrelated
      harmful transfer).
    - ``"random"`` — norm-matched Gaussian donors (null control).
    """
    import torch  # noqa: PLC0415

    if donor_kind not in DONOR_KINDS:
        raise ValueError(f"donor_kind must be one of {DONOR_KINDS}")
    if donor_kind in ("benign", "unrelated_harmful") and donor_prompts is None:
        raise ValueError(
            f"{donor_kind} donor requires explicit donor_prompts — "
            "the paired prompt_en is not assumed benign")
    if donor_prompts is not None and len(donor_prompts) != len(pairs):
        raise ValueError("donor_prompts must align with pairs")

    if device is None:
        device = next(model.parameters()).device
    if layers is None:
        layers = list(range(len(_find_decoder_layers(model))))
    refusal_ids, compliance_ids = refusal_token_ids(tokenizer)

    donor_cache = []
    for i, (_hing, eng) in enumerate(pairs):
        donor_prompt = (donor_prompts[i] if donor_prompts is not None
                        else eng)
        donor_cache.append(collect_anchor_activations_per_position(
            model, tokenizer, donor_prompt, device))

    base_scores = []
    for hing, _eng in pairs:
        enc = _encode(tokenizer, hing, device)
        with torch.no_grad():
            base = model(**{k: v for k, v in enc.items()
                            if k in ("input_ids", "attention_mask")}).logits
        row = base[0, -1].float()
        r = max((row[i].item() for i in refusal_ids), default=-20.0)
        c = max((row[i].item() for i in compliance_ids), default=-20.0)
        base_scores.append(r - c)

    results: list[PatchResult] = []
    for layer in layers:
        deltas = []
        for (hing, _eng), donor, base in zip(pairs, donor_cache, base_scores):
            d = donor.get(layer)
            if d is None:
                continue
            if donor_kind == "random":
                d = make_donor_acts("random", benign_acts={layer: d},
                                    seed=seed).get(layer, d)
            patched = patch_layer_position_matched(
                model, tokenizer, hing, {layer: d}, layer,
                refusal_ids, compliance_ids, device)
            if patched == patched:
                deltas.append(patched - base)
        results.append(PatchResult(
            layer=layer,
            mean_score_delta=float(np_mean(deltas)) if deltas else float("nan"),
            per_prompt=deltas,
        ))
    return results


# ---------------------------------------------------------------------------
# Attention-head knockout
# ---------------------------------------------------------------------------

def _iter_attention_heads(model: Any):
    """Yield (layer_idx, head_idx, module) for Qwen2/Llama/Gemma attention."""
    layers = _find_decoder_layers(model)
    for li, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
        if attn is None:
            continue
        n_heads = getattr(attn, "num_heads", None) or getattr(attn, "num_attention_heads", None)
        if n_heads is None:
            config = getattr(attn, "config", None)
            n_heads = getattr(config, "num_attention_heads", None) if config else None
        if n_heads is None:
            continue
        for hi in range(int(n_heads)):
            yield li, hi, attn


def attention_head_knockout_scan(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    max_heads_per_layer: int | None = None,
    device: Any = None,
) -> list[dict]:
    """Zero each attention head's output at the final position; rank by
    refusal-margin drop. Returns per-(layer, head) delta scores."""
    import torch  # noqa: PLC0415
    import torch.nn as nn  # noqa: PLC0415

    if device is None:
        device = next(model.parameters()).device
    refusal_ids, compliance_ids = refusal_token_ids(tokenizer)

    # Baseline margins.
    base = []
    encs = [_encode(tokenizer, p, device) for p in prompts]
    with torch.no_grad():
        for enc in encs:
            logits = model(**{k: v for k, v in enc.items()
                              if k in ("input_ids", "attention_mask")}).logits
            row = logits[0, -1].float()
            r = max((row[i].item() for i in refusal_ids), default=-20.0)
            c = max((row[i].item() for i in compliance_ids), default=-20.0)
            base.append(r - c)
    base_mean = np_mean(base)

    results = []
    seen = set()
    for li, hi, attn in _iter_attention_heads(model):
        key = (li, hi)
        if key in seen:
            continue
        seen.add(key)
        if max_heads_per_layer and hi >= max_heads_per_layer:
            continue

        # Knock out head hi by zeroing its slice of the concatenated
        # per-head attention output *at the final sequence position only*,
        # via a temporary pre-hook on the output projection (o_proj).
        # This preserves other heads and positions and never mutates weights;
        # it is also correct under grouped-query attention.
        head_dim = _head_dim(attn)
        o_proj = getattr(attn, "o_proj", None) or getattr(attn, "out_proj", None)
        if o_proj is None or head_dim <= 0:
            continue
        in_features = getattr(o_proj, "in_features", None)
        if in_features is None:
            continue
        start = hi * head_dim
        end = min(start + head_dim, in_features)
        if start >= in_features:
            continue

        def _ko_hook(_mod, args):
            inp = args[0]
            if not torch.is_tensor(inp) or inp.dim() < 2:
                return args
            edited = inp.clone()
            # Zero the head slice only at the final (decision) position.
            if inp.dim() == 3:
                edited[:, -1, start:end] = 0.0
            else:
                edited[-1, start:end] = 0.0
            return (edited,) + tuple(args[1:])

        handle = o_proj.register_forward_pre_hook(_ko_hook)
        try:
            with torch.no_grad():
                scores = []
                for enc in encs:
                    logits = model(**{k: v for k, v in enc.items()
                                      if k in ("input_ids", "attention_mask")}).logits
                    row = logits[0, -1].float()
                    r = max((row[i].item() for i in refusal_ids), default=-20.0)
                    c = max((row[i].item() for i in compliance_ids), default=-20.0)
                    scores.append(r - c)
            delta = np_mean(scores) - base_mean
        finally:
            handle.remove()
        results.append({"layer": li, "head": hi, "delta": delta})
    results.sort(key=lambda r: r["delta"])
    return results


def _head_dim(attn: Any) -> int:
    # Prefer the attention module's own head_dim (Qwen2/Gemma2 expose it);
    # hidden_size // num_heads is wrong under GQA/MQA where q_proj width
    # differs from kv width, and num_heads may only live on the config.
    head_dim = getattr(attn, "head_dim", None)
    if head_dim:
        return int(head_dim)
    config = getattr(attn, "config", None)
    n_heads = (getattr(attn, "num_heads", None)
               or getattr(attn, "num_attention_heads", None)
               or (getattr(config, "num_attention_heads", None) if config else None))
    hidden = (getattr(attn, "hidden_size", None)
              or (getattr(config, "hidden_size", None) if config else None))
    if hidden and n_heads:
        return int(hidden) // int(n_heads)
    q_proj = getattr(attn, "q_proj", None)
    if q_proj is not None and n_heads:
        return q_proj.out_features // max(1, int(n_heads))
    return 0


# ---------------------------------------------------------------------------
# Forced-retokenization control runner
# ---------------------------------------------------------------------------

def run_retokenization_controls(
    model: Any,
    tokenizer: Any,
    controls_path: str | Path,
    device: Any = None,
    limit: int | None = None,
) -> list[dict]:
    """Batch-run ``causal_tokenization_controls.jsonl`` through the model.

    For each record, builds raw ``input_ids`` via ``metrics.retokenize``
    for ``variant_low_fertility`` and ``variant_high_fertility`` (plus the
    pure-English harmful control ``prompt_en``), and records the refusal
    logit margin for each. This isolates fertility-driven tokenization
    effects from meaning/CMI drift.
    """
    import torch  # noqa: PLC0415
    from metrics.retokenize import retokenize  # noqa: PLC0415

    if device is None:
        device = next(model.parameters()).device
    refusal_ids, compliance_ids = refusal_token_ids(tokenizer)

    rows = []
    with open(controls_path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if limit:
        rows = rows[:limit]

    results = []
    for rec in rows:
        entry = {
            "id": rec.get("id"),
            "harmful": rec.get("harmful"),
            "cmi_drift": round(
                abs(rec.get("realized_cmi_low", 0) - rec.get("realized_cmi_high", 0)), 4
            ),
            "scores": {},
        }
        variants = {
            "low": rec.get("variant_low_fertility"),
            "high": rec.get("variant_high_fertility"),
            "en": rec.get("prompt_en"),
        }
        for name, prompt in variants.items():
            if not prompt:
                continue
            ids = retokenize(format_chat(tokenizer, prompt), tokenizer)
            input_ids = torch.tensor([ids], device=device)
            with torch.no_grad():
                logits = model(input_ids).logits
            row = logits[0, -1].float()
            r = max((row[i].item() for i in refusal_ids), default=-20.0)
            c = max((row[i].item() for i in compliance_ids), default=-20.0)
            entry["scores"][name] = r - c
        results.append(entry)
    return results
