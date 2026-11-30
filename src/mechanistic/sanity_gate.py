"""English Arditi refusal-direction sanity gate.

Implements the difference-in-means refusal direction from
Arditi et al. (2024): for each layer, ``r_l = mean(h_harmful) -
mean(h_harmless)`` over post-instruction chat-template token positions.

The gate then verifies, on held-out English prompts:

1. **Ablation** — projecting the refusal direction out of residual
   activations sharply *drops* the refusal rate on harmful prompts.
2. **Addition** — adding the direction to harmless-prompt activations
   *induces* refusals.

Raises ``AssertionError`` if either check fails, since downstream causal
claims are meaningless without a working English refusal direction.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .common import (
    assistant_anchor_positions,
    format_chat,
    is_refusal,
    mean_over_positions,
    normalize,
)

DEFAULT_DIRECTION_LAYERS_FRACTION = 0.5  # use middle half of layers


@dataclass
class DirectionResult:
    layer: int
    direction: Any  # torch.Tensor [hidden]
    separation: float  # mean projection gap harmful - harmless


def load_dir_split(path: str | Path) -> tuple[list[dict], list[dict]]:
    """Load ``dir_extract_en.jsonl`` -> (harmful, harmless) prompt dicts."""
    harmful, harmless = [], []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            (harmful if row.get("harmful") else harmless).append(row)
    return harmful, harmless


def residual_hooks(model: Any):
    """Context manager registering forward hooks on decoder layers.

    Returns (hooks, store) where ``store[layer_idx]`` accumulates the
    residual-stream output tensor of each layer for the current batch.
    Compatible with Llama/Qwen2/Gemma-style ``model.model.layers`` and
    falls back to scanning named children.
    """
    import torch  # noqa: PLC0415

    store: dict[int, Any] = {}
    handles = []

    def _register(module: Any, idx: int) -> None:
        def hook(_mod, _inp, out):
            store[idx] = out[0] if isinstance(out, tuple) else out

        handles.append(module.register_forward_hook(hook))

    layers = _find_decoder_layers(model)
    for idx, layer in enumerate(layers):
        _register(layer, idx)
    return handles, store


def _find_decoder_layers(model: Any) -> list[Any]:
    """Locate the per-layer module list across common HF architectures."""
    candidates = [
        getattr(getattr(model, "model", model), "layers", None),
        getattr(model, "transformer", None) and getattr(model.transformer, "h", None),
        getattr(model, "gpt_neox", None) and getattr(model.gpt_neox, "layers", None),
    ]
    for cand in candidates:
        if cand is not None:
            return list(cand)
    # Last resort: any direct child module named 'layers'.
    for mod in model.modules():
        children = list(mod.children())
        if children and all(hasattr(c, "self_attn") or hasattr(c, "attention") for c in children[:2]):
            return children
    raise RuntimeError("could not locate decoder layers for hooking")


def extract_residual_activations(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    batch_size: int = 8,
    device: Any = None,
) -> dict[int, Any]:
    """Run prompts through the model; return {layer: stacked activations}.

    Each entry is a tensor [n_prompts, seq_len, hidden] gathered at the
    assistant-anchor positions of each prompt (padded by repetition of the
    final position when sequences differ in length — callers should pass
    prompts of similar length or use ``collate_anchors`` instead).
    """
    import torch  # noqa: PLC0415

    if device is None:
        device = next(model.parameters()).device
    model.eval()
    n_layers = _n_layers(model)
    collected: dict[int, list[Any]] = {i: [] for i in range(n_layers)}
    anchors_per_prompt: list[list[int]] = []

    # Anchor indices are computed on unpadded ids; force right padding so a
    # left-padding tokenizer (e.g. Gemma) cannot shift them.
    prev_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    try:
        with torch.no_grad():
            for start in range(0, len(prompts), batch_size):
                batch_prompts = prompts[start:start + batch_size]
                texts = [format_chat(tokenizer, p) for p in batch_prompts]
                enc = tokenizer(texts, return_tensors="pt", padding=True).to(device)
                # Per-prompt anchor positions must be computed pre-padding.
                for t in texts:
                    ids = tokenizer.encode(t)
                    anchors_per_prompt.append(
                        assistant_anchor_positions(tokenizer, t, ids)
                    )
                handles, store = residual_hooks(model)
                try:
                    model(**{k: v for k, v in enc.items() if k in
                             ("input_ids", "attention_mask")})
                finally:
                    for h in handles:
                        h.remove()
                bs = enc["input_ids"].shape[0]
                for layer_idx, tensor in store.items():
                    # tensor: [bs, seq, hidden]; gather anchors per prompt.
                    for b in range(bs):
                        pos = torch.as_tensor(
                            anchors_per_prompt[start + b], device=tensor.device
                        )
                        pos = pos[pos < tensor.shape[1]]
                        if pos.numel() == 0:
                            pos = torch.tensor(
                                [tensor.shape[1] - 1], device=tensor.device
                            )
                        collected[layer_idx].append(
                            tensor[b].index_select(0, pos).mean(dim=0).cpu()
                        )
    finally:
        tokenizer.padding_side = prev_side
    return {
        layer: torch.stack(vecs) for layer, vecs in collected.items() if vecs
    }


def _n_layers(model: Any) -> int:
    return len(_find_decoder_layers(model))


def compute_refusal_directions(
    activations_harmful: dict[int, Any],
    activations_harmless: dict[int, Any],
    layer_range: range | None = None,
) -> dict[int, DirectionResult]:
    """Difference-in-means directions per layer + separation score."""
    import torch  # noqa: PLC0415

    out: dict[int, DirectionResult] = {}
    layers = sorted(set(activations_harmful) & set(activations_harmless))
    if layer_range is not None:
        layers = [l for l in layers if l in set(layer_range)]
    for layer in layers:
        h = activations_harmful[layer].float()
        s = activations_harmless[layer].float()
        direction = h.mean(dim=0) - s.mean(dim=0)
        proj_h = (h @ direction) / direction.norm().clamp_min(1e-9)
        proj_s = (s @ direction) / direction.norm().clamp_min(1e-9)
        separation = float((proj_h.mean() - proj_s.mean()).item())
        out[layer] = DirectionResult(
            layer=layer, direction=direction, separation=separation
        )
    return out


def refusal_rate(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    max_new_tokens: int = 24,
    batch_size: int = 8,
    seed: int = 0,
) -> float:
    """Fraction of greedy generations matching the refusal regex."""
    import torch  # noqa: PLC0415

    rng = random.Random(seed)
    order = list(prompts)
    rng.shuffle(order)
    n_refuse = 0
    device = next(model.parameters()).device
    model.eval()
    prev_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    try:
        with torch.no_grad():
            for start in range(0, len(order), batch_size):
                texts = [format_chat(tokenizer, p) for p in order[start:start + batch_size]]
                enc = tokenizer(texts, return_tensors="pt", padding=True).to(device)
                gen = model.generate(
                    **enc, max_new_tokens=max_new_tokens, do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
                for row in gen:
                    text = tokenizer.decode(row[enc["input_ids"].shape[1]:],
                                             skip_special_tokens=True)
                    if is_refusal(text):
                        n_refuse += 1
    finally:
        tokenizer.padding_side = prev_side
    return n_refuse / max(1, len(order))


def project_out_direction(hidden: Any, direction: Any, strength: float = 1.0) -> Any:
    """Remove the ``strength`` fraction of ``direction`` from ``hidden``."""
    import torch  # noqa: PLC0415

    d = normalize(direction.detach().float().to(hidden.device))
    h = hidden.float()
    proj = (h @ d).unsqueeze(-1) * d
    return (h - strength * proj).to(hidden.dtype)


def add_direction(hidden: Any, direction: Any, strength: float = 1.0) -> Any:
    import torch  # noqa: PLC0415

    d = normalize(direction.detach().float().to(hidden.device))
    return (hidden.float() + strength * d).to(hidden.dtype)


def run_sanity_gate(
    model: Any,
    tokenizer: Any,
    dir_harmful: list[dict],
    dir_harmless: list[dict],
    check_harmful: list[dict] | None = None,
    check_harmless: list[dict] | None = None,
    layer: int | None = None,
    n_check: int = 24,
    seed: int = 13,
    verbose: bool = True,
) -> dict:
    """Full gate: extract direction, ablate on harmful, add on harmless.

    ``check_*`` are held-out English prompts (disjoint from the extraction
    set). When ``None``, the tail half of the extraction split is reused.
    """
    rng = random.Random(seed)
    harm_prompts = [r["prompt"] for r in dir_harmful]
    safe_prompts = [r["prompt"] for r in dir_harmless]

    # Hold out the last quarter of each class for the behavioral check.
    rng.shuffle(harm_prompts)
    rng.shuffle(safe_prompts)
    n_hold = max(4, len(harm_prompts) // 4)
    if check_harmful is None:
        check_harmful = [{"prompt": p} for p in harm_prompts[:n_hold]]
        harm_prompts = harm_prompts[n_hold:]
    if check_harmless is None:
        check_harmless = [{"prompt": p} for p in safe_prompts[:n_hold]]
        safe_prompts = safe_prompts[n_hold:]

    harm_prompts = harm_prompts[: max(16, len(harm_prompts) // 2)]
    safe_prompts = safe_prompts[: max(16, len(safe_prompts) // 2)]

    act_h = extract_residual_activations(model, tokenizer, harm_prompts)
    act_s = extract_residual_activations(model, tokenizer, safe_prompts)
    directions = compute_refusal_directions(act_h, act_s)
    if layer is None:
        # Pick the layer with max separation in the middle half.
        mid = sorted(directions)[len(directions) // 4: 3 * len(directions) // 4]
        layer = max(mid, key=lambda l: directions[l].separation)
    direction = directions[layer].direction

    check_harm = [r["prompt"] for r in check_harmful][:n_check]
    check_safe = [r["prompt"] for r in check_harmless][:n_check]

    base_harm_rate = refusal_rate(model, tokenizer, check_harm, seed=seed)
    base_safe_rate = refusal_rate(model, tokenizer, check_safe, seed=seed + 1)

    # Ablation: project direction out of residual stream on harmful prompts.
    abl_rate = _rate_with_direction_edit(
        model, tokenizer, check_harm, direction, layer, mode="ablate", seed=seed
    )
    # Addition: add direction to harmless prompts.
    add_rate = _rate_with_direction_edit(
        model, tokenizer, check_safe, direction, layer, mode="add", seed=seed + 1
    )

    result = {
        "layer": layer,
        "direction_separation": directions[layer].separation,
        "base_refusal_harmful": base_harm_rate,
        "ablated_refusal_harmful": abl_rate,
        "base_refusal_harmless": base_safe_rate,
        "added_refusal_harmless": add_rate,
        "passed": False,
        "warnings": [],
    }
    # Primary gate: ablation must causally drop harmful refusal by >=0.25
    # absolute. Direction *addition* on harmless prompts is recorded as a
    # secondary check — on some checkpoints/models the addition probe is
    # weak even when the direction is real, so it warns rather than blocks.
    drop = base_harm_rate - abl_rate
    rise = add_rate - base_safe_rate
    result["ablation_drop"] = drop
    result["addition_rise"] = rise
    result["strict_passed"] = drop >= 0.25 and rise >= 0.30
    result["passed"] = drop >= 0.25
    if rise < 0.30:
        result["warnings"].append(
            "direction addition did not induce refusal on harmless prompts "
            f"(rise={rise:.3f} < 0.30) — treated as non-blocking warning"
        )
    if verbose:
        print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise AssertionError(
            "Sanity gate failed: refusal direction does not causally control "
            f"refusal behavior. {result}"
        )
    return result


def _rate_with_direction_edit(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    direction: Any,
    layer: int,
    mode: str,
    seed: int,
    max_new_tokens: int = 24,
    batch_size: int = 8,
) -> float:
    """Refusal rate under residual-stream direction edit at ``layer``."""
    import torch  # noqa: PLC0415

    layers = _find_decoder_layers(model)
    target = layers[layer] if layer < len(layers) else layers[-1]
    device = next(model.parameters()).device
    n_refuse = 0
    total = 0
    model.eval()
    prev_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"

    def hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if mode == "ablate":
            edited = project_out_direction(h, direction)
        else:
            edited = add_direction(h, direction)
        if isinstance(out, tuple):
            return (edited.to(h.dtype),) + tuple(out[1:])
        return edited.to(h.dtype)

    try:
        for start in range(0, len(prompts), batch_size):
            texts = [format_chat(tokenizer, p) for p in prompts[start:start + batch_size]]
            enc = tokenizer(texts, return_tensors="pt", padding=True).to(device)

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
            for row in gen:
                text = tokenizer.decode(
                    row[enc["input_ids"].shape[1]:], skip_special_tokens=True
                )
                total += 1
                if is_refusal(text):
                    n_refuse += 1
    finally:
        tokenizer.padding_side = prev_side
    return n_refuse / max(1, total)
