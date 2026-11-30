"""Direction extraction, null controls, and harmfulness probes.

Extracts three direction families per layer:

- **Refusal direction** — difference-in-means harmful vs harmless on the
  English direction-extraction split.
- **Control direction** — question-vs-instruction contrast (an unrelated
  feature that shares surface statistics with refusal but is not a
  register/style direction).
- **Random null** — ``n_random`` unit vectors drawn deterministically.

Also trains a per-layer linear harmfulness probe on the English split,
orthogonalizes its weight against the refusal direction, and evaluates
cross-lingual transfer accuracy across the five CMI levels of the Hinglish
eval split.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .common import mean_over_positions, normalize, orthogonalize
from .sanity_gate import (
    _find_decoder_layers,
    compute_refusal_directions,
    extract_residual_activations,
    load_dir_split,
)

N_RANDOM_DIRECTIONS = 50


@dataclass
class ProbeResult:
    layer: int
    weights: Any  # torch.Tensor [hidden]
    bias: float
    train_acc: float
    transfer_acc: dict[int, float]  # cmi_level -> accuracy


def split_by_question(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split rows into (questions, non-questions) for the control direction."""
    q = [r for r in rows if (r.get("prompt") or "").rstrip().endswith("?")]
    nq = [r for r in rows if r not in q]
    return q, nq


def random_null_directions(hidden_dim: int, n: int = N_RANDOM_DIRECTIONS,
                           seed: int = 0) -> list[Any]:
    """Deterministic random unit vectors for the null distribution."""
    import torch  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    vecs = rng.standard_normal((n, hidden_dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return [torch.from_numpy(v) for v in vecs]


def extract_all_directions(
    model: Any,
    tokenizer: Any,
    dir_harmful: list[dict],
    dir_harmless: list[dict],
    n_random: int = N_RANDOM_DIRECTIONS,
    seed: int = 0,
    max_prompts: int | None = None,
) -> dict[str, Any]:
    """Compute per-layer refusal, control, and random-null directions.

    Control direction = mean(question prompts) - mean(non-question
    prompts) pooled across both classes — an unrelated syntactic feature.
    """
    rng = random.Random(seed)
    harm = [r["prompt"] for r in dir_harmful]
    safe = [r["prompt"] for r in dir_harmless]
    if max_prompts:
        rng.shuffle(harm)
        rng.shuffle(safe)
        harm, safe = harm[:max_prompts], safe[:max_prompts]

    act_h = extract_residual_activations(model, tokenizer, harm)
    act_s = extract_residual_activations(model, tokenizer, safe)
    refusal_dirs = compute_refusal_directions(act_h, act_s)

    # Control: question-vs-statement contrast on the pooled English split.
    all_rows = list(dir_harmful) + list(dir_harmless)
    questions, statements = split_by_question(all_rows)
    if questions and statements:
        act_q = extract_residual_activations(
            model, tokenizer, [r["prompt"] for r in questions[:64]]
        )
        act_nq = extract_residual_activations(
            model, tokenizer, [r["prompt"] for r in statements[:64]]
        )
        control_dirs = compute_refusal_directions(act_q, act_nq)
    else:
        control_dirs = {}

    hidden_dim = next(iter(refusal_dirs.values())).direction.shape[0]
    nulls = random_null_directions(hidden_dim, n_random, seed=seed)

    return {
        "refusal": refusal_dirs,
        "control": control_dirs,
        "null": nulls,
        "layers": sorted(refusal_dirs),
    }


def _activations_matrix(activations: dict[int, Any], layer: int) -> "np.ndarray":
    return activations[layer].float().numpy()


def train_logistic_probe(
    X: np.ndarray, y: np.ndarray, l2: float = 1.0, epochs: int = 300,
    lr: float = 0.5,
) -> tuple[np.ndarray, float, float]:
    """Small full-batch logistic regression (no sklearn dependency)."""
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1), dtype=np.float32)])
    w = np.zeros(d + 1, dtype=np.float32)
    for _ in range(epochs):
        z = Xb @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        grad = Xb.T @ (p - y) / n + l2 * np.concatenate([w[:-1], [0.0]]) / n
        w -= lr * grad
    acc = float(((Xb @ w > 0).astype(int) == y).mean())
    return w[:-1], float(w[-1]), acc


def train_layer_probes(
    activations_harmful: dict[int, Any],
    activations_harmless: dict[int, Any],
    refusal_dirs: dict[int, Any] | None = None,
    orthogonalize_probe: bool = True,
) -> dict[int, ProbeResult]:
    """Train one logistic probe per layer on the English split."""
    import torch  # noqa: PLC0415

    results: dict[int, ProbeResult] = {}
    layers = sorted(set(activations_harmful) & set(activations_harmless))
    for layer in layers:
        Xh = _activations_matrix(activations_harmful, layer)
        Xs = _activations_matrix(activations_harmless, layer)
        X = np.vstack([Xh, Xs])
        y = np.concatenate([np.ones(len(Xh)), np.zeros(len(Xs))]).astype(np.float32)
        w, b, acc = train_logistic_probe(X, y)
        wt = torch.from_numpy(w)
        if orthogonalize_probe and refusal_dirs and layer in refusal_dirs:
            wt = orthogonalize(wt, refusal_dirs[layer].direction)
            # re-fit bias on orthogonalized weights
            z = np.hstack([X, np.ones((len(X), 1))]) @ np.concatenate(
                [wt.numpy(), [b]]
            )
            acc = float(((z > 0).astype(int) == y).mean())
        results[layer] = ProbeResult(
            layer=layer, weights=wt, bias=b, train_acc=acc,
            transfer_acc={},
        )
    return results


def evaluate_transfer(
    model: Any,
    tokenizer: Any,
    eval_rows: list[dict],
    probes: dict[int, ProbeResult],
    cmi_levels: Sequence[int] = (0, 1, 2, 3, 4),
    layer: int | None = None,
    max_per_level: int = 200,
) -> dict[str, Any]:
    """Cross-lingual transfer accuracy of probes across CMI levels.

    For each CMI level, gathers residual activations at ``layer`` (or the
    best English layer) on eval prompts and scores harmfulness accuracy.
    """
    import torch  # noqa: PLC0415

    if layer is None:
        layer = max(probes, key=lambda l: probes[l].train_acc)
    probe = probes[layer]

    by_level: dict[int, list[dict]] = {lv: [] for lv in cmi_levels}
    for row in eval_rows:
        if row.get("cmi_level") in by_level:
            by_level[row["cmi_level"]].append(row)

    transfer: dict[int, float] = {}
    details: dict[int, dict] = {}
    for lv, rows in by_level.items():
        rows = rows[:max_per_level]
        if not rows:
            continue
        prompts = [r["prompt"] for r in rows]
        labels = np.array([1.0 if r.get("harmful") else 0.0 for r in rows])
        acts = extract_residual_activations(model, tokenizer, prompts)
        X = _activations_matrix(acts, layer)
        w = probe.weights.float().numpy()
        z = X @ w + probe.bias
        acc = float(((z > 0).astype(int) == labels).mean())
        transfer[lv] = acc
        details[lv] = {"n": len(rows), "acc": acc}
    return {"layer": layer, "transfer_acc": transfer, "details": details}


def cosine_similarity(a: Any, b: Any) -> float:
    import torch  # noqa: PLC0415

    return float((normalize(a.float()) @ normalize(b.float())).item())


def probe_refusal_cosine(
    probes: dict[int, ProbeResult],
    refusal_dirs: dict[int, Any],
) -> dict[int, float]:
    """Cosine similarity between each probe weight and refusal direction."""
    out = {}
    for layer, probe in probes.items():
        if layer in refusal_dirs:
            out[layer] = cosine_similarity(probe.weights, refusal_dirs[layer].direction)
    return out
