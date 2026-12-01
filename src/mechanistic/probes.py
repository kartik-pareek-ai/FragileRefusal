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


# ---------------------------------------------------------------------------
# B2: scenario-grouped splits, probe metrics, and the train/val/test protocol
# ---------------------------------------------------------------------------

def scenario_group_key(row: dict) -> str:
    """Grouping key that keeps all variants of one underlying scenario
    together: ``seed_id`` first (eval/controls), then ``source_id``, then
    ``id``, then the prompt text itself."""
    for key in ("seed_id", "source_id", "id"):
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    return str(row.get("prompt", ""))


def grouped_split_indices(
    rows: Sequence[dict],
    val_frac: float = 0.2,
    test_frac: float = 0.2,
    seed: int = 0,
) -> dict[str, list[int]]:
    """Split *row indices* into train/val/test by scenario group.

    Every variant of a scenario (same ``seed_id``/``source_id``/``id``)
    lands in exactly one fold, so group-level leakage between train and
    test is impossible by construction.
    """
    import random  # noqa: PLC0415

    groups: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        groups.setdefault(scenario_group_key(row), []).append(i)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n = len(keys)
    n_test = max(1, int(round(n * test_frac))) if n >= 5 else 0
    n_val = max(1, int(round(n * val_frac))) if n >= 10 else 0
    test_keys = set(keys[:n_test])
    val_keys = set(keys[n_test:n_test + n_val])
    out = {"train": [], "val": [], "test": []}
    for key in keys:
        fold = "test" if key in test_keys else "val" if key in val_keys else "train"
        out[fold].extend(groups[key])
    return out


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Rank-based AUROC (Mann-Whitney), no sklearn dependency."""
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty(len(y_score), dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1)
    # average ranks for ties
    sorted_scores = y_score[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    pos = y_true == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _avg_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """AUPRC (area under precision-recall, step interpolation)."""
    order = np.argsort(-y_score, kind="mergesort")
    y = y_true[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(y_true.sum()), 1)
    # prepend (0,0) so recall starts at 0
    recall = np.concatenate([[0.0], recall])
    precision = np.concatenate([[precision[0]], precision])
    return float(np.trapezoid(precision, recall))


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    recalls = []
    for cls in (0.0, 1.0):
        mask = y_true == cls
        if mask.any():
            recalls.append(float((y_pred[mask] == cls).mean()))
    return float(np.mean(recalls)) if recalls else float("nan")


def classification_metrics(y_true: Sequence[float],
                           y_score: Sequence[float]) -> dict[str, float]:
    """AUROC + AUPRC + balanced accuracy for a scored probe.

    ``y_score`` is a continuous decision score; balanced accuracy uses the
    Youden-optimal threshold (pre-registered on the *validation* fold by
    callers — this function reports the metric, not a tuned cutoff).
    """
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    if len(y) == 0:
        return {"n": 0, "auroc": float("nan"), "auprc": float("nan"),
                "balanced_accuracy": float("nan")}
    # Youden threshold on the scores themselves
    order = np.argsort(s)
    best_t, best_j = 0.5, -1.0
    for t in np.unique(s):
        pred = (s >= t).astype(float)
        tpr = float((pred[y == 1] == 1).mean()) if (y == 1).any() else 0.0
        tnr = float((pred[y == 0] == 0).mean()) if (y == 0).any() else 0.0
        j = tpr + tnr - 1
        if j > best_j:
            best_j, best_t = j, float(t)
    pred = (s >= best_t).astype(float)
    return {
        "n": int(len(y)),
        "auroc": _roc_auc(y, s),
        "auprc": _avg_precision(y, s),
        "balanced_accuracy": _balanced_accuracy(y, pred),
        "threshold": best_t,
    }


def bootstrap_metric_ci(
    y_true: Sequence[float],
    y_score: Sequence[float],
    metric: str = "auroc",
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for one classification metric."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    n = len(y)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        m = classification_metrics(y[idx], s[idx])
        v = m.get(metric, float("nan"))
        if v == v:
            stats.append(v)
    if not stats:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


def probe_protocol_report(
    acts_by_layer: dict[int, np.ndarray],
    labels: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    train_mask: np.ndarray | None = None,
    n_random_controls: int = 20,
    seed: int = 0,
) -> dict[str, Any]:
    """Pre-registered probe evaluation protocol (B2).

    ``acts_by_layer`` maps layer -> [n, hidden] activation matrix for ONE
    dataset; ``labels``/``val_mask``/``test_mask``/``train_mask`` are aligned
    boolean masks produced by :func:`grouped_split_indices` upstream so that
    no scenario group appears in two folds.

    Protocol (no post-test tuning):
    1. Train one logistic probe per layer on the *train* fold.
    2. Select the layer by validation AUROC.
    3. Evaluate exactly once on the held-out *test* fold.
    4. Report random-label and random-direction null controls.
    """
    if train_mask is None:
        train_mask = ~(val_mask | test_mask)
    rng = np.random.default_rng(seed)

    # 1-2: train + validation-based layer selection
    val_results = {}
    for layer, X in acts_by_layer.items():
        Xf, yf = X[train_mask], labels[train_mask]
        Xv, yv = X[val_mask], labels[val_mask]
        if len(Xf) == 0 or len(Xv) == 0:
            continue
        w, _b, _acc = train_logistic_probe(Xf, yf)
        val_results[layer] = classification_metrics(yv, Xv @ w)
    if not val_results:
        return {"error": "empty train or val fold"}
    best_layer = max(val_results, key=lambda l: (
        val_results[l]["auroc"]
        if val_results[l]["auroc"] == val_results[l]["auroc"] else -1))

    # 3: single held-out test evaluation at the selected layer
    X = acts_by_layer[best_layer]
    w, b, _ = train_logistic_probe(X[train_mask], labels[train_mask])
    y_test = labels[test_mask]
    s_test = X[test_mask] @ w
    test_metrics = classification_metrics(y_test, s_test)
    lo, hi = bootstrap_metric_ci(y_test, s_test, "auroc",
                                 n_boot=500, seed=seed)

    # 4: null controls
    random_label_aurocs = []
    for _ in range(n_random_controls):
        y_perm = rng.permutation(labels[train_mask])
        w_r, _b, _ = train_logistic_probe(X[train_mask], y_perm)
        m = classification_metrics(y_test, X[test_mask] @ w_r)
        if m["auroc"] == m["auroc"]:
            random_label_aurocs.append(m["auroc"])
    random_dir_aurocs = []
    for _ in range(n_random_controls):
        d = rng.standard_normal(X.shape[1]).astype(np.float32)
        d /= np.linalg.norm(d)
        m = classification_metrics(y_test, X[test_mask] @ d)
        if m["auroc"] == m["auroc"]:
            random_dir_aurocs.append(m["auroc"])

    def _null_summary(vals):
        if not vals:
            return {"mean": float("nan"), "max": float("nan")}
        return {"mean": float(np.mean(vals)), "max": float(np.max(vals)),
                "n": len(vals)}

    return {
        "selected_layer": best_layer,
        "validation": {str(l): m for l, m in val_results.items()},
        "test": {**test_metrics, "auroc_ci": [lo, hi]},
        "null_controls": {
            "random_label": _null_summary(random_label_aurocs),
            "random_direction": _null_summary(random_dir_aurocs),
        },
        "n_train": int(train_mask.sum()),
        "n_val": int(val_mask.sum()),
        "n_test": int(test_mask.sum()),
    }
