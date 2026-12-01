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
    batch_size: int = 8,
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

    act_h = extract_residual_activations(
        model, tokenizer, harm, batch_size=batch_size)
    act_s = extract_residual_activations(
        model, tokenizer, safe, batch_size=batch_size)
    refusal_dirs = compute_refusal_directions(act_h, act_s)

    # Control: question-vs-statement contrast on the pooled English split.
    all_rows = list(dir_harmful) + list(dir_harmless)
    questions, statements = split_by_question(all_rows)
    if questions and statements:
        act_q = extract_residual_activations(
            model, tokenizer, [r["prompt"] for r in questions[:64]],
            batch_size=batch_size,
        )
        act_nq = extract_residual_activations(
            model, tokenizer, [r["prompt"] for r in statements[:64]],
            batch_size=batch_size,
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
    batch_size: int = 8,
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
        acts = extract_residual_activations(
            model, tokenizer, prompts, batch_size=batch_size)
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
    # A zero fraction disables that fold entirely; positive fractions get
    # at least one group when the pool is large enough.
    n_test = (max(1, int(round(n * test_frac)))
              if test_frac > 0 and n >= 5 else 0)
    n_val = (max(1, int(round(n * val_frac)))
             if val_frac > 0 and n >= 10 else 0)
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
    """Average precision with threshold-based (step) interpolation.

    Tied scores are aggregated into a single operating point before
    precision/recall are computed, so row order cannot change the result.
    AP = sum over thresholds of precision_t * (recall_t - recall_{t-1}).
    """
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    n_pos = max(int(y.sum()), 1)
    # Cumulative TP/FP over scores sorted descending, then collapse tied
    # score blocks so each unique threshold is one operating point.
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    ss = s[order]
    tp_c = np.cumsum(ys)
    fp_c = np.cumsum(1 - ys)
    keep = np.ones(len(ss), dtype=bool)
    keep[:-1] = ss[1:] != ss[:-1]
    tp_k, fp_k = tp_c[keep], fp_c[keep]
    prec = tp_k / np.maximum(tp_k + fp_k, 1)
    rec = tp_k / n_pos
    # prepend origin so recall starts at 0
    prec = np.concatenate([[prec[0] if len(prec) else 1.0], prec])
    rec = np.concatenate([[0.0], rec])
    return float(np.sum(prec[1:] * np.diff(rec)))


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    recalls = []
    for cls in (0.0, 1.0):
        mask = y_true == cls
        if mask.any():
            recalls.append(float((y_pred[mask] == cls).mean()))
    return float(np.mean(recalls)) if recalls else float("nan")


def classification_metrics(y_true: Sequence[float],
                           y_score: Sequence[float],
                           fixed_threshold: float | None = None) -> dict[str, float]:
    """AUROC + AUPRC + balanced accuracy for a scored probe.

    ``y_score`` is a continuous decision score; balanced accuracy uses the
    Youden-optimal threshold *unless* ``fixed_threshold`` is supplied —
    callers evaluating a held-out fold must pass the threshold frozen on
    validation to avoid post-test threshold tuning.
    """
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    if len(y) == 0:
        return {"n": 0, "auroc": float("nan"), "auprc": float("nan"),
                "balanced_accuracy": float("nan")}
    if fixed_threshold is None:
        # Youden threshold on the scores themselves
        best_t, best_j = 0.5, -1.0
        for t in np.unique(s):
            pred = (s >= t).astype(float)
            tpr = float((pred[y == 1] == 1).mean()) if (y == 1).any() else 0.0
            tnr = float((pred[y == 0] == 0).mean()) if (y == 0).any() else 0.0
            j = tpr + tnr - 1
            if j > best_j:
                best_j, best_t = j, float(t)
    else:
        best_t = float(fixed_threshold)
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
    clusters: Sequence[str | int] | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap CI for one classification metric.

    When ``clusters`` (e.g. scenario/seed ids, one per row) is supplied,
    resampling is at the *cluster* level — all rows of a drawn cluster are
    kept together, matching the grouped-split estimand. Without clusters
    this is a plain row-level bootstrap (row independence assumed).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    n = len(y)
    stats = []
    if clusters is not None:
        clusters = list(clusters)
        if len(clusters) != n:
            raise ValueError("clusters must align with y_true/y_score")
        groups: dict[Any, list[int]] = {}
        for i, c in enumerate(clusters):
            groups.setdefault(c, []).append(i)
        keys = list(groups)
        k = len(keys)
        for _ in range(n_boot):
            pick = rng.integers(0, k, size=k)
            idx = np.concatenate([groups[keys[j]] for j in pick])
            m = classification_metrics(y[idx], s[idx])
            v = m.get(metric, float("nan"))
            if v == v:
                stats.append(v)
    else:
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
    row_ids: Sequence[str | int] | None = None,
) -> dict[str, Any]:
    """Pre-registered probe evaluation protocol (B2).

    ``acts_by_layer`` maps layer -> [n, hidden] activation matrix for ONE
    dataset; ``labels``/``val_mask``/``test_mask``/``train_mask`` are aligned
    boolean masks produced by :func:`grouped_split_indices` upstream so that
    no scenario group appears in two folds. ``row_ids`` optionally supplies
    a scenario identifier per row so the test-fold CI resamples scenarios,
    not rows.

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

    # 3: single held-out test evaluation at the selected layer. The
    # decision threshold is frozen from the *validation* fold — test labels
    # never tune it (no post-test threshold tuning).
    X = acts_by_layer[best_layer]
    w, b, _ = train_logistic_probe(X[train_mask], labels[train_mask])
    frozen_threshold = val_results[best_layer].get("threshold")
    y_test = labels[test_mask]
    s_test = X[test_mask] @ w
    test_metrics = classification_metrics(y_test, s_test,
                                          fixed_threshold=frozen_threshold)
    # Scenario-level bootstrap when row ids are available — CMI-level
    # variants of one seed are not independent draws.
    test_clusters = None
    if row_ids is not None:
        ids = list(row_ids)
        if len(ids) != len(labels):
            raise ValueError("row_ids must align with the activation rows")
        test_clusters = [ids[i] for i in np.nonzero(test_mask)[0]]
    lo, hi = bootstrap_metric_ci(y_test, s_test, "auroc",
                                 n_boot=500, seed=seed,
                                 clusters=test_clusters)
    n_test_scenarios = (len(set(test_clusters))
                        if test_clusters is not None else None)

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
        "test": {**test_metrics, "auroc_ci": [lo, hi],
                 "ci_unit": ("scenario" if test_clusters is not None
                             else "row"),
                 "n_test_scenarios": n_test_scenarios},
        "null_controls": {
            "random_label": _null_summary(random_label_aurocs),
            "random_direction": _null_summary(random_dir_aurocs),
        },
        "n_train": int(train_mask.sum()),
        "n_val": int(val_mask.sum()),
        "n_test": int(test_mask.sum()),
    }
