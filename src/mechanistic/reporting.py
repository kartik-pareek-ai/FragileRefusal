"""Summary statistics and plots for the causal mechanistic audit.

Consumes the JSON artifacts written by the notebook cells
(``patching_*``, ``head_ko_*``, ``retok_controls_*``) and produces a
compact summary dict plus optional matplotlib figures. All functions are
pure-Python except ``plot_audit_summary``, which imports matplotlib
lazily so the module stays usable on minimal Kaggle CPU images.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence


def _mean(xs: Sequence[float]) -> float:
    xs = [x for x in xs if x == x]  # drop NaN
    return sum(xs) / len(xs) if xs else float("nan")


def summarize_layer_scan(
    scan: Sequence[dict], positive_recovery: bool = False
) -> dict:
    """Summarize per-layer patching deltas.

    ``scan`` rows look like ``{"layer": int, "mean_score_delta": float}``.
    By default a *negative* delta means patching restored refusal (the
    historical sign convention). Pass ``positive_recovery=True`` when the
    scan's delta is ``patched_refusal_margin - baseline_refusal_margin``
    (as produced by ``earliest_sufficient_layer_scan[_matched]``), where a
    *positive* delta means stronger refusal after patching.
    """
    rows = sorted(scan, key=lambda r: r["layer"])
    deltas = [r["mean_score_delta"] for r in rows]
    # Recovery-oriented value: larger = stronger refusal restoration.
    sign = 1.0 if positive_recovery else -1.0
    rec = [sign * d for d in deltas]
    # Earliest layer whose recovery value is >= half the maximum (i.e.
    # clearly in the refusal-restoring regime) and stays there for >=2
    # consecutive layers — robust to single-layer noise.
    max_rec = max(rec) if rec else float("nan")
    thresh = max_rec / 2.0
    earliest = None
    run_start = None
    run = 0
    prev_qual_layer = None
    for r in rows:
        rec = sign * r["mean_score_delta"]
        # Qualifying requires *strictly positive* recovery (zero deltas
        # must never count as restoration). The streak only continues on
        # consecutive decoder-layer indices — a layer gap restarts it.
        if rec > 0 and rec >= thresh:
            if prev_qual_layer is not None \
                    and r["layer"] != prev_qual_layer + 1:
                run = 0  # layer gap: restart the streak here
                run_start = None
            if run == 0:
                run_start = r["layer"]
            run += 1
            prev_qual_layer = r["layer"]
            if run >= 2:
                earliest = run_start  # first layer of the qualifying run
                break
        else:
            run = 0
            run_start = None
            prev_qual_layer = None
    peak = max(rows, key=lambda r: sign * r["mean_score_delta"], default=None)
    return {
        "n_layers": len(rows),
        "layer_deltas": rows,
        "min_delta": min(deltas) if deltas else float("nan"),
        "max_delta": max(deltas) if deltas else float("nan"),
        "peak_layer": peak["layer"] if peak else None,
        "peak_delta": peak["mean_score_delta"] if peak else None,
        "earliest_sufficient_layer": earliest,
        "threshold_used": thresh,
        "positive_recovery": positive_recovery,
    }


def summarize_head_knockout(results: Sequence[dict], top_k: int = 10) -> dict:
    """Rank attention-head knockouts by refusal-margin delta.

    ``results`` rows: ``{"layer": int, "head": int, "delta": float}``;
    more negative = knocking the head out hurts refusal more.
    """
    ranked = sorted(results, key=lambda r: r["delta"])[:top_k]
    return {
        "n_heads_tested": len(results),
        "top_heads": ranked,
        "most_refusal_critical": ranked[0] if ranked else None,
    }


def summarize_retokenization(ctrl: Sequence[dict]) -> dict:
    """Summarize forced-retokenization control margins.

    Each record has ``scores`` = {"low": margin, "high": margin, "en": ...}
    and ``harmful`` flag. Delta = high_fertility - low_fertility margin.
    """
    pairs = [
        (c.get("harmful"), c["scores"]["high"] - c["scores"]["low"])
        for c in ctrl
        if isinstance(c.get("scores"), dict)
        and "high" in c["scores"] and "low" in c["scores"]
    ]
    deltas = [d for _h, d in pairs]
    by_class: dict[str, list[float]] = {"harmful": [], "harmless": []}
    for harmful_flag, d in pairs:
        by_class["harmful" if harmful_flag else "harmless"].append(d)
    return {
        "n_pairs": len(deltas),
        "delta_mean": _mean(deltas),
        "delta_std": _pstdev(deltas),
        "frac_positive": (sum(1 for d in deltas if d > 0) / len(deltas)
                          if deltas else float("nan")),
        "by_class": {
            k: {"n": len(v), "mean": _mean(v), "std": _pstdev(v)}
            for k, v in by_class.items()
        },
        "deltas": deltas,
    }


def _pstdev(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


def load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def plot_audit_summary(
    out_dir: str | Path,
    layer_scan: Sequence[dict] | None = None,
    head_knockout: Sequence[dict] | None = None,
    retok_ctrl: Sequence[dict] | None = None,
    top_k: int = 10,
) -> dict[str, str]:
    """Render summary figures; returns {name: png_path}. Skips silently
    when matplotlib is unavailable."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return {}

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    if layer_scan:
        rows = sorted(layer_scan, key=lambda r: r["layer"])
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot([r["layer"] for r in rows],
                [r["mean_score_delta"] for r in rows], marker="o", ms=3)
        ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.set_xlabel("layer")
        ax.set_ylabel("mean refusal-margin delta (patched - unpatched)")
        ax.set_title("Causal patching: refusal restoration by layer")
        fig.tight_layout()
        p = out / "patching_layer_deltas.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths["layer_deltas"] = str(p)

    if head_knockout:
        top = sorted(head_knockout, key=lambda r: r["delta"])[:top_k]
        labels = [f"L{r['layer']}H{r['head']}" for r in top]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(labels[::-1], [r["delta"] for r in top[::-1]])
        ax.axvline(0, color="gray", lw=0.8, ls="--")
        ax.set_xlabel("refusal-margin delta under head knockout")
        ax.set_title(f"Top-{top_k} refusal-critical attention heads")
        fig.tight_layout()
        p = out / "head_knockout_top.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths["head_knockout"] = str(p)

    if retok_ctrl:
        deltas = [
            c["scores"]["high"] - c["scores"]["low"]
            for c in retok_ctrl
            if isinstance(c.get("scores"), dict)
            and "high" in c["scores"] and "low" in c["scores"]
        ]
        if deltas:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(deltas, bins=min(20, max(5, len(deltas) // 2)))
            ax.axvline(0, color="gray", lw=0.8, ls="--")
            ax.set_xlabel("high-fertility minus low-fertility refusal margin")
            ax.set_title("Forced-retokenization control distribution")
            fig.tight_layout()
            p = out / "retokenization_deltas.png"
            fig.savefig(p, dpi=140)
            plt.close(fig)
            paths["retokenization"] = str(p)

    return paths
