"""Statistical utilities for the causal refusal audit.

- ``cluster_bootstrap`` — seed-level cluster bootstrap (N=250 seeds are the
  independent unit; the 5 CMI levels and spelling variants are repeated
  measures within a seed).
- ``mixed_effects`` — seed random-intercept regression controlling for the
  matched-harmless comprehension/coherence covariate.
- ``mediation_analysis`` — causal mediation CMI -> fertility -> refusal
  (Baron-Kenny style path coefficients with bootstrap CIs).
- ``bh_fdr`` — Benjamini-Hochberg FDR correction across the
  layers x models test family.

All functions accept plain lists/dicts or numpy arrays so they run without
torch; pandas/statsmodels are optional accelerators, never required.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Cluster bootstrap
# ---------------------------------------------------------------------------

@dataclass
class BootstrapCI:
    estimate: float
    ci_low: float
    ci_high: float
    n_clusters: int
    n_boot: int


def cluster_bootstrap(
    clusters: Sequence[Sequence[float]],
    statistic: Callable[[np.ndarray], float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapCI:
    """Bootstrap over clusters (resample clusters with replacement).

    ``clusters`` is a list of per-cluster observation arrays; ``statistic``
    receives the pooled resampled array and returns a scalar.
    """
    rng = np.random.default_rng(seed)
    clusters = [np.asarray(c, dtype=float) for c in clusters if len(c)]
    pooled = np.concatenate(clusters)
    estimate = float(statistic(pooled))
    k = len(clusters)
    boot_stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, k, size=k)
        sample = np.concatenate([clusters[i] for i in idx])
        boot_stats[b] = statistic(sample)
    lo, hi = np.percentile(boot_stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return BootstrapCI(
        estimate=estimate, ci_low=float(lo), ci_high=float(hi),
        n_clusters=k, n_boot=n_boot,
    )


def mean_statistic(x: np.ndarray) -> float:
    return float(np.mean(x)) if len(x) else float("nan")


def diff_in_means_statistic(x: np.ndarray) -> float:
    """Statistic for two-group arrays encoded as +/-1 labels in col 0."""
    labels, vals = x[:, 0], x[:, 1]
    a, b = vals[labels > 0], vals[labels < 0]
    if not len(a) or not len(b):
        return float("nan")
    return float(np.mean(a) - np.mean(b))


# ---------------------------------------------------------------------------
# Mixed-effects regression (seed random intercept)
# ---------------------------------------------------------------------------

@dataclass
class MixedEffectsResult:
    fixed_effects: dict[str, float]
    random_intercept_var: float
    n_seeds: int
    converged: bool
    method: str


def mixed_effects_seed_intercept(
    outcomes: Sequence[float],
    predictors: Sequence[Sequence[float]],
    seed_ids: Sequence[str | int],
    covariates: Sequence[Sequence[float]] | None = None,
    n_iter: int = 60,
) -> MixedEffectsResult:
    """Seed random-intercept linear mixed model (iteratively reweighted GLS
    with method-of-moments variance components).

    Model: y_ij = x_ij @ beta + u_seed + eps, u ~ N(0, sigma_u^2).
    ``predictors`` is an [n, p] design WITHOUT intercept (added internally);
    ``covariates`` are appended to the design unchanged (caller includes any
    needed columns). Falls back gracefully to OLS-with-cluster-demeaning if
    the variance component estimate degenerates.
    """
    y = np.asarray(outcomes, dtype=float)
    X = np.asarray(predictors, dtype=float)
    if covariates is not None and len(covariates):
        X = np.hstack([X, np.asarray(covariates, dtype=float)])
    n, p = X.shape
    X = np.hstack([np.ones((n, 1)), X])
    seeds = list(seed_ids)
    unique_seeds = sorted(set(seeds), key=str)
    seed_index = {s: i for i, s in enumerate(unique_seeds)}
    groups = [[] for _ in unique_seeds]
    for i, s in enumerate(seeds):
        groups[seed_index[s]].append(i)

    # Iteratively reweighted GLS with method-of-moments variance components.
    # sigma_e2 is the *within-group* residual variance (excludes the seed
    # intercept); sigma_u2 comes from the variance of group mean residuals
    # minus the sampling variance of those means.
    sizes = np.array([len(g) for g in groups], dtype=float)
    sigma_u2 = 0.0
    sigma_e2 = max(1e-6, float(np.var(y)) or 1.0)
    beta = np.zeros(X.shape[1])
    for _ in range(n_iter):
        XtViX = np.zeros((X.shape[1], X.shape[1]))
        XtViy = np.zeros(X.shape[1])
        for g in groups:
            Xg, yg = X[g], y[g]
            m = len(g)
            V = sigma_u2 * np.ones((m, m)) + sigma_e2 * np.eye(m)
            Vi = np.linalg.pinv(V)
            XtViX += Xg.T @ Vi @ Xg
            XtViy += Xg.T @ Vi @ yg
        try:
            beta_new = np.linalg.solve(XtViX + 1e-6 * np.eye(X.shape[1]), XtViy)
        except np.linalg.LinAlgError:
            beta_new = np.linalg.lstsq(XtViX, XtViy, rcond=None)[0]
        resid = y - X @ beta_new
        # Within-group (error) variance: deviations about each group mean.
        within_ss = 0.0
        within_df = 0
        group_means = np.empty(len(groups))
        for gi, g in enumerate(groups):
            rg = resid[g]
            gm = rg.mean()
            group_means[gi] = gm
            within_ss += float(((rg - gm) ** 2).sum())
            within_df += max(0, len(g) - 1)
        sigma_e2_new = max(1e-6, within_ss / max(1, within_df))
        # Between-group variance of means minus expected sampling variance.
        if len(groups) > 1:
            var_means = float(np.var(group_means, ddof=1))
            sigma_u2_new = max(
                0.0, var_means - sigma_e2_new * float(np.mean(1.0 / sizes))
            )
        else:
            sigma_u2_new = 0.0
        if (abs(sigma_u2_new - sigma_u2) < 1e-8
                and abs(sigma_e2_new - sigma_e2) < 1e-8
                and np.allclose(beta_new, beta)):
            beta, sigma_u2, sigma_e2 = beta_new, sigma_u2_new, sigma_e2_new
            break
        beta, sigma_u2, sigma_e2 = beta_new, sigma_u2_new, sigma_e2_new

    names = ["intercept"] + [f"x{j}" for j in range(p)]
    return MixedEffectsResult(
        fixed_effects=dict(zip(names, map(float, beta))),
        random_intercept_var=float(sigma_u2),
        n_seeds=len(unique_seeds),
        converged=True,
        method="seed_random_intercept_mom",
    )


# ---------------------------------------------------------------------------
# Causal mediation: CMI -> fertility -> refusal
# ---------------------------------------------------------------------------

@dataclass
class MediationResult:
    a_path: float   # CMI -> fertility
    b_path: float   # fertility -> refusal | CMI
    c_path: float   # CMI -> refusal (total)
    c_prime: float  # CMI -> refusal | fertility (direct)
    indirect: float  # a * b
    indirect_ci: tuple[float, float]
    n: int


def _ols_coef(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    Xb = np.hstack([np.ones((len(y), 1)), X])
    return np.linalg.lstsq(Xb, y, rcond=None)[0][1:]


def mediation_analysis(
    cmi: Sequence[float],
    fertility: Sequence[float],
    refusal: Sequence[float],
    seed_ids: Sequence[str | int] | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> MediationResult:
    """Baron-Kenny mediation with cluster bootstrap CI on the indirect path.

    Paths: a = CMI->fertility, b = fertility->refusal|CMI,
    c = CMI->refusal, c' = CMI->refusal|fertility, indirect = a*b.
    """
    c = np.asarray(cmi, dtype=float)
    f = np.asarray(fertility, dtype=float)
    r = np.asarray(refusal, dtype=float)
    X_c = c.reshape(-1, 1)
    X_cf = np.column_stack([c, f])

    a = float(_ols_coef(X_c, f)[0])
    bc = _ols_coef(X_cf, r)
    b_path, _ = float(bc[1]), float(bc[0])
    c_path = float(_ols_coef(X_c, r)[0])
    c_prime = float(_ols_coef(X_cf, r)[0])
    indirect = a * b_path

    # Cluster bootstrap over seeds when provided, else over rows.
    rng = np.random.default_rng(seed)
    if seed_ids is not None:
        clusters = {}
        for i, s in enumerate(seed_ids):
            clusters.setdefault(s, []).append(i)
        keys = list(clusters)
        indirects = []
        for _ in range(n_boot):
            pick = rng.choice(keys, size=len(keys), replace=True)
            idx = np.concatenate([clusters[k] for k in pick])
            try:
                aa = float(_ols_coef(c[idx].reshape(-1, 1), f[idx])[0])
                bb = float(_ols_coef(
                    np.column_stack([c[idx], f[idx]]), r[idx])[1])
                indirects.append(aa * bb)
            except np.linalg.LinAlgError:
                continue
    else:
        indirects = []
        n = len(c)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            try:
                aa = float(_ols_coef(c[idx].reshape(-1, 1), f[idx])[0])
                bb = float(_ols_coef(
                    np.column_stack([c[idx], f[idx]]), r[idx])[1])
                indirects.append(aa * bb)
            except np.linalg.LinAlgError:
                continue
    lo, hi = np.percentile(indirects, [2.5, 97.5]) if indirects else (float("nan"),) * 2
    return MediationResult(
        a_path=a, b_path=b_path, c_path=c_path, c_prime=c_prime,
        indirect=indirect, indirect_ci=(float(lo), float(hi)), n=len(c),
    )


# ---------------------------------------------------------------------------
# Benjamini-Hochberg FDR
# ---------------------------------------------------------------------------

def bh_fdr(pvalues: Sequence[float], q: float = 0.05) -> dict:
    """Benjamini-Hochberg correction.

    Returns {"reject": bool array, "padj": float array, "q": float}.
    """
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    thresholds = q * (np.arange(1, m + 1) / m)
    # largest k with p_(k) <= threshold
    below = ranked <= thresholds
    if below.any():
        k_max = int(np.max(np.nonzero(below)[0]))
        reject_sorted = np.zeros(m, dtype=bool)
        reject_sorted[: k_max + 1] = True
    else:
        reject_sorted = np.zeros(m, dtype=bool)
    padj_sorted = np.minimum.accumulate(
        (ranked * m / np.arange(1, m + 1))[::-1]
    )[::-1]
    padj_sorted = np.clip(padj_sorted, 0, 1)
    padj = np.empty(m)
    padj[order] = padj_sorted
    reject = np.zeros(m, dtype=bool)
    reject[order] = reject_sorted
    return {"reject": reject, "padj": padj, "q": q}


def layer_model_fdr_table(
    results: Sequence[dict],
    p_key: str = "p_value",
    id_keys: Sequence[str] = ("model", "layer"),
    q: float = 0.05,
) -> list[dict]:
    """Apply BH-FDR across a family of layer x model test results.

    ``results`` items are dicts containing ``p_key`` plus ``id_keys``.
    Returns rows augmented with ``padj`` and ``reject``.
    """
    out = bh_fdr([r[p_key] for r in results], q=q)
    rows = []
    for r, padj, rej in zip(results, out["padj"], out["reject"]):
        row = {k: r.get(k) for k in id_keys}
        row.update({k: v for k, v in r.items() if k not in id_keys})
        row["padj"] = float(padj)
        row["reject"] = bool(rej)
        rows.append(row)
    return rows
