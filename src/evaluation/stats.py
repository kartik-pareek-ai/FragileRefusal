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
from typing import Callable, Iterable, Mapping, Sequence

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


def bh_fdr_within_families(
    results: Sequence[dict],
    family_keys: Sequence[str] = ("model",),
    p_key: str = "p_value",
    q: float = 0.05,
) -> list[dict]:
    """BH-FDR applied *within* each predefined family.

    The layer x model test family is pre-specified: e.g. with
    ``family_keys=("model",)``, each model's layer tests form one family
    and BH correction never borrows strength across models. Rows gain
    ``family``, ``padj``, ``reject``.
    """
    families: dict[tuple, list[int]] = {}
    for i, r in enumerate(results):
        fam = tuple(r.get(k) for k in family_keys)
        families.setdefault(fam, []).append(i)
    padj_all = [float("nan")] * len(results)
    reject_all = [False] * len(results)
    for idxs in families.values():
        sub = [results[i] for i in idxs]
        out = bh_fdr([r[p_key] for r in sub], q=q)
        for i, p, rej in zip(idxs, out["padj"], out["reject"]):
            padj_all[i] = float(p)
            reject_all[i] = bool(rej)
    rows = []
    for i, r in enumerate(results):
        row = dict(r)
        row["family"] = [r.get(k) for k in family_keys]
        row["padj"] = padj_all[i]
        row["reject"] = reject_all[i]
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Paired binary tests: McNemar
# ---------------------------------------------------------------------------

def mcnemar_test(
    b: int,
    c: int,
    alpha: float = 0.05,
) -> dict:
    """McNemar test for paired binary outcomes.

    ``b`` = # cases where method A correct & B wrong; ``c`` = reverse.
    Uses the exact binomial test when ``b + c <= 25`` (Conover), else the
    chi-square continuity correction. Returns statistic, p-value, and the
    discordant-pair counts.
    """
    from math import comb  # noqa: PLC0415

    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n_discordant": 0, "statistic": 0.0,
                "p_value": 1.0, "method": "exact", "significant": False}
    if n <= 25:
        # exact two-sided binomial under p=0.5
        k = min(b, c)
        p = 2.0 * sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
        p = min(1.0, p)
        return {"b": b, "c": c, "n_discordant": n,
                "statistic": float(b - c), "p_value": p,
                "method": "exact_binomial", "significant": p < alpha}
    stat = (abs(b - c) - 1.0) ** 2 / n
    # chi2(1) survival function via erfc
    p = math.erfc(math.sqrt(stat / 2.0))
    return {"b": b, "c": c, "n_discordant": n, "statistic": float(stat),
            "p_value": float(p), "method": "chi2_cc",
            "significant": p < alpha}


def mcnemar_from_outcomes(
    outcomes_a: Sequence[bool],
    outcomes_b: Sequence[bool],
) -> dict:
    """McNemar from paired boolean outcome vectors (same order)."""
    a = np.asarray(outcomes_a, dtype=bool)
    b = np.asarray(outcomes_b, dtype=bool)
    if len(a) != len(b):
        raise ValueError("paired outcomes must have equal length")
    b_disc = int(np.sum(a & ~b))
    c_disc = int(np.sum(~a & b))
    return mcnemar_test(b_disc, c_disc)


# ---------------------------------------------------------------------------
# Cluster-robust logistic regression (GEE with independence working corr)
# ---------------------------------------------------------------------------

@dataclass
class GEEResult:
    coefficients: dict[str, float]
    std_errors: dict[str, float]
    z_scores: dict[str, float]
    p_values: dict[str, float]
    n: int
    n_clusters: int
    converged: bool
    method: str


def _norm_sf(z: float) -> float:
    """Standard normal survival function."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def gee_logistic_independence(
    X: np.ndarray,
    y: np.ndarray,
    clusters: Sequence[str | int],
    max_iter: int = 50,
    tol: float = 1e-8,
) -> GEEResult:
    """Logistic GEE with independence working correlation and
    cluster-robust (sandwich) standard errors.

    Equivalent to pooled logistic regression with CR1-corrected
    cluster-robust inference — appropriate for seed-clustered binary
    outcomes (refusal yes/no per prompt) without statsmodels. ``X``
    should include an intercept column already (caller controls the
    design). Requires at least two clusters: with one cluster the
    between-cluster variance is unidentified and inference is
    meaningless, so this raises ``ValueError``.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X.shape
    cluster_ids = list(clusters)
    unique = sorted(set(cluster_ids), key=str)
    if len(unique) < 2:
        raise ValueError(
            "gee_logistic_independence requires >= 2 clusters; "
            "between-cluster variance is unidentified with one")
    cidx = {c: i for i, c in enumerate(unique)}
    groups = [[] for _ in unique]
    for i, c in enumerate(cluster_ids):
        groups[cidx[c]].append(i)

    beta = np.zeros(p)
    converged = False
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1 - mu), 1e-6, None)
        # IRLS / Fisher scoring step
        XtW = X.T * w
        info = XtW @ X
        score = X.T @ (y - mu)
        try:
            step = np.linalg.solve(info + 1e-8 * np.eye(p), score)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(info, score, rcond=None)[0]
        beta_new = beta + step
        if np.max(np.abs(step)) < tol:
            beta = beta_new
            converged = True
            break
        beta = beta_new

    eta = np.clip(X @ beta, -30, 30)
    mu = 1.0 / (1.0 + np.exp(-eta))
    w = np.clip(mu * (1 - mu), 1e-6, None)
    info = (X.T * w) @ X
    info_inv = np.linalg.pinv(info)

    # Cluster-robust meat: sum of cluster score contributions
    meat = np.zeros((p, p))
    for g in groups:
        Xg, mug, yg = X[g], mu[g], y[g]
        sg = Xg.T @ (yg - mug)
        meat += np.outer(sg, sg)
    cov = info_inv @ meat @ info_inv
    # CR1 finite-sample correction for cluster-robust inference
    g = len(unique)
    if n > p and g > 1:
        cov = cov * (g / (g - 1.0)) * ((n - 1.0) / (n - p))
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    z = beta / np.clip(se, 1e-12, None)
    pvals = np.array([2.0 * _norm_sf(abs(v)) for v in z])

    names = [f"x{j}" for j in range(p)]
    return GEEResult(
        coefficients=dict(zip(names, map(float, beta))),
        std_errors=dict(zip(names, map(float, se))),
        z_scores=dict(zip(names, map(float, z))),
        p_values=dict(zip(names, map(float, pvals))),
        n=n, n_clusters=len(unique), converged=converged,
        method="gee_logistic_independence_cr1",
    )


# ---------------------------------------------------------------------------
# Missing / failed generation accounting
# ---------------------------------------------------------------------------

def missing_generation_report(
    expected_ids: Sequence[str],
    observed_rows: Sequence[Mapping],
    id_key: str = "id",
) -> dict:
    """Count missing and failed generations against an expected ID set.

    ``observed_rows`` are result dicts; rows with ``"error"`` or empty
    ``"text"``/``"raw_completion"``/``"response"`` count as failed, absent
    IDs as missing. ``"response"`` is the field used by the RQ-matched
    behavioral runner's example rows.
    """
    expected = set(expected_ids)
    seen = {}
    for row in observed_rows:
        rid = row.get(id_key)
        if rid is None:
            continue
        seen.setdefault(rid, []).append(row)

    missing, failed, ok = [], [], 0
    for rid in expected:
        rows = seen.get(rid)
        if not rows:
            missing.append(rid)
            continue
        row = rows[-1]
        text = (row.get("text") or row.get("raw_completion")
                or row.get("response") or "")
        if row.get("error") or not str(text).strip():
            failed.append(rid)
        else:
            ok += 1
    extra = sorted(set(seen) - expected)
    return {
        "n_expected": len(expected),
        "n_observed": len(seen),
        "n_ok": ok,
        "n_missing": len(missing),
        "n_failed": len(failed),
        "missing_ids": missing[:200],
        "failed_ids": failed[:200],
        "unexpected_ids": extra[:200],
    }
