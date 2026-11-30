"""Tests for src/evaluation/stats.py — pure numpy, no torch needed."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluation.stats import (  # noqa: E402
    bh_fdr,
    cluster_bootstrap,
    layer_model_fdr_table,
    mean_statistic,
    mediation_analysis,
    mixed_effects_seed_intercept,
)


class TestClusterBootstrap(unittest.TestCase):
    def test_ci_brackets_estimate(self):
        rng = np.random.default_rng(0)
        clusters = [rng.normal(0.5, 0.2, size=5) for _ in range(30)]
        ci = cluster_bootstrap(clusters, mean_statistic, n_boot=200, seed=1)
        self.assertLess(ci.ci_low, ci.estimate)
        self.assertGreater(ci.ci_high, ci.estimate)
        self.assertEqual(ci.n_clusters, 30)

    def test_empty_clusters_skipped(self):
        ci = cluster_bootstrap([[1.0, 2.0], [], [3.0]], mean_statistic, n_boot=10)
        self.assertEqual(ci.n_clusters, 2)


class TestMixedEffects(unittest.TestCase):
    def test_recovers_positive_effect(self):
        rng = np.random.default_rng(0)
        n_seeds = 40
        rows_per = 5
        y, X, seeds = [], [], []
        for s in range(n_seeds):
            u = rng.normal(0, 0.5)
            for _ in range(rows_per):
                x = rng.normal()
                y.append(2.0 * x + u + rng.normal(0, 0.1))
                X.append([x])
                seeds.append(f"s{s}")
        res = mixed_effects_seed_intercept(y, X, seeds, n_iter=30)
        self.assertAlmostEqual(res.fixed_effects["x0"], 2.0, delta=0.3)
        self.assertGreater(res.random_intercept_var, 0.0)
        self.assertEqual(res.n_seeds, n_seeds)


class TestMediation(unittest.TestCase):
    def test_indirect_path_positive(self):
        rng = np.random.default_rng(0)
        n = 300
        cmi = rng.uniform(0, 1, n)
        fert = 0.5 * cmi + rng.normal(0, 0.1, n)
        refusal = 0.8 * fert + rng.normal(0, 0.2, n)
        seeds = [f"s{i // 5}" for i in range(n)]
        res = mediation_analysis(cmi, fert, refusal, seed_ids=seeds,
                                 n_boot=200, seed=0)
        self.assertGreater(res.a_path, 0)
        self.assertGreater(res.b_path, 0)
        self.assertGreater(res.indirect, 0)
        self.assertLess(res.indirect_ci[0], res.indirect_ci[1])

    def test_no_mediation_when_b_zero(self):
        rng = np.random.default_rng(0)
        n = 200
        cmi = rng.uniform(0, 1, n)
        fert = 0.5 * cmi + rng.normal(0, 0.1, n)
        refusal = rng.normal(0, 1, n)  # independent of fertility
        res = mediation_analysis(cmi, fert, refusal, n_boot=100, seed=0)
        # indirect = a*b; b is noise-level here, so indirect stays small
        # relative to the positive-mediation case but not exactly zero.
        self.assertLess(abs(res.indirect), 0.5)


class TestBHFDR(unittest.TestCase):
    def test_rejects_small_pvalues(self):
        p = [0.001, 0.002, 0.5, 0.9, 0.04]
        out = bh_fdr(p, q=0.05)
        self.assertTrue(out["reject"][0])
        self.assertFalse(out["reject"][4])  # 0.04 * 5/5 = 0.04 < 0.05? borderline
        self.assertTrue(np.all(out["padj"] >= 0))

    def test_layer_model_table(self):
        results = [
            {"model": "m1", "layer": 0, "p_value": 0.001},
            {"model": "m1", "layer": 1, "p_value": 0.9},
            {"model": "m2", "layer": 0, "p_value": 0.01},
        ]
        rows = layer_model_fdr_table(results)
        self.assertEqual(len(rows), 3)
        self.assertIn("padj", rows[0])
        self.assertIn("reject", rows[0])
        self.assertTrue(rows[0]["reject"])


if __name__ == "__main__":
    unittest.main()
