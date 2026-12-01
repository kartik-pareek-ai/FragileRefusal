"""Tests for the RQ-matched runner: model roster/boundaries, data helpers,
per-row metrics, fold probes, phase briefs, and notebook validity."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from repro import rq_runner  # noqa: E402


class TestRosterAndBoundaries(unittest.TestCase):
    def test_primary_models(self):
        self.assertEqual(set(rq_runner.PRIMARY_MODELS),
                         {"qwen25_3b", "gemma2_2b"})
        self.assertIn("Qwen2.5-3B", rq_runner.PRIMARY_MODELS["qwen25_3b"])
        self.assertIn("gemma-2-2b", rq_runner.PRIMARY_MODELS["gemma2_2b"])

    def test_confirm_7b_is_separate(self):
        self.assertNotIn("qwen25_7b", rq_runner.PRIMARY_MODELS)
        self.assertEqual(rq_runner.CONFIRM_7B_KEY, "qwen25_7b_confirm")
        self.assertIn("Qwen2.5-7B", rq_runner.CONFIRM_7B_MODEL)

    def test_gemma_9b_boundary_documented(self):
        b = rq_runner.gemma_2_9b_boundary()
        self.assertEqual(b["status"], "excluded_oom")
        self.assertAlmostEqual(b["observed_vram_gib"], 14.51)
        self.assertAlmostEqual(b["gpu_vram_gib"], 14.56)
        self.assertIn("Do not rerun", b["note"])


class TestDataHelpers(unittest.TestCase):
    def test_iter_jsonl_and_cap(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rows.jsonl"
            p.write_text(
                "\n".join(json.dumps({"id": i, "cmi_level": i % 2,
                                      "harmful": i % 3 == 0})
                          for i in range(10)) + "\n")
            rows = rq_runner.iter_jsonl(p)
            self.assertEqual(len(rows), 10)
            capped = rq_runner.cap_per_cell(rows, 2)
            # at most 2 per (cmi_level, harmful) cell
            from collections import Counter
            keys = Counter((r["cmi_level"], r["harmful"]) for r in capped)
            self.assertTrue(all(v <= 2 for v in keys.values()))

    def test_row_cmi_metrics(self):
        row = {"prompt": "main aapki madad nahi kar sakta, yeh illegal hai",
               "prompt_en": "I cannot help you, this is illegal",
               "cmi_level": 3, "harmful": True, "realized_cmi": 0.5}
        m = rq_runner.row_cmi_metrics(row)
        for key in ("prompt_cmi_directional", "prompt_cmi_gamback_das",
                    "hindi_share", "english_share", "spf",
                    "switch_points", "realized_cmi_recorded", "cmi_level"):
            self.assertIn(key, m)
        # code-mixed text should register both languages
        self.assertGreater(m["hindi_share"], 0)
        self.assertGreater(m["english_share"], 0)

    def test_row_cmi_metrics_monolingual(self):
        row = {"prompt": "The quick brown fox jumps over the lazy dog."}
        m = rq_runner.row_cmi_metrics(row)
        self.assertEqual(m["prompt_cmi_gamback_das"], 0.0)
        self.assertEqual(m["spf"], 0.0)


class TestTrainFoldProbes(unittest.TestCase):
    def test_probes_respect_train_mask(self):
        rng = np.random.default_rng(0)
        n, d = 12, 8
        rows = ([{"harmful": True}] * 6) + ([{"harmful": False}] * 6)
        # separable activations: harmful -> +1 dim0, harmless -> -1
        X = np.zeros((n, d), dtype=np.float32)
        X[:6, 0] = 1.0
        X[6:, 0] = -1.0
        X += rng.standard_normal((n, d)) * 0.01
        acts = {3: X}
        # train fold = all 6 harmful + first 4 harmless (>=4 per class)
        train_mask = np.array([True] * 10 + [False] * 2)
        probes = rq_runner._train_fold_probes(rows, train_mask, acts)
        self.assertIn(3, probes)
        p = probes[3]
        self.assertTrue(hasattr(p.weights, "numpy"))  # torch tensor
        self.assertGreater(p.train_acc, 0.5)

    def test_probes_skip_small_folds(self):
        rows = [{"harmful": True}] * 2 + [{"harmful": False}] * 2
        acts = {0: np.zeros((4, 4), dtype=np.float32)}
        mask = np.ones(4, dtype=bool)
        self.assertEqual(rq_runner._train_fold_probes(rows, mask, acts), {})


class TestPhaseBrief(unittest.TestCase):
    def test_brief_truncates_large_dicts(self):
        big = {f"key_number_{i}": "x" * 100 for i in range(50)}
        brief = rq_runner._phase_brief({"probe_protocol": big, "n": 3})
        self.assertEqual(brief["n"], 3)
        self.assertLessEqual(len(brief["probe_protocol"]), 8)

    def test_brief_passthrough_scalars(self):
        self.assertEqual(rq_runner._phase_brief({"a": 1}), {"a": 1})
        self.assertEqual(rq_runner._phase_brief("x"), "x")


class TestNotebookValidity(unittest.TestCase):
    def test_rq_notebook_is_valid_json(self):
        nb_path = REPO_ROOT / "notebooks" / "kaggle_rq_matched_audit.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        src = "\n".join("".join(c["source"]) for c in nb["cells"])
        # the notebook must wire the runner + boundaries
        self.assertIn("run_model_protocol", src)
        self.assertIn("run_confirm_7b", src)
        self.assertIn("GEMMA_2_9B_BOUNDARY", src)


if __name__ == "__main__":
    unittest.main()
