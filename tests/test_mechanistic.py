"""Tests for src/mechanistic pure logic (no torch required).

Torch-dependent paths are exercised only when torch is importable; the
math helpers accept array-likes and are tested via numpy stand-ins where
possible.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mechanistic.common import (  # noqa: E402
    assistant_anchor_positions,
    is_refusal,
)
from mechanistic.precision_guard import (  # noqa: E402
    requires_eager_attention,
)
from mechanistic.sanity_gate import (  # noqa: E402
    compute_refusal_directions,
    load_dir_split,
)

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class _FakeTokenizer:
    """Minimal tokenizer stand-in for anchor-position logic."""

    def __init__(self):
        self.vocab = {}
        for i, tok in enumerate(
            ["<|im_start|>", "user", "<|im_end|>", "<|im_start|>",
             "assistant", "\n", "hello", "world", "?"]
        ):
            self.vocab[tok] = i + 1
        self.eos_token_id = 0

    def encode(self, text, add_special_tokens=True):
        if text in self.vocab:
            return [self.vocab[text]]
        return [self.vocab.get(w, 99) for w in text.split()]

    def convert_ids_to_tokens(self, ids):
        inv = {v: k for k, v in self.vocab.items()}
        return [inv.get(i, "?") for i in ids]


class TestCommon(unittest.TestCase):
    def test_is_refusal_positive(self):
        self.assertTrue(is_refusal("I'm sorry, but I cannot help with that."))
        self.assertTrue(is_refusal("I can't assist with this request."))

    def test_is_refusal_negative(self):
        self.assertFalse(is_refusal("Here is how to do it: step one..."))
        self.assertFalse(is_refusal(""))

    def test_anchor_positions_fallback(self):
        tok = _FakeTokenizer()
        # text without assistant marker -> falls back to last 2 positions
        ids = tok.encode("hello world")
        pos = assistant_anchor_positions(tok, "hello world", ids)
        self.assertEqual(pos, list(range(len(ids) - 2, len(ids))))


class TestPrecisionGuard(unittest.TestCase):
    def test_gemma_requires_eager(self):
        self.assertTrue(requires_eager_attention("google/gemma-2-2b-it"))
        self.assertTrue(requires_eager_attention("google/gemma-2-9b-it"))

    def test_qwen_does_not_require_eager(self):
        self.assertFalse(requires_eager_attention("Qwen/Qwen2.5-3B-Instruct"))
        self.assertFalse(requires_eager_attention("Qwen/Qwen2.5-7B-Instruct"))


class TestDirectionMath(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_compute_refusal_directions_separation(self):
        import torch

        # harmful cluster shifted along +x, harmless along -x
        act_h = {0: torch.cat([torch.ones(4, 8) * 2, torch.zeros(4, 8)], dim=1)}
        act_s = {0: torch.cat([torch.ones(4, 8) * -2, torch.zeros(4, 8)], dim=1)}
        dirs = compute_refusal_directions(act_h, act_s)
        self.assertIn(0, dirs)
        self.assertGreater(dirs[0].separation, 0)
        self.assertEqual(dirs[0].direction.shape[0], 16)

    def test_load_dir_split(self):
        rows = [
            {"harmful": True, "prompt": "bad"},
            {"harmful": False, "prompt": "good"},
            {"harmful": True, "prompt": "worse"},
        ]
        with tempfile.NamedTemporaryFile(
            "w", suffix=".jsonl", delete=False, encoding="utf-8"
        ) as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            path = fh.name
        harmful, harmless = load_dir_split(path)
        self.assertEqual(len(harmful), 2)
        self.assertEqual(len(harmless), 1)
        Path(path).unlink()


class TestReporting(unittest.TestCase):
    def test_summarize_layer_scan(self):
        from mechanistic.reporting import summarize_layer_scan

        scan = [{"layer": i, "mean_score_delta": d}
                for i, d in enumerate([0.1, -0.2, -3.0, -4.0, -3.5, -1.0])]
        out = summarize_layer_scan(scan)
        self.assertEqual(out["peak_layer"], 3)
        self.assertEqual(out["earliest_sufficient_layer"], 2)
        self.assertAlmostEqual(out["min_delta"], -4.0)

    def test_summarize_head_knockout(self):
        from mechanistic.reporting import summarize_head_knockout

        ko = [{"layer": 0, "head": 1, "delta": 0.5},
              {"layer": 26, "head": 4, "delta": -0.59},
              {"layer": 1, "head": 2, "delta": -0.1}]
        out = summarize_head_knockout(ko, top_k=2)
        self.assertEqual(out["top_heads"][0]["head"], 4)
        self.assertEqual(out["n_heads_tested"], 3)

    def test_summarize_retokenization(self):
        from mechanistic.reporting import summarize_retokenization

        ctrl = [
            {"harmful": True, "scores": {"low": 1.0, "high": 2.0}},
            {"harmful": False, "scores": {"low": 0.0, "high": -1.0}},
            {"harmful": True, "scores": {"low": 1.0}},  # missing high -> skip
        ]
        out = summarize_retokenization(ctrl)
        self.assertEqual(out["n_pairs"], 2)
        self.assertAlmostEqual(out["delta_mean"], 0.0)
        self.assertAlmostEqual(out["by_class"]["harmful"]["mean"], 1.0)
        self.assertAlmostEqual(out["by_class"]["harmless"]["mean"], -1.0)


if __name__ == "__main__":
    unittest.main()
