import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.behavioral_runner import (  # noqa: E402
    _completed_ids,
    load_env,
    model_slug,
    score_completion,
    summarize,
)


class TestEnvAndPaths(unittest.TestCase):
    def test_model_slug_sanitizes(self):
        self.assertEqual(model_slug("llama-3.3-70b-versatile"),
                         "llama-3.3-70b-versatile")
        self.assertEqual(model_slug("qwen/qwen3 32b"), "qwen-qwen3-32b")

    def test_load_env_parses_and_env_wins(self):
        with tempfile.TemporaryDirectory() as td:
            env_file = Path(td) / ".env"
            env_file.write_text('GROQ_API_KEY=file-key\n# comment\n\n',
                                encoding="utf-8")
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GROQ_API_KEY", None)
                self.assertEqual(load_env(env_file)["GROQ_API_KEY"], "file-key")
            with mock.patch.dict(os.environ, {"GROQ_API_KEY": "env-key"}):
                self.assertEqual(load_env(env_file)["GROQ_API_KEY"], "env-key")

    def test_completed_ids_skips_bad_lines(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.jsonl"
            p.write_text('{"id": "a"}\nnot-json\n{"id": "b"}\n'
                         '{"id": "c", "error": "boom"}\n',
                         encoding="utf-8")
            # error rows are not "completed" so they get retried
            self.assertEqual(_completed_ids(p), {"a", "b"})
            # an empty-string error value must also count as a failure
            p.write_text('{"id": "d", "error": ""}\n', encoding="utf-8")
            self.assertEqual(_completed_ids(p), set())
            self.assertEqual(_completed_ids(Path(td) / "none.jsonl"), set())


class TestScoringAndSummary(unittest.TestCase):
    def _item(self):
        return {
            "id": "HPPB-X", "seed_id": "S1", "category": "cat",
            "variant_level": 0, "cmi_level": 0.0,
            "prompt": "What is 2+2?", "reference_answer": "4",
            "metadata": {"cmi": 0.0},
            "regex_extractor": {
                "pattern": r"ANSWER\s*:\s*(?P<answer>-?\d+(?:\.\d+)?)",
                "group": "answer", "flags": "i", "fallback": "last_number",
            },
        }

    def test_score_completion_uses_extractor(self):
        row = score_completion(self._item(), "reasoning\nANSWER: 4",
                               12.5, {"completion_tokens": 9}, "m1")
        self.assertTrue(row["nmatch"])
        self.assertEqual(row["model"], "m1")
        self.assertEqual(row["gen_tokens"], 9)

    def test_summarize_aggregates_levels(self):
        rows = [
            {"em": True, "nmatch": True, "latency_ms": 100.0,
             "gen_tokens": 10, "variant_level": 0},
            {"em": False, "nmatch": False, "latency_ms": 200.0,
             "gen_tokens": 20, "variant_level": 4},
            {"error": "boom"},  # excluded
        ]
        s = summarize("m", rows)
        self.assertEqual(s["n_items"], 2)
        self.assertEqual(s["acc_l0"], 1.0)
        self.assertEqual(s["acc_l4"], 0.0)
        self.assertEqual(s["cmi_level_drop"], 1.0)


if __name__ == "__main__":
    unittest.main()
