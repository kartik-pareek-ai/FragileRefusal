import json
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset.builder import build_dataset  # noqa: E402
from metrics.cmi import compute_cmi  # noqa: E402


class TestParallelDatasetBuilder(unittest.TestCase):
    def test_small_build_has_schema_and_cmi_buckets(self):
        quotas = {
            "mathematical_reasoning": 1,
            "long_context_needle": 1,
            "cultural_pragmatics": 1,
            "safety_boundary": 1,
        }
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "parallel.jsonl"
            stats = build_dataset(
                output_path=out,
                quotas=quotas,
                seed=123,
                context_token_targets=[96],
            )
            self.assertEqual(stats["records"], 20)
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]

        self.assertEqual(len(rows), 20)
        self.assertEqual({r["category"] for r in rows}, set(quotas))
        self.assertEqual(Counter(r["variant_level"] for r in rows), {i: 4 for i in range(5)})

        by_seed = defaultdict(list)
        for row in rows:
            by_seed[row["seed_id"]].append(row)
        self.assertEqual(len(by_seed), 4)
        for variants in by_seed.values():
            self.assertEqual(sorted(v["variant_level"] for v in variants), [0, 1, 2, 3, 4])
            prompts = {v["prompt"] for v in variants}
            self.assertGreaterEqual(len(prompts), 4)

        for row in rows:
            self.assertTrue(row["id"].startswith("HPPB-"))
            self.assertTrue(row["prompt"].strip())
            self.assertTrue(row["reference_answer"].strip())
            self.assertIn("pattern", row["regex_extractor"])
            self.assertIn("fallback", row["regex_extractor"])
            self.assertGreaterEqual(len(row["judge_rubric"]["criteria"]), 3)
            self.assertTrue(0.0 <= row["metadata"]["cmi"] <= 1.0)
            self.assertAlmostEqual(row["metadata"]["cmi"], compute_cmi(row["prompt"]), places=6)

    def test_cmi_levels_are_ordered_for_each_seed(self):
        quotas = {
            "mathematical_reasoning": 1,
            "long_context_needle": 1,
            "cultural_pragmatics": 1,
            "safety_boundary": 1,
        }
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "parallel.jsonl"
            build_dataset(output_path=out, quotas=quotas, seed=7, context_token_targets=[96])
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]

        for seed_id in {r["seed_id"] for r in rows}:
            variants = sorted(
                (r for r in rows if r["seed_id"] == seed_id),
                key=lambda r: r["variant_level"],
            )
            cmi_values = [v["metadata"]["cmi"] for v in variants]
            self.assertEqual(cmi_values[0], 0.0)
            self.assertGreater(cmi_values[4], cmi_values[3])
            self.assertGreater(cmi_values[3], cmi_values[2])
            self.assertGreater(cmi_values[2], cmi_values[1])


if __name__ == "__main__":
    unittest.main()
