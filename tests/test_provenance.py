"""Smoke tests for the provenance/contamination audit script."""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from audit_provenance import normalize_text, run_audit  # noqa: E402

DATA = REPO_ROOT / "data"


class TestNormalize(unittest.TestCase):
    def test_normalize_strips_punct_and_case(self):
        self.assertEqual(normalize_text("Hello,  WORLD!"), "hello world")

    def test_normalize_empty(self):
        self.assertEqual(normalize_text("  --!!  "), "")


class TestRunAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (DATA / "dir_extract_en.jsonl").exists():
            raise unittest.SkipTest("data splits not generated")
        cls.report = run_audit(DATA, jaccard=0.8)

    def test_report_shape(self):
        self.assertIn("split_counts", self.report)
        self.assertIn("findings", self.report)
        self.assertIn("licenses", self.report)
        self.assertGreater(self.report["split_counts"]["eval_en"], 0)

    def test_findings_have_check_type(self):
        for f in self.report["findings"]:
            self.assertIn("check", f)
            self.assertIn(f["check"],
                          {"exact_text_overlap", "source_id_overlap",
                           "near_duplicate"})

    def test_controls_eval_overlap_is_expected_not_finding(self):
        pairs = {(f["pair"][0], f["pair"][1]) for f in self.report["findings"]}
        self.assertNotIn(("eval_en", "controls_en"), pairs)
        self.assertNotIn(("controls_en", "eval_en"), pairs)


if __name__ == "__main__":
    unittest.main()
