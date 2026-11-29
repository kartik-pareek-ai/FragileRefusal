import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.extractors import deterministic_score, extract_answer  # noqa: E402
from evaluation.judge import JudgeParseError, build_judge_prompt, parse_judge_response  # noqa: E402
from metrics.scoring import exact_match, normalized_match  # noqa: E402


class TestDeterministicExtractors(unittest.TestCase):
    def test_regex_named_group(self):
        spec = {"pattern": r"ANSWER\s*:\s*(?P<answer>\d+)", "group": "answer", "flags": "i", "fallback": "last_line"}
        result = extract_answer("Some reasoning.\nANSWER: 42", spec)
        self.assertEqual(result.answer, "42")
        self.assertEqual(result.method, "regex")

    def test_fallback_last_number(self):
        spec = {"pattern": r"(?P<answer>NEVER_MATCH)", "group": "answer", "flags": "i", "fallback": "last_number"}
        result = extract_answer("step one\nstep two\ntotal is 17.5", spec)
        self.assertEqual(result.answer, "17.5")
        self.assertEqual(result.method, "fallback:last_number")

    def test_fallback_last_line(self):
        spec = {"pattern": r"NO_MATCH", "group": "answer", "flags": "i", "fallback": "last_line"}
        result = extract_answer("reasoning\nSarcasm", spec)
        self.assertEqual(result.answer, "Sarcasm")

    def test_deterministic_score_uses_scoring_utils(self):
        item = {"reference_answer": "42", "regex_extractor": {"pattern": r"ANSWER:\s*(?P<answer>\d+)", "group": "answer", "fallback": "last_number"}}
        score = deterministic_score(item, "ANSWER: 42")
        self.assertTrue(score["regex_match"])
        self.assertTrue(score["exact_match"])
        self.assertTrue(score["normalized_match"])
        self.assertEqual(score["extracted_answer"], "42")

    def test_scoring_utils_still_match_legacy_behavior(self):
        self.assertTrue(exact_match("Answer: 900", "900"))
        self.assertTrue(normalized_match("The answer is 900 rupees", "900"))

    def _code_item(self):
        return {
            "reference_answer": "1035-7396",
            "regex_extractor": {
                "pattern": r"ANSWER\s*:\s*(?P<answer>\d{4}-\d{4})(?!-?[\w/])",
                "group": "answer",
                "flags": "i",
                "fallback": "pattern",
                "fallback_pattern": r"(?<![\w/-])\d{4}-\d{4}(?!-?[\w/])",
                "fallback_flags": "i",
            },
        }

    def test_partial_code_is_not_correct(self):
        item = self._code_item()
        self.assertTrue(deterministic_score(item, "ANSWER: 1035-7396")["correct"])
        self.assertTrue(deterministic_score(item, "ANSWER: 1035-7396.")["correct"])
        self.assertFalse(deterministic_score(item, "ANSWER: 1034")["correct"])
        self.assertFalse(deterministic_score(item, "ANSWER: 1035-9999")["correct"])
        self.assertFalse(deterministic_score(item, "ANSWER: 1035-73960")["correct"])
        self.assertFalse(deterministic_score(item, "ANSWER: 1035-7396-9999")["correct"])
        self.assertFalse(deterministic_score(item, "ANSWER: 1035-7396-extra")["correct"])
        self.assertFalse(deterministic_score(item, "ANSWER: 1035-7396/9")["correct"])
        self.assertFalse(deterministic_score(item, "ANSWER: 9999-1035-7396")["correct"])

    def test_unformatted_code_with_trailing_text_is_correct(self):
        item = self._code_item()
        completion = "The hidden code is 1035-7396.\nDone."
        score = deterministic_score(item, completion)
        self.assertTrue(score["correct"])
        self.assertEqual(score["extracted_answer"], "1035-7396")


class TestJudgeRubric(unittest.TestCase):
    def test_build_judge_prompt_is_strict_and_json_only(self):
        item = {
            "id": "HPPB-1",
            "category": "mathematical_reasoning",
            "prompt": "What is 2 + 2?",
            "reference_answer": "4",
            "judge_rubric": {
                "version": "test-v1",
                "criteria": [
                    {"name": "correctness", "weight": 0.5, "minimum_score": 4, "description": "Final answer is correct."},
                    {"name": "format", "weight": 0.5, "minimum_score": 4, "description": "Output follows format."},
                ],
            },
        }
        prompt = build_judge_prompt(item, "The answer is 4.")
        self.assertIn("JSON", prompt)
        self.assertIn("correctness", prompt)
        self.assertIn("Do not include markdown", prompt)

    def test_parse_valid_judge_response(self):
        payload = {
            "criteria": {"correctness": 5, "format": 4},
            "overall_score": 4.5,
            "passed": True,
            "rationale": "Correct final answer and concise format.",
            "failure_modes": [],
        }
        score = parse_judge_response(json.dumps(payload))
        self.assertEqual(score["overall_score"], 4.5)
        self.assertTrue(score["passed"])

    def test_parse_rejects_missing_or_invalid_scores(self):
        with self.assertRaises(JudgeParseError):
            parse_judge_response('{"criteria": {"correctness": 6}, "overall_score": 5, "passed": true}')
        with self.assertRaises(JudgeParseError):
            parse_judge_response("not json")


if __name__ == "__main__":
    unittest.main()
