import math
import unittest

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metrics.cmi import (  # noqa: E402
    compute_cmi,
    compute_cmi_report,
    compute_token_fertility,
    compute_token_fertility_report,
    word_count,
)


class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    def __init__(self, ratio=2.0):
        self.ratio = ratio
        self.calls = []

    def encode(self, text, add_special_tokens=False):
        self.calls.append((text, add_special_tokens))
        words = max(1, word_count(text))
        return FakeEncoding(list(range(math.ceil(words * self.ratio))))


class TestCMI(unittest.TestCase):
    def test_pure_english_is_zero(self):
        text = "The quick brown fox jumps over the lazy dog near the river bank."
        report = compute_cmi_report(text)
        self.assertEqual(report.cmi, 0.0)
        self.assertGreater(report.english_tokens, 0)
        self.assertEqual(report.hindi_tokens, 0)

    def test_pure_hinglish_is_one(self):
        text = "Main kal subah market gaya aur maine do kilo chawal khareede."
        report = compute_cmi_report(text)
        self.assertEqual(report.cmi, 1.0)
        self.assertGreater(report.hindi_tokens, 0)
        self.assertEqual(report.english_tokens, 0)

    def test_mixed_text_is_between_zero_and_one(self):
        text = "Main kal subah market gaya and bought two kilos of rice for dinner."
        cmi = compute_cmi(text)
        self.assertTrue(0.0 < cmi < 1.0)

    def test_empty_and_neutral_text(self):
        self.assertEqual(compute_cmi(""), 0.0)
        self.assertEqual(compute_cmi("12345 -- !!"), 0.0)

    def test_report_is_bounded(self):
        for text in [
            "What is the total amount due tomorrow?",
            "Tumhara total kitna bacha hai?",
            "Amit ka total 42 hai and Priya ka total 43 hai.",
        ]:
            self.assertTrue(0.0 <= compute_cmi(text) <= 1.0)


class TestTokenFertility(unittest.TestCase):
    def test_word_count_ignores_punctuation(self):
        self.assertEqual(word_count("Hello, world! 123"), 3)

    def test_token_fertility_with_fast_tokenizer_protocol(self):
        tokenizer = FakeTokenizer(ratio=1.5)
        report = compute_token_fertility("one two three four", tokenizer, "fake")
        self.assertEqual(report.tokenizer_name, "fake")
        self.assertEqual(report.word_count, 4)
        self.assertEqual(report.token_count, 6)
        self.assertAlmostEqual(report.fertility, 1.5)
        self.assertEqual(tokenizer.calls, [("one two three four", False)])

    def test_token_fertility_report_mapping(self):
        reports = compute_token_fertility_report(
            "one two three",
            {"fake-a": FakeTokenizer(2.0), "fake-b": FakeTokenizer(3.0)},
        )
        self.assertAlmostEqual(reports["fake-a"].fertility, 2.0)
        self.assertAlmostEqual(reports["fake-b"].fertility, 3.0)

    def test_token_fertility_rejects_empty_text(self):
        with self.assertRaises(ValueError):
            compute_token_fertility("", FakeTokenizer())


if __name__ == "__main__":
    unittest.main()
