import math
import unittest

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metrics.cmi import (  # noqa: E402
    compute_cmi,
    compute_cmi_gamback_das,
    compute_cmi_report,
    compute_token_fertility,
    compute_token_fertility_report,
    language_profile,
    switch_point_stats,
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


class TestGambackDasCMI(unittest.TestCase):
    """Gambäck–Das CMI: 0 for *any* monolingual text, rises with balance
    and switching — unlike directional ``compute_cmi``."""

    def test_pure_english_is_zero(self):
        self.assertEqual(
            compute_cmi_gamback_das(
                "The quick brown fox jumps over the lazy dog."), 0.0)

    def test_pure_hindi_is_zero(self):
        self.assertEqual(
            compute_cmi_gamback_das(
                "Main kal subah market gaya aur maine do kilo chawal khareede."),
            0.0)

    def test_balanced_mix_exceeds_imbalanced(self):
        # More balanced mixes have a smaller dominant-language share.
        balanced = compute_cmi_gamback_das("tum kal the cat")
        imbalanced = compute_cmi_gamback_das(
            "tum kal the cat sat ran jumped quickly")
        self.assertTrue(0.0 < imbalanced < balanced <= 1.0)

    def test_neutral_only_is_zero(self):
        self.assertEqual(compute_cmi_gamback_das("12345 -- !!"), 0.0)
        self.assertEqual(compute_cmi_gamback_das(""), 0.0)

    def test_matches_hand_computed_value(self):
        # 2 hindi + 2 english classified tokens: 1 - 2/4 = 0.5
        text = "tum kal the cat"
        self.assertAlmostEqual(compute_cmi_gamback_das(text), 0.5, places=3)

    def test_profile_exposes_counts_and_shares(self):
        profile = language_profile("tum kal the cat")
        self.assertEqual(profile["hindi_tokens"], 2)
        self.assertEqual(profile["english_tokens"], 2)
        self.assertAlmostEqual(profile["hindi_share"], 0.5, places=3)
        self.assertAlmostEqual(profile["english_share"], 0.5, places=3)
        self.assertEqual(profile["cmi"], profile["hindi_share"])
        self.assertIn("spf", profile)
        self.assertIn("cmi_version", profile)


class TestSwitchPointFraction(unittest.TestCase):
    def test_monolingual_has_no_switches(self):
        en = switch_point_stats(
            "The quick brown fox jumps over the lazy dog.")
        self.assertEqual(en["alternation_points"], 0)
        self.assertEqual(en["spf"], 0.0)

    def test_alternating_sequence(self):
        # Classified sequence: hi, en, hi, en -> 3 alternations over 4 tokens
        stats = switch_point_stats("Main went kal to market subah early.")
        self.assertGreater(stats["alternation_points"], 0)
        self.assertAlmostEqual(
            stats["spf"],
            stats["alternation_points"] / (stats["classified_tokens"] - 1),
            places=6)

    def test_spf_bounded(self):
        for text in [
            "What is the total amount due tomorrow?",
            "Tumhara total kitna bacha hai?",
            "Amit ka total 42 hai and Priya ka total 43 hai.",
            "",
            "12345 -- !!",
        ]:
            stats = switch_point_stats(text)
            self.assertTrue(0.0 <= stats["spf"] <= 1.0)

    def test_single_classified_token(self):
        stats = switch_point_stats("kal")
        self.assertEqual(stats["spf"], 0.0)
        self.assertEqual(stats["classified_tokens"], 1)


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
