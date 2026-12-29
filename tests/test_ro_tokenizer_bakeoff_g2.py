#!/usr/bin/env python3
"""Unit tests for the G2 Romanian Tokenizer & Linguistic Bake-Off."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from ro_tokenizer_bakeoff_g2 import (  # noqa: E402
    CANDIDATES,
    CEDILLA_FROM_COMMA,
    CEDILLA_SENTENCES,
    CLITICS_30,
    DOMAIN_CORPUS,
    INFLECTION_PARADIGMS,
    MINIMAL_PAIRS_20,
    render_bakeoff_markdown,
    render_bakeoff_svg,
)

LEGACY_CEDILLAS = set("\u015f\u015e\u0163\u0162")


class TestG2TokenizerBakeoff(unittest.TestCase):
    def test_candidates_and_linguistic_suites(self) -> None:
        self.assertEqual(len(CANDIDATES), 10)
        self.assertEqual(len(DOMAIN_CORPUS), 4)
        for dom, paras in DOMAIN_CORPUS.items():
            self.assertGreaterEqual(len(paras), 6, f"Domain {dom} too small")
            for p in paras:
                self.assertFalse(any(ch in LEGACY_CEDILLAS for ch in p))

        self.assertEqual(len(CEDILLA_SENTENCES), 16)
        for s in CEDILLA_SENTENCES:
            self.assertNotEqual(s, s.translate(CEDILLA_FROM_COMMA))

        self.assertEqual(len(CLITICS_30), 30)
        self.assertEqual(len(INFLECTION_PARADIGMS), 12)
        self.assertEqual(sum(len(fs) for _, fs in INFLECTION_PARADIGMS), 48)
        self.assertEqual(len(MINIMAL_PAIRS_20), 20)

    def test_markdown_and_svg_render(self) -> None:
        sample = [
            {
                "name": "bpe-64k-ro70",
                "family": "RO-native",
                "vocab_size": 64000,
                "normalizer": "Sequence",
                "overall_tok_per_word": 1.32,
                "overall_bytes_per_tok": 5.6,
                "words_per_1000_tok": 757.6,
                "strip_diacritics_inflation_pct": 2.4,
                "cedilla_exact_id_match_pct": 100.0,
                "cedilla_token_inflation_pct": 0.0,
                "clitics_tok_per_form": 2.1,
                "clitics_le2_tok_pct": 70.0,
                "inflection_tok_per_form": 2.3,
                "inflection_stem_consistency_pct": 83.3,
                "minimal_pair_distinct_pct": 100.0,
                "by_domain": {
                    "news_economy": {"tok_per_word": 1.30},
                    "legislation_admin": {"tok_per_word": 1.28},
                    "forums_romgleza": {"tok_per_word": 1.38},
                    "literature_classic": {"tok_per_word": 1.32},
                },
            }
        ]
        md = render_bakeoff_markdown(sample)
        svg = render_bakeoff_svg(sample)
        self.assertIn("bpe-64k-ro70", md)
        self.assertNotIn("pax-bpe-", md)
        self.assertIn("neurograf-80k", md)
        self.assertIn("<svg", svg)


if __name__ == "__main__":
    unittest.main()
