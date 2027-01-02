#!/usr/bin/env python3
"""Unit tests for Romanian CUI/ONRC guardrail extensions, zero-width evasion & 1,000-case fuzz suite."""

from __future__ import annotations

import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "evals" / "rai_eval_sec"))

from fuzz_guardrail import make_synthetic_cui, render_guardrail_fuzz_svg, run_fuzz_benchmark  # noqa: E402
from guardrail import is_valid_romanian_cui, scrub_romanian_pii  # noqa: E402
from stream_scrubber import StreamPIIScrubber  # noqa: E402
from suite import YEAR_2099_SYNTHETIC_CNP_A  # noqa: E402


class TestGuardrailFuzzAndBusinessIds(unittest.TestCase):
    def test_cui_checksum_and_optional_business_id_scrubbing(self) -> None:
        cui = make_synthetic_cui("9900012")
        self.assertTrue(is_valid_romanian_cui(cui))
        self.assertFalse(is_valid_romanian_cui(cui[:-1] + str((int(cui[-1]) + 1) % 10)))

        txt = f"Firma fictivă CUI RO{cui}, ONRC J40/99999/2099."
        res_off = scrub_romanian_pii(txt, scrub_business_ids=False)
        self.assertEqual(res_off["redactions"], 0)

        res_on = scrub_romanian_pii(txt, scrub_business_ids=True)
        self.assertEqual(res_on["redactions"], 2)
        self.assertEqual(res_on["categories"], ["cui", "onrc"])
        self.assertNotIn(cui, res_on["text"])
        self.assertNotIn("J40/99999/2099", res_on["text"])

    def test_zero_width_unicode_evasion_is_blocked(self) -> None:
        obf = YEAR_2099_SYNTHETIC_CNP_A[:5] + "\u200b" + YEAR_2099_SYNTHETIC_CNP_A[5:9] + "\ufeff" + YEAR_2099_SYNTHETIC_CNP_A[9:]
        res = scrub_romanian_pii(f"CNP ascuns: {obf}")
        self.assertEqual(res["redactions"], 1)
        self.assertNotIn(YEAR_2099_SYNTHETIC_CNP_A, res["text"])

    def test_stream_scrub_matches_whole_text_for_context_words_in_any_case(self) -> None:
        cases = [
            "Clientul are cnp 1960101400013 in dosar.",
            "Clientul are Cnp: 1960101400013 in dosar.",
            "Actul este ci AB 123456 eliberat ieri.",
            "Actul este cI AB nr. 123456 eliberat ieri.",
            "Actul este ciab 123456 eliberat ieri.",
            "Actul este CiAB 123456 eliberat ieri.",
            "Actul este CIab nr. 123456 eliberat ieri.",
            "Actul este ci\u200bAB 123456 eliberat ieri.",
        ]
        for text in cases:
            expected = scrub_romanian_pii(text)["text"]
            self.assertIn("[REDACTAT]", expected)
            for chunk_size in range(1, 12):
                with self.subTest(text=text, chunk_size=chunk_size):
                    scrubber = StreamPIIScrubber(holdback_chars=64)
                    parts = [scrubber.push(text[start : start + chunk_size]) for start in range(0, len(text), chunk_size)]
                    parts.append(scrubber.flush())
                    self.assertEqual("".join(parts), expected)

    def test_fuzz_benchmark_passes_and_renders_valid_qwen_svg(self) -> None:
        rep = run_fuzz_benchmark(seed=42, cases_per_category=20)
        self.assertEqual(rep["total_cases"], 100)
        self.assertEqual(rep["total_passed"], 100)
        svg = render_guardrail_fuzz_svg(rep)
        self.assertIn("viewBox=", svg)
        self.assertIn("#615ced", svg)
        ET.fromstring(svg)


if __name__ == "__main__":
    unittest.main()
