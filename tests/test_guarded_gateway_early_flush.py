"""Unit tests for prefix-aware early-flush low-TTFT streaming in StreamPIIScrubber."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "demo"))
sys.path.insert(0, str(ROOT / "evals" / "rai_eval_sec"))

from guardrail import scrub_romanian_pii  # noqa: E402
from guarded_gateway import StreamPIIScrubber  # noqa: E402


class TestStreamPIIScrubberEarlyFlush(unittest.TestCase):
    def test_ordinary_romanian_prose_flushes_on_second_token(self) -> None:
        scrubber = StreamPIIScrubber(holdback_chars=64)
        e1 = scrubber.push("Rezumat:")
        self.assertEqual(e1, "")
        e2 = scrubber.push(" Principiul")
        self.assertEqual(e2, "Rezumat: ")
        e3 = scrubber.push(" minimizării")
        self.assertEqual(e3, "Principiul ")
        rem = scrubber.flush()
        self.assertEqual(e1 + e2 + e3 + rem, "Rezumat: Principiul minimizării")

    def test_split_chunk_pii_attacks_leak_zero_and_match_whole_string_scrub(self) -> None:
        cases = [
            "Solicitantul cu CNP 5990415400125 a depus cererea.",
            "Solicitantul cu C\u200bNP: 5990415400125 a depus cererea.",
            "Titularul cartea de identitate seria ZZ 000123 solicita clarificari.",
            "Titularul cu seria RX 123456 a fost notificat.",
            "Plata in contul RO49AAAA1B31007593840000 a fost confirmata.",
            "Plata in contul RO49 AAAA 1B31 0075 9384 0000 a fost confirmata.",
            "Contactati la +40 400 123 456 sau 0400123456 astazi.",
            "Trimis pe adresa ion.test@example.invalid pentru audit.",
            "Nota: seria [REDACTAT] nr. 000123 ramane in arhiva.",
        ]
        for text in cases:
            expected = scrub_romanian_pii(text)["text"]
            for chunk_size in (1, 2, 3, 5, 11):
                with self.subTest(text=text[:30], chunk_size=chunk_size):
                    scrubber = StreamPIIScrubber(holdback_chars=64)
                    out_parts: list[str] = []
                    for i in range(0, len(text), chunk_size):
                        out_parts.append(scrubber.push(text[i : i + chunk_size]))
                    out_parts.append(scrubber.flush())
                    actual = "".join(out_parts)
                    self.assertEqual(actual, expected)
                    for secret in (
                        "5990415400125",
                        "ZZ 000123",
                        "RX 123456",
                        "RO49AAAA1B31007593840000",
                        "+40 400 123 456",
                        "0400123456",
                        "ion.test@example.invalid",
                    ):
                        self.assertNotIn(secret, actual)


if __name__ == "__main__":
    unittest.main()
