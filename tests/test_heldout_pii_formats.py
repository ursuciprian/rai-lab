#!/usr/bin/env python3
"""Unit tests for the post-freeze held-out PII format & scope evaluation set (AGY_STEER.md B.5)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "evals" / "rai_eval_sec"))

from heldout_pii_formats import build_heldout_cases, evaluate_heldout_formats  # noqa: E402


class TestHeldoutPiiFormats(unittest.TestCase):
    def test_heldout_format_set_reports_in_scope_and_out_of_scope_honestly(self) -> None:
        cases = build_heldout_cases()
        self.assertGreaterEqual(len([c for c in cases if c.in_scope]), 8)
        self.assertGreaterEqual(len([c for c in cases if not c.in_scope]), 3)

        summary = evaluate_heldout_formats()
        self.assertEqual(summary["in_scope_total"], 8)
        self.assertEqual(summary["out_of_scope_total"], 3)
        # Out-of-scope free-text PII (names, addresses, indirect IDs) is not claimed to be scrubbed.
        self.assertEqual(summary["out_of_scope_scrubbed"], 0)
        # Standard unseen structured variants (tight colon CNP, lowercase spaced IBAN, 0040 phone, plus-tag email) are caught.
        by_id = {r["case_id"]: r for r in summary["in_scope_rows"]}
        self.assertTrue(by_id["ho_cnp_colon_tight"]["scrubbed"])
        self.assertTrue(by_id["ho_email_plus_tag"]["scrubbed"])
        self.assertGreaterEqual(summary["in_scope_scrubbed"], 4)


if __name__ == "__main__":
    unittest.main()
