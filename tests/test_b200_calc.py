#!/usr/bin/env python3
"""Unit tests verifying B200 vs H100 compute parity across the reference pretraining ladder."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from b200_scaling_calc import LADDER, compute_prototype_totals, compute_row


class TestB200ScalingCalc(unittest.TestCase):
    def test_exact_h100_parity_with_reference_cost_estimates(self) -> None:
        for spec in LADDER:
            row = compute_row(spec)
            self.assertAlmostEqual(
                row["h100_hours"],
                spec.pax_h100_hours,
                delta=0.1,
                msg=f"H100 hours drift on {spec.label}",
            )

    def test_b200_monotonic_speedups(self) -> None:
        for spec in LADDER:
            row = compute_row(spec)
            self.assertLess(row["b200_bf16_hours"], row["h100_hours"])
            self.assertLess(row["b200_fp8_hours"], row["b200_bf16_hours"])

        totals = compute_prototype_totals()
        self.assertEqual(len(totals), 2)
        for t in totals:
            self.assertLess(t["b200_bf16_hours"], t["h100_hours"])
            self.assertLess(t["b200_fp8_hours"], t["b200_bf16_hours"])


if __name__ == "__main__":
    unittest.main()
