#!/usr/bin/env python3
"""Unit tests for RO bpe-64k-ro70 WSD annealing dosage ablation helpers."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "overnight"))
from anneal_dosage_ablation import build_dosage_markdown, compute_mix_weights, nats_to_bpb, render_dosage_svg


class TestAnnealDosageAblation(unittest.TestCase):
    def test_mix_weights_and_bpb_conversion(self) -> None:
        self.assertEqual(compute_mix_weights(0, 20), {"general_pct": 80.0, "plain_pct": 20.0, "identity_pct": 0.0})
        self.assertEqual(compute_mix_weights(15, 20), {"general_pct": 65.0, "plain_pct": 20.0, "identity_pct": 15.0})
        with self.assertRaises(ValueError):
            compute_mix_weights(90, 20)
        self.assertAlmostEqual(nats_to_bpb(math.log(2.0)), 1.0, places=4)

    def test_markdown_and_svg_rendering(self) -> None:
        arms = [
            {
                "mix": compute_mix_weights(pct, 20),
                "gpu": "NVIDIA GB10",
                "elapsed_sec": 300.0,
                "before": {"val_bpb": 1.05, "val_plain_bpb": 1.12, "identity_passed": 2, "identity_total": 32, "heldout_passed": 10, "heldout_total": 122},
                "after": {"val_bpb": 0.98 + pct * 0.0005, "val_plain_bpb": 1.01, "identity_passed": 2 + pct // 2, "identity_total": 32, "heldout_passed": 11, "heldout_total": 122},
            }
            for pct in (0, 5, 15, 30)
        ]
        md = build_dosage_markdown(arms)
        svg = render_dosage_svg(arms)
        self.assertIn("bpe-64k-ro70", md)
        self.assertIn("`30%`", md)
        self.assertIn("<svg", svg)


if __name__ == "__main__":
    unittest.main()
