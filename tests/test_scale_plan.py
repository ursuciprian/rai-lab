#!/usr/bin/env python3
"""Unit tests for overnight/scale_plan_1b_3b.py and infra/torchtitan_rai_1b_3b.toml."""

from __future__ import annotations

import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    tomllib = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "overnight"))

from scale_plan_1b_3b import build_scale_matrix, render_scale_plan_svg  # noqa: E402


class TestScalePlan1B3B(unittest.TestCase):
    @unittest.skipIf(tomllib is None, "tomllib requires Python 3.11+")
    def test_torchtitan_toml_is_valid_and_matches_adrs(self) -> None:
        cfg = tomllib.loads((REPO_ROOT / "infra/torchtitan_rai_1b_3b.toml").read_text(encoding="utf-8"))
        self.assertEqual(cfg["model"]["vocab_size"], 64000)
        self.assertEqual(cfg["model"]["swa_fallback_window"], 128)
        self.assertEqual(cfg["optimizer"]["name"], "hybrid_muon_adamw")
        self.assertEqual(cfg["lr_scheduler"]["name"], "wsd")

    def test_hybrid_kv_savings_and_qwen_svg(self) -> None:
        rows = build_scale_matrix()
        by_name = {r["name"]: r for r in rows}
        self.assertLess(
            by_name["RAI-3B Hybrid-ShortConv (2:1)"]["kv_32k_c32_gb"],
            by_name["RAI-3B Dense-GQA"]["kv_32k_c32_gb"] * 0.35,
        )
        self.assertLess(
            by_name["RAI-3B Hybrid-SWA (3:1, W=128)"]["kv_32k_c32_gb"],
            by_name["RAI-3B Dense-GQA"]["kv_32k_c32_gb"] * 0.28,
        )
        self.assertLess(
            by_name["RAI-3B Hybrid-ShortConv (2:1)"]["fsdp2_8gpu_muon_gb"],
            by_name["RAI-3B Hybrid-ShortConv (2:1)"]["fsdp2_8gpu_adamw_gb"],
        )
        svg = render_scale_plan_svg(rows)
        self.assertIn("viewBox=", svg)
        self.assertIn("#615ced", svg)
        ET.fromstring(svg)


if __name__ == "__main__":
    unittest.main()
