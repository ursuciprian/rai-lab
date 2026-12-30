"""Unit tests for single-factor serving report generator."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

import single_factor_serving_report as sfs  # noqa: E402


class TestSingleFactorServingReport(unittest.TestCase):
    def test_regenerates_deterministically_from_saved_jsons_and_refuses_missing_data(self) -> None:
        src = ROOT / "results" / "single_factor_serving_gb10"
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "sf"
            shutil.copytree(src, dst)
            r1 = sfs.generate_single_factor_report(dst)
            md1 = Path(r1["report_path"]).read_text(encoding="utf-8")
            svg1 = Path(r1["svg_path"]).read_text(encoding="utf-8")
            r2 = sfs.generate_single_factor_report(dst)
            md2 = Path(r2["report_path"]).read_text(encoding="utf-8")
            svg2 = Path(r2["svg_path"]).read_text(encoding="utf-8")
            self.assertEqual(md1, md2)
            self.assertEqual(svg1, svg2)
            self.assertIn("+80.2%", md1)
            self.assertIn("605.89", md1)

            # Removing a required JSON must raise FileNotFoundError rather than re-measuring
            (dst / "fp8_prefix_off" / "guarded_serving_bench.json").unlink()
            with self.assertRaises(FileNotFoundError):
                sfs.generate_single_factor_report(dst)


if __name__ == "__main__":
    unittest.main()
