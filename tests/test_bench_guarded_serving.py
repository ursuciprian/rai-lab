"""Deterministic unit tests for benchmarks/bench_guarded_serving.py."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

import bench_guarded_serving as bgs  # noqa: E402


class TestBenchGuardedServing(unittest.TestCase):
    def test_aggregate_reproduces_the_committed_report(self) -> None:
        src = REPO_ROOT / "results" / "inference_opt"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            for name in ("gb10_vllm_fp8_bench.json", "gb10_vllm_bf16_bench.json", "guarded_serving_bench.json"):
                shutil.copy2(src / name, out_dir / name)
            self.assertEqual(bgs.aggregate_multi_engine_reports(out_dir), {"engines": 3})
            name = "GUARDED_SERVING_BENCH_REPORT.md"
            self.assertEqual((out_dir / name).read_text(encoding="utf-8"), (src / name).read_text(encoding="utf-8"))
            root = ET.fromstring((out_dir / "guarded_serving_overhead_chart.svg").read_text(encoding="utf-8"))
            self.assertTrue(root.tag.endswith("svg"))

    def test_aggregate_refuses_an_empty_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            bgs.aggregate_multi_engine_reports(Path(tmp))


if __name__ == "__main__":
    unittest.main()
