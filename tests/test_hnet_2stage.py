"""Unit tests for overnight/hnet_ro_prehook_and_2stage.py (Issue #5)."""

from __future__ import annotations

import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "overnight"))

import hnet_ro_prehook_and_2stage as h2  # noqa: E402


class TestHNet2StageAndPrehook(unittest.TestCase):
    def test_ro_byte_prehook_cedilla_nfd_zw_and_non_utf8(self) -> None:
        raw = "Constituţia României: şcoală, ţară, Ştefan, Ţepeş, ce\u200btățean.".encode("utf-8")
        out = h2.ro_nfc_cedilla_normalize_bytes(raw).decode("utf-8")
        self.assertEqual(out, "Constituția României: școală, țară, Ștefan, Țepeș, cetățean.")
        # Non-UTF-8 raw bytes round-trip safely without raising UnicodeDecodeError.
        invalid = b"\xff\xfeabc" + "ş".encode("utf-8")
        fixed = h2.ro_nfc_cedilla_normalize_bytes(invalid)
        self.assertTrue(fixed.startswith(b"\xff\xfeabc"))
        self.assertTrue(fixed.endswith("ș".encode("utf-8")))

    def test_scaling_matrix_and_svg_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            # Default report generation must refuse to silently re-measure when JSON is missing.
            with self.assertRaises(FileNotFoundError):
                h2.generate_report(out_dir)
            payload = h2.generate_report(out_dir, rebench_prehook=True)
            self.assertTrue(payload["prehook"]["cedilla_exact_parity"])
            self.assertEqual(len(payload["scaling_matrix"]), 5)
            # 2-stage main attention FLOPs must be strictly under 15% of dense BPE across all scales.
            for row in payload["scaling_matrix"]:
                self.assertLess(row["h2_attn_pct_of_dense"], 15.0)
            svg = (out_dir / "hnet_2stage_crossover_chart.svg").read_text(encoding="utf-8")
            root = ET.fromstring(svg)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertIn("viewBox", root.attrib)

    def test_gpu_bench_report_and_svg_delimit_simulated_step_timings(self) -> None:
        raw_json = REPO_ROOT / "results" / "hnet_2stage" / "dgx02_hnet_2stage_gpu_bench.json"
        prehook_src = REPO_ROOT / "results" / "hnet_2stage" / "hnet_2stage_prehook.json"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            gpu_dst = out_dir / "dgx02_hnet_2stage_gpu_bench.json"
            pre_dst = out_dir / "hnet_2stage_prehook.json"
            gpu_bytes = raw_json.read_bytes()
            pre_bytes = prehook_src.read_bytes()
            gpu_dst.write_bytes(gpu_bytes)
            pre_dst.write_bytes(pre_bytes)
            h2.generate_report(out_dir)
            report1 = (out_dir / "HNET_2STAGE_PREHOOK_REPORT.md").read_text(encoding="utf-8")
            h2.generate_report(out_dir)
            report = (out_dir / "HNET_2STAGE_PREHOOK_REPORT.md").read_text(encoding="utf-8")
            self.assertEqual(report1, report)
            self.assertEqual(gpu_dst.read_bytes(), gpu_bytes)
            self.assertEqual(pre_dst.read_bytes(), pre_bytes)
            svg = (out_dir / "hnet_2stage_gpu_bench_chart.svg").read_text(encoding="utf-8")
            root = ET.fromstring(svg)
            self.assertTrue(root.tag.endswith("svg"))
            # Observed raw timings preserved, conversion assumptions explicit, no text-generation claim.
            self.assertIn("702.75", report)
            self.assertIn("498.36", report)
            self.assertIn("5.10 bytes/word", report)
            self.assertIn("no romanian text", report.lower())
            self.assertIn("no claim of serving superiority", report.lower())
            self.assertNotIn("1612 RO w/s", svg)
            self.assertNotIn("1,611.6", svg)
            self.assertNotIn("RO words/s", svg)
            self.assertIn("No Text", svg)

    @unittest.skipUnless(h2.HAS_TORCH, "PyTorch not installed")
    def test_2stage_hnet_strict_byte_causal_invariance_and_backward(self) -> None:
        import torch

        torch.manual_seed(7)
        model = h2.HNet2StageByteLM(d0=32, d1=48, d2=64, n_heads_main=4, n_layers_main=2)
        model.eval()
        x1 = torch.randint(32, 127, (2, 40), dtype=torch.long)
        x2 = x1.clone()
        x2[:, 20:] = (x2[:, 20:] + 17) % 95 + 32
        with torch.no_grad():
            y1, _ = model(x1)
            y2, _ = model(x2)
        diff = float((y1[:, :20] - y2[:, :20]).abs().max().item())
        self.assertLess(diff, 1e-4, f"2-stage H-Net leaked future bytes: max diff={diff}")

        # Verify end-to-end gradient flow through both DC stages.
        model.train()
        logits, aux = model(x1)
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 256), x1[:, 1:].reshape(-1)) + 0.03 * aux["ratio_loss"]
        loss.backward()
        self.assertIsNotNone(model.dc1.wq.weight.grad)
        self.assertIsNotNone(model.dc2.wq.weight.grad)
        self.assertGreater(float(model.dc1.wq.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(model.dc2.wq.weight.grad.abs().sum().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
