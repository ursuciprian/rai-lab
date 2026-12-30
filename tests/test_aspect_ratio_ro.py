"""Unit tests for `overnight/aspect_ratio_ro_ablation.py` and BPE UTF-8 split measurement."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "overnight") not in sys.path:
    sys.path.insert(0, str(ROOT / "overnight"))

import aspect_ratio_ro_ablation as ar  # noqa: E402
import hnet_byte_ablation as hnet  # noqa: E402
from arch_proxy_ablation import analytical_param_count  # noqa: E402


class TestAspectRatioAndBpeSplits(unittest.TestCase):
    def test_aspect_arms_are_iso_parameter_within_half_percent(self) -> None:
        counts = {name: analytical_param_count(cfg) for name, cfg in ar.ASPECT_ARMS.items()}
        ref = counts["balanced_12l_768d"]
        for name, c in counts.items():
            rel_diff = abs(c - ref) / ref
            self.assertLess(rel_diff, 0.005, f"{name} param count {c:,} drifts >0.5% from {ref:,}")

    def test_minimal_pairs_are_counterbalanced_2x2_families(self) -> None:
        self.assertEqual(len(ar.RO_MORPH_MINIMAL_PAIRS), 24)
        families: dict[str, list[dict[str, str]]] = {}
        for row in ar.RO_MORPH_MINIMAL_PAIRS:
            self.assertNotEqual(row["correct"].strip(), row["incorrect"].strip())
            families.setdefault(row["family"], []).append(row)
        self.assertEqual(len(families), 12)
        for fam, rows in families.items():
            self.assertEqual(len(rows), 2, fam)

    def test_bpe_mid_utf8_split_detector_counts_split_diacritic(self) -> None:
        # "ș" in UTF-8 is [0xC8, 0x99]; in GPT-2 byte-to-unicode:
        b2u = {v: k for k, v in hnet._GPT2_U2B.items()}

        class FakeEnc:
            def __init__(self, tokens: list[str]) -> None:
                self.tokens = tokens

        class FakeTokSplit:
            def encode(self, text: str) -> FakeEnc:
                raw = text.encode("utf-8")
                # Force every single byte to be its own token -> continuation bytes become mid-UTF8 splits!
                return FakeEnc([b2u[b] for b in raw])

        class FakeTokWhole:
            def encode(self, text: str) -> FakeEnc:
                # Single whole token -> 0 internal splits
                raw = text.encode("utf-8")
                return FakeEnc(["".join(b2u[b] for b in raw)])

        sp_split = hnet.measure_bpe_mid_utf8_splits(FakeTokSplit(), "aș")
        # "aș" = [0x61, 0xC8, 0x99] -> 2 internal boundaries (at 0xC8 and at 0x99); 0x99 is mid-UTF8!
        self.assertEqual(sp_split, (1, 2))
        self.assertEqual(hnet.measure_bpe_mid_utf8_splits(FakeTokWhole(), "aș"), (0, 0))

    def test_aspect_ratio_report_regenerates_deterministically(self) -> None:
        import shutil
        import tempfile

        src = ROOT / "results" / "aspect_ratio_ro"
        if not (src / "wide_6l_960d_s42_summary.json").is_file():
            self.skipTest("aspect_ratio_ro JSONs not yet present")
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "ar"
            shutil.copytree(src, dst)
            r1 = ar.aggregate_aspect_ratio_report(dst)
            md1 = Path(r1["report_path"]).read_text(encoding="utf-8")
            r2 = ar.aggregate_aspect_ratio_report(dst)
            md2 = Path(r2["report_path"]).read_text(encoding="utf-8")
            self.assertEqual(md1, md2)
            self.assertIn("balanced_12l_768d", md1)
            for fp in dst.glob("wide_6l_960d_s*_summary.json"):
                fp.unlink()
            with self.assertRaises(FileNotFoundError):
                ar.aggregate_aspect_ratio_report(dst)


if __name__ == "__main__":
    unittest.main()
