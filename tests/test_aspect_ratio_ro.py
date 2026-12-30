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

    def test_non_monotonic_4arm_and_exact_numerator_averaging(self) -> None:
        import json
        import tempfile

        def _make_run(
            arm: str,
            seed: int,
            n_layer: int,
            n_embd: int,
            ffn: int,
            non_emb: int,
            val_bpb: float,
            wins_sum: int,
            wins_byte: int,
            fam_both: int,
            d4: float,
            tps: float,
        ) -> dict:
            return {
                "arm": arm,
                "seed": seed,
                "config": {"n_layer": n_layer, "n_embd": n_embd, "ffn_hidden": ffn},
                "params": non_emb + 64000 * n_embd,
                "embedding_params": 64000 * n_embd,
                "non_embedding_params": non_emb,
                "aspect_ratio_d_over_L": round(n_embd / n_layer, 1),
                "final_val_bpb": val_bpb,
                "final_plain_bpb": round(val_bpb + 0.4, 4),
                "ro_morph_minimal_pairs": {
                    "n_pairs": 24,
                    "wins_sum": wins_sum,
                    "wins_per_byte": wins_byte,
                    "accuracy_sum": round(wins_sum / 24, 4),
                    "accuracy_per_byte": round(wins_byte / 24, 4),
                    "families_both_correct_sum": fam_both,
                },
                "ro_continuations": {"mean_distinct_4_words": d4},
                "avg_tok_per_sec": tps,
            }

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            # Synthetic non-monotonic case: 8L has worse val_bpb AND lower distinct-4 than 6L
            specs = [
                ("deep_24l_640d", 24, 640, 1792, 84080000, [1.0197, 1.0178, 1.0120], [(20, 19), (19, 19), (20, 21)], 0.90, 140000.0),
                ("balanced_12l_768d", 12, 768, 2560, 75510000, [1.0158, 1.0191, 1.0169], [(21, 21), (19, 17), (20, 19)], 0.85, 170000.0),
                ("aspect128_8l_1024d", 8, 1024, 1536, 58740000, [1.0350, 1.0340, 1.0360], [(18, 18), (19, 18), (18, 19)], 0.72, 176000.0),
                ("wide_6l_960d", 6, 960, 2560, 63420000, [1.0231, 1.0288, 1.0317], [(21, 20), (18, 19), (20, 21)], 0.80, 198000.0),
            ]
            for arm, nl, ne, ffn, ne_p, bpbs, wins, d4, tps in specs:
                for sd, bpb, (ws, wb) in zip((42, 43, 44), bpbs, wins):
                    rec = _make_run(arm, sd, nl, ne, ffn, ne_p, bpb, ws, wb, 8, d4, tps)
                    (out_dir / f"{arm}_s{sd}_summary.json").write_text(json.dumps(rec), encoding="utf-8")

            res = ar.aggregate_aspect_ratio_report(out_dir)
            md = Path(res["report_path"]).read_text(encoding="utf-8")
            # Exact numerator-before-rounding rates: 59/72 = 81.94%, 60/72 = 83.33%
            self.assertIn("59/72 (`81.94%`)", md)
            self.assertIn("60/72 (`83.33%`)", md)
            # Must explicitly report non-monotonicity and NEVER hardcode "Sits directly between"
            self.assertIn("non-monotonic", md)
            self.assertNotIn("Sits directly between", md)
            # Must disclose non-embedding parameter confounding and 12-family non-equivalence
            self.assertIn("non-embedding", md.lower())
            self.assertIn("does not demonstrate statistical equivalence", md)


if __name__ == "__main__":
    unittest.main()
