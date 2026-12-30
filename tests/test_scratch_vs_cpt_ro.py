"""Unit tests for overnight/scratch_vs_cpt_ro_ablation.py offline report & SVG rendering."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "overnight"))

import scratch_vs_cpt_ro_ablation as sc  # noqa: E402


class TestScratchVsCptRo(unittest.TestCase):
    def test_offline_report_and_svg_are_deterministic_and_refuse_missing_json(self) -> None:
        sample = {
            "gpu": "NVIDIA GeForce RTX 5090",
            "train_budget_sec": 420.0,
            "seed": 42,
            "arms": [
                {
                    "arm": "from_scratch_bpe64k_125m",
                    "label": "From-Scratch 125M (bpe-64k-ro70)",
                    "init_type": "from_scratch",
                    "params": 124497152,
                    "actual_train_sec": 420.1,
                    "tokens_seen": 72000000,
                    "ro_fertility_tok_per_word": 1.335,
                    "decode_c1_ro_words_s": 210.0,
                    "eval_200_passages": {
                        "clean": {"bpb": 1.06, "total_bytes": 391002},
                        "plain": {"bpb": 1.48, "total_bytes": 376483},
                        "cedilla": {"bpb": 1.06, "total_bytes": 391002},
                        "typo": {"bpb": 1.24, "total_bytes": 391002},
                    },
                    "ro_morph_minimal_pairs": {"accuracy_sum": 0.75, "accuracy_per_byte": 0.75, "families_both_correct_sum": 7},
                },
                {
                    "arm": "qwen25_0p5b_cpt",
                    "label": "Qwen2.5-0.5B (CPT 420s)",
                    "init_type": "continued_pretraining",
                    "params": 494032768,
                    "actual_train_sec": 420.2,
                    "tokens_seen": 24000000,
                    "ro_fertility_tok_per_word": 2.24,
                    "decode_c1_ro_words_s": 65.0,
                    "eval_200_passages": {
                        "clean": {"bpb": 0.72, "total_bytes": 391002},
                        "plain": {"bpb": 0.94, "total_bytes": 376483},
                        "cedilla": {"bpb": 0.78, "total_bytes": 391002},
                        "typo": {"bpb": 0.91, "total_bytes": 391002},
                    },
                    "ro_morph_minimal_pairs": {"accuracy_sum": 0.9167, "accuracy_per_byte": 0.875, "families_both_correct_sum": 10},
                },
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            jpath = tdp / "sample.json"
            jpath.write_text(json.dumps(sample), encoding="utf-8")
            r1 = sc.generate_scratch_vs_cpt_report(jpath, tdp / "out")
            md1 = Path(r1["report_path"]).read_text(encoding="utf-8")
            r2 = sc.generate_scratch_vs_cpt_report(jpath, tdp / "out")
            md2 = Path(r2["report_path"]).read_text(encoding="utf-8")
            self.assertEqual(md1, md2)
            self.assertIn("Qwen2.5-0.5B", md1)
            jpath.unlink()
            with self.assertRaises(FileNotFoundError):
                sc.generate_scratch_vs_cpt_report(jpath, tdp / "out")


if __name__ == "__main__":
    unittest.main()
