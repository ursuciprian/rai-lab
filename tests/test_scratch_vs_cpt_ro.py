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
                    "train_tok_per_sec": 171387.8,
                    "train_ro_words_per_sec": 128380.4,
                    "eval_200_passages": {
                        "clean": {"bpb": 1.06, "total_bytes": 391002},
                        "plain": {"bpb": 1.48, "total_bytes": 376483},
                        "cedilla": {"bpb": 1.06, "total_bytes": 391002, "norm_drift_count": 198},
                        "typo": {"bpb": 1.24, "total_bytes": 391002},
                    },
                    "ro_morph_minimal_pairs": {
                        "n_pairs": 24,
                        "wins_sum": 18,
                        "accuracy_sum": 0.75,
                        "wins_per_byte": 18,
                        "accuracy_per_byte": 0.75,
                        "families_both_correct_sum": 7,
                    },
                },
                {
                    "arm": "qwen25_0p5b_cpt",
                    "label": "Qwen2.5-0.5B (CPT 420s)",
                    "init_type": "continued_pretraining",
                    "params": 494032768,
                    "actual_train_sec": 420.2,
                    "tokens_seen": 24000000,
                    "ro_fertility_tok_per_word": 2.24,
                    "train_tok_per_sec": 57115.7,
                    "train_ro_words_per_sec": 25498.1,
                    "eval_200_passages": {
                        "clean": {"bpb": 0.72, "total_bytes": 391002},
                        "plain": {"bpb": 0.94, "total_bytes": 376483},
                        "cedilla": {"bpb": 0.78, "total_bytes": 391002},
                        "typo": {"bpb": 0.91, "total_bytes": 391002},
                    },
                    "ro_morph_minimal_pairs": {
                        "n_pairs": 24,
                        "wins_sum": 22,
                        "accuracy_sum": 0.9167,
                        "wins_per_byte": 21,
                        "accuracy_per_byte": 0.875,
                        "families_both_correct_sum": 10,
                    },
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
            self.assertIn("22/24 (`91.67%`)", md1)
            jpath.unlink()
            with self.assertRaises(FileNotFoundError):
                sc.generate_scratch_vs_cpt_report(jpath, tdp / "out")

    def test_causal_next_token_loss_decreases_without_double_shift(self) -> None:
        import importlib.util

        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed")
        import torch
        import torch.nn as nn

        torch.manual_seed(42)
        vocab = 8
        # Repeating deterministic cycle [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, ...]
        seq = torch.arange(32) % vocab
        x = seq[:-1].unsqueeze(0)
        y = seq[1:].unsqueeze(0)

        # Tiny causal bigram/MLP model: logits[t] must predict y[t] = (x[t] + 1) % vocab (NOT t+2!)
        model = nn.Sequential(nn.Embedding(vocab, 16), nn.Linear(16, vocab))
        opt = torch.optim.AdamW(model.parameters(), lr=5e-2)
        loss0 = float(sc.compute_causal_next_token_loss(model(x), y).item())
        for _ in range(80):
            opt.zero_grad()
            loss = sc.compute_causal_next_token_loss(model(x), y)
            loss.backward()
            opt.step()
        loss_final = float(sc.compute_causal_next_token_loss(model(x), y).item())
        self.assertLess(loss_final, 0.2)
        self.assertLess(loss_final, loss0 * 0.2)
        preds = model(x).argmax(dim=-1)
        self.assertTrue(torch.equal(preds, y))


if __name__ == "__main__":
    unittest.main()
