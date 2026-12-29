#!/usr/bin/env python3
"""Offline CPU fixture tests verifying the 6 training-pipeline audit fixes (REVIEW.md)."""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "overnight"))

try:
    import numpy as np
    import torch
    from safetensors.torch import save_file as _sf_save  # noqa: F401
    from tokenizers import Tokenizer

    HAS_TRAINING_DEPS = True
except Exception:
    HAS_TRAINING_DEPS = False


@unittest.skipUnless(HAS_TRAINING_DEPS, "torch/numpy/safetensors/tokenizers not installed")
class TestTrainingReviewFixes(unittest.TestCase):
    def test_prepare_rowiki_cache_validation_rejects_stale_or_incomplete_cache(self) -> None:
        import prepare_rowiki as prepare

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "prep"
            dump = Path(td) / "fixture.gz"
            with gzip.open(dump, "wt", encoding="utf-8") as fh:
                for i in range(70):
                    fh.write(json.dumps({"title": f"Articol {i}", "text": "Știință și învățământ. " * 25}) + "\n")

            def run_prep(*, max_docs: int, vocab_size: int = 512, seed: int = 42) -> dict:
                argv = [
                    "prepare_rowiki.py",
                    "--out-dir",
                    str(out_dir),
                    "--dump-path",
                    str(dump),
                    "--max-docs",
                    str(max_docs),
                    "--vocab-size",
                    str(vocab_size),
                    "--seed",
                    str(seed),
                ]
                with (
                    patch.object(prepare, "download_dump", return_value=dump),
                    patch.object(sys, "argv", argv),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    prepare.main()
                return json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))

            # 1) Capped 50 of 70 docs, then full request (max_docs=0) MUST rebuild all 70 docs.
            m50 = run_prep(max_docs=50)
            self.assertEqual(m50["extract"]["kept_documents"], 50)
            m70 = run_prep(max_docs=0)
            self.assertEqual(m70["extract"]["kept_documents"], 70)

            # 2) Deleting val.bin MUST invalidate cache and recreate val.bin.
            (out_dir / "val.bin").unlink()
            self.assertFalse(
                prepare.validate_prepared_cache(
                    out_dir, dump_path=dump, vocab_size=512, max_docs=0, val_fraction=0.02, seed=42
                )
            )
            run_prep(max_docs=0)
            self.assertTrue((out_dir / "val.bin").is_file())
            self.assertTrue(
                prepare.validate_prepared_cache(
                    out_dir, dump_path=dump, vocab_size=512, max_docs=0, val_fraction=0.02, seed=42
                )
            )

            # 3) Changing seed or vocab_size MUST invalidate cache and rebuild.
            self.assertFalse(
                prepare.validate_prepared_cache(
                    out_dir, dump_path=dump, vocab_size=512, max_docs=0, val_fraction=0.02, seed=99
                )
            )
            self.assertFalse(
                prepare.validate_prepared_cache(
                    out_dir, dump_path=dump, vocab_size=384, max_docs=0, val_fraction=0.02, seed=42
                )
            )
            m_seed99 = run_prep(max_docs=0, seed=99)
            self.assertEqual(m_seed99["prepare_config"]["seed"], 99)
            m_v384 = run_prep(max_docs=0, vocab_size=384, seed=99)
            self.assertEqual(m_v384["prepare_config"]["vocab_size"], 384)
            self.assertLessEqual(m_v384["tokenizer"]["vocab_size"], 384)

    def test_anneal_checkpoint_selector_best_before_final_base_best_and_reused_dir(self) -> None:
        import anneal_rai100m as anneal
        import train_rai100m as train

        cpu = torch.device("cpu")
        cfg = train.ModelConfig(vocab_size=64, seq_len=16, n_layer=1, n_embd=16, n_head=2, n_kv_head=1, ffn_hidden=32)

        def make_model(val: float) -> train.RAILanguageModel:
            m = train.RAILanguageModel(cfg)
            with torch.no_grad():
                for p in m.parameters():
                    p.fill_(val)
            return m

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)

            # Case A: best_before_final (step 1 beats step 0, step 2 degrades -> selects step 1)
            m_a = make_model(0.1)
            ckpt_a = d / "case_a" / "best_model.safetensors"
            sel_a = anneal.AnnealCheckpointSelector(
                m_a, ckpt_a, {"step": 0, "val_nats_per_byte": 0.60, "val_plain_nats_per_byte": 0.80}
            )
            with torch.no_grad():
                for p in m_a.parameters():
                    p.fill_(0.2)
            self.assertTrue(
                sel_a.maybe_update(m_a, {"step": 1, "val_nats_per_byte": 0.55, "val_plain_nats_per_byte": 0.70})
            )
            sha_step1 = sel_a.best_sha
            with torch.no_grad():
                for p in m_a.parameters():
                    p.fill_(0.3)
            self.assertFalse(
                sel_a.maybe_update(m_a, {"step": 2, "val_nats_per_byte": 0.65, "val_plain_nats_per_byte": 0.90})
            )
            best_step, best_sha, selected_rec = sel_a.finalize(m_a, final_step=2, device=cpu)
            self.assertEqual(best_step, 1)
            self.assertEqual(best_sha, sha_step1)
            self.assertEqual(selected_rec["step"], 1)
            self.assertAlmostEqual(selected_rec["val_nats_per_byte"], 0.55)
            self.assertAlmostEqual(float(m_a.tok_emb.weight[0, 0].item()), 0.2, places=5)

            # Case B: base_stays_best (no step improves -> selects step 0 with step-0 weights)
            m_b = make_model(0.4)
            ckpt_b = d / "case_b" / "best_model.safetensors"
            sel_b = anneal.AnnealCheckpointSelector(
                m_b, ckpt_b, {"step": 0, "val_nats_per_byte": 0.50, "val_plain_nats_per_byte": 0.60}
            )
            sha_step0 = sel_b.best_sha
            with torch.no_grad():
                for p in m_b.parameters():
                    p.fill_(0.9)
            self.assertFalse(
                sel_b.maybe_update(m_b, {"step": 1, "val_nats_per_byte": 0.58, "val_plain_nats_per_byte": 0.70})
            )
            best_step_b, best_sha_b, rec_b = sel_b.finalize(m_b, final_step=1, device=cpu)
            self.assertEqual(best_step_b, 0)
            self.assertEqual(best_sha_b, sha_step0)
            self.assertEqual(rec_b["step"], 0)
            self.assertAlmostEqual(float(m_b.tok_emb.weight[0, 0].item()), 0.4, places=5)

            # Case C: reused directory with stale best_model.safetensors MUST overwrite stale file
            ckpt_c = d / "case_c" / "best_model.safetensors"
            ckpt_c.parent.mkdir(parents=True, exist_ok=True)
            stale_model = make_model(0.77)
            stale_sha = train.save_safetensors_checkpoint(stale_model, ckpt_c)
            fresh_base = make_model(0.15)
            sel_c = anneal.AnnealCheckpointSelector(
                fresh_base, ckpt_c, {"step": 0, "val_nats_per_byte": 0.50, "val_plain_nats_per_byte": 0.60}
            )
            self.assertNotEqual(sel_c.best_sha, stale_sha)
            with torch.no_grad():
                for p in fresh_base.parameters():
                    p.fill_(0.88)
            sel_c.maybe_update(fresh_base, {"step": 1, "val_nats_per_byte": 0.90, "val_plain_nats_per_byte": 0.95})
            step_c, sha_c, _ = sel_c.finalize(fresh_base, final_step=1, device=cpu)
            self.assertEqual(step_c, 0)
            self.assertNotEqual(sha_c, stale_sha)
            self.assertAlmostEqual(float(fresh_base.tok_emb.weight[0, 0].item()), 0.15, places=5)

    def test_sampler_exact_fit_and_mixed_batch_validation(self) -> None:
        import anneal_rai100m as anneal
        import train_rai100m as train

        cpu = torch.device("cpu")
        # Exact fit: 17 tokens for seq_len=16 has 1 valid window (start=0)
        x, y = train.sample_mmap_batch(np.arange(17, dtype=np.uint16), 1, 16, np.random.default_rng(1), cpu)
        self.assertTrue(torch.equal(x, torch.arange(16, dtype=torch.long)[None, :]))
        self.assertTrue(torch.equal(y, torch.arange(1, 17, dtype=torch.long)[None, :]))

        # Too short (16 tokens for seq_len=16) raises explicit ValueError
        with self.assertRaises(ValueError):
            train.sample_mmap_batch(np.arange(16, dtype=np.uint16), 1, 16, np.random.default_rng(1), cpu)

        # Mixed batch rejects incompatible batch sizes < 4
        arrs = [np.full(17, i, dtype=np.uint16) for i in range(3)]
        for bad_bs in (1, 2, 3):
            with self.assertRaises(ValueError):
                anneal.sample_mixed_batch(*arrs, bad_bs, 16, np.random.default_rng(7), cpu)

        # Valid batch_size=8 gives exact [5, 2, 1] rows summing to 8 even on exact-fit 17-token shards
        xx, yy = anneal.sample_mixed_batch(*arrs, 8, 16, np.random.default_rng(7), cpu)
        self.assertEqual(len(xx), 8)
        self.assertEqual(len(yy), 8)
        self.assertEqual(torch.bincount(xx[:, 0], minlength=3).tolist(), [5, 2, 1])

    def test_exact_byte_eval_and_word_boundary_fact_probes(self) -> None:
        import anneal_rai100m as anneal
        import prepare_rowiki as prepare
        import train_rai100m as train
        import tokenizers.decoders as decoders
        import tokenizers.models as models
        import tokenizers.pre_tokenizers as pre_tokenizers
        import tokenizers.trainers as trainers

        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.train_from_iterator(
            ["România și București, Știință și învățământ. " * 20],
            trainer=trainers.BpeTrainer(
                vocab_size=300, min_frequency=1, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
            ),
        )
        ids = np.asarray(tok.encode("România și București, Știință și învățământ. " * 10).ids, dtype=np.uint16)
        cfg = train.ModelConfig(
            vocab_size=tok.get_vocab_size(), seq_len=16, n_layer=1, n_embd=16, n_head=2, n_kv_head=1, ffn_hidden=32
        )
        model = train.RAILanguageModel(cfg)
        res = train.evaluate_split_exact_bytes(model, ids, tok, seq_len=16, max_windows=3, device=torch.device("cpu"))
        self.assertEqual(res["windows"], 3)
        self.assertEqual(res["window_starts"], [0, 16, 32])
        self.assertGreater(res["exact_utf8_bytes"], 0)
        self.assertGreater(res["exact_nats_per_byte"], 0.0)

        # Word-boundary & negation check for lexical fact probes
        self.assertTrue(anneal.match_fact_probe_lexical(" București, un oraș mare.", ["bucuresti"]))
        self.assertFalse(anneal.match_fact_probe_lexical(" subucuresti este alt cuvânt.", ["bucuresti"]))
        self.assertFalse(anneal.match_fact_probe_lexical(" nu este București, ci alt oraș.", ["bucuresti"]))
        self.assertFalse(anneal.match_fact_probe_lexical(" Prima propoziție. A doua menționează București.", ["bucuresti"]))
        _ = prepare  # ensure import stays exercised


if __name__ == "__main__":
    unittest.main()
