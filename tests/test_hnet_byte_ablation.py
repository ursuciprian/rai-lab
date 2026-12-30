#!/usr/bin/env python3
"""Unit tests for overnight/hnet_byte_ablation.py (analytical, corruption, causality, EMA, SVG)."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "overnight"))

from hnet_byte_ablation import (  # noqa: E402
    DIAGNOSTIC_RO_SENTENCES,
    HNetByteConfig,
    aggregate_hnet_results,
    analytical_hnet_flops_per_byte,
    analytical_hnet_kv_state_mb,
    analytical_hnet_param_count,
    audit_bpe_passage_alignment,
    build_hnet_byte_model,
    check_eval_byte_parity,
    compute_utf8_split_stats,
    corrupt_cedillas,
    corrupt_char_swaps,
    default_hnet_config,
    evaluate_passages_bpe_model,
    parallel_ema_scan,
    ratio_loss_analytical,
    render_hnet_bpb_robustness_svg,
    render_hnet_chunk_boundaries_svg,
    strip_ro_diacritics,
    verify_byte_causal_invariance,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestHNetAnalyticalAndPerturbations(unittest.TestCase):
    def test_cedilla_and_typo_corruptions_preserve_exact_utf8_byte_length(self) -> None:
        sample = (
            "Într-adevăr, constituționalității românești îi corespund obligații precise "
            "privind protecția datelor și responsabilitatea instituțiilor publice."
        )
        ced = corrupt_cedillas(sample)
        self.assertNotEqual(ced, sample)
        self.assertIn("ş", ced)
        self.assertIn("ţ", ced)
        self.assertEqual(len(ced.encode("utf-8")), len(sample.encode("utf-8")))

        typ = corrupt_char_swaps(sample, rate=0.5, seed=20270104)
        self.assertNotEqual(typ, sample)
        self.assertEqual(len(typ.encode("utf-8")), len(sample.encode("utf-8")))
        # Determinism check
        self.assertEqual(typ, corrupt_char_swaps(sample, rate=0.5, seed=20270104))

        pln = strip_ro_diacritics(sample)
        self.assertTrue(all(ord(ch) < 128 for ch in pln))

    def test_ratio_loss_attains_minimum_at_one_over_n(self) -> None:
        n = 6.0
        at_opt = ratio_loss_analytical(1.0 / n, 1.0 / n, n)
        self.assertAlmostEqual(at_opt, 1.0, places=9)
        for p in (0.05, 0.1, 0.25, 0.5, 0.9):
            self.assertGreater(ratio_loss_analytical(p, p, n), at_opt)

    def test_utf8_split_stats_detects_mid_codepoint_splits(self) -> None:
        raw = "școală".encode("utf-8")  # ș = c8 99, c, o, a, l, ă = c4 83 -> 8 bytes
        # Split cleanly at byte 0 and byte 2 ('c') -> 0 mid-UTF8 splits
        st_clean = compute_utf8_split_stats(raw, [1, 0, 1, 0, 0, 0, 0, 0])
        self.assertEqual(st_clean["mid_utf8_split_count"], 0)
        self.assertAlmostEqual(st_clean["bpic"], 4.0)
        # Split directly on continuation byte index 1 (0x99) and index 7 (0x83)
        st_bad = compute_utf8_split_stats(raw, [1, 1, 0, 0, 0, 0, 0, 1])
        self.assertEqual(st_bad["mid_utf8_split_count"], 2)
        self.assertAlmostEqual(st_bad["mid_utf8_split_pct"], 100.0)

    def test_analytical_counts_and_svg_renderers(self) -> None:
        cfg_dyn = default_hnet_config("dynamic")
        cfg_sp = default_hnet_config("space")
        self.assertGreater(analytical_hnet_param_count(cfg_dyn), analytical_hnet_param_count(cfg_sp))
        self.assertGreater(analytical_hnet_flops_per_byte(cfg_dyn, 5.65), 10.0)
        self.assertGreater(analytical_hnet_kv_state_mb(cfg_dyn, 46277, 16, 5.65), 100.0)

        fake_arms = [
            {
                "arm": "bpe64k_shortconv",
                "final_bpic": 5.65,
                "eval_200_passages": {
                    "clean": {"bpb": 1.01, "mid_utf8_split_pct": 0.0},
                    "plain": {"bpb": 1.42},
                    "cedilla": {"bpb": 1.25},
                    "typo": {"bpb": 1.38},
                },
            },
            {
                "arm": "hnet_dynamic",
                "final_bpic": 5.40,
                "eval_200_passages": {
                    "clean": {"bpb": 1.05, "mid_utf8_split_pct": 0.4, "bpic": 5.40},
                    "plain": {"bpb": 1.40},
                    "cedilla": {"bpb": 1.12},
                    "typo": {"bpb": 1.22},
                },
                "boundary_probes": [
                    {
                        "id": DIAGNOSTIC_RO_SENTENCES[0]["id"],
                        "label": DIAGNOSTIC_RO_SENTENCES[0]["label"],
                        "probs": [1.0, 0.1, 0.2, 0.9, 0.1, 0.8],
                        "boundaries": [1, 0, 0, 1, 0, 1],
                        "chunks": ["Înt", "r-", "a"],
                        "stats": {"bpic": 2.0, "mid_utf8_split_pct": 0.0},
                    }
                ],
            },
        ]
        s1 = render_hnet_bpb_robustness_svg(fake_arms)
        s2 = render_hnet_chunk_boundaries_svg(fake_arms[1], [fake_arms[1]])
        for svg in (s1, s2):
            self.assertIn("viewBox=", svg)
            self.assertIn("font-family=", svg)
            root = ET.fromstring(svg)
            self.assertTrue(root.tag.endswith("svg"))

    def test_bpe_passage_alignment_over_limit_and_windowed_eval(self) -> None:
        class _DummyEnc:
            def __init__(self, ids: list[int]) -> None:
                self.ids = ids

        class _ByteTok:
            """Deterministic 1-byte-per-token tokenizer with optional cedilla normalization."""

            def encode(self, text: str) -> _DummyEnc:
                norm = text.replace("ş", "ș").replace("ţ", "ț")
                return _DummyEnc(list(norm.encode("utf-8")))

            def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                return bytes(ids).decode("utf-8", errors="replace")

        short_text = "România este un stat membru UE."
        long_text = "Constituția României garantează drepturi fundamentale și protecția datelor. " * 3
        passages = [
            {
                "id": "p_short",
                "clean": short_text,
                "plain": strip_ro_diacritics(short_text),
                "cedilla": corrupt_cedillas(short_text),
                "typo": corrupt_char_swaps(short_text, rate=0.05, seed=1),
            },
            {
                "id": "p_long",
                "clean": long_text,
                "plain": strip_ro_diacritics(long_text),
                "cedilla": corrupt_cedillas(long_text),
                "typo": corrupt_char_swaps(long_text, rate=0.05, seed=2),
            },
        ]
        tok = _ByteTok()
        audit = audit_bpe_passage_alignment(passages, tok, max_seq=64)
        # p_long exceeds max_seq=64, triggering truncation detection in unwindowed mode.
        self.assertEqual(audit["clean"]["unwindowed_truncation_count"], 1)
        self.assertEqual(audit["clean"]["unwindowed_truncated_ids"], ["p_long"])
        self.assertGreater(audit["clean"]["unwindowed_truncation_bytes_dropped"], 0)
        self.assertEqual(audit["clean"]["windowed_evaluated_bytes"], audit["clean"]["source_total_bytes"])
        self.assertEqual(len(audit["clean"]["source_sha256"]), 64)
        # Normalization drift on cedilla condition is tracked separately from length truncation.
        self.assertEqual(audit["clean"]["norm_drift_count"], 0)
        self.assertEqual(audit["cedilla"]["norm_drift_count"], 1)
        self.assertEqual(audit["cedilla"]["norm_drift_ids"], ["p_long"])

        if HAS_TORCH:
            import torch

            class _UniformModel:
                class _Cfg:
                    seq_len = 64

                cfg = _Cfg()

                def eval(self) -> None:
                    pass

                def train(self) -> None:
                    pass

                def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, None, None]:
                    b, t = x.shape
                    return torch.zeros((b, t, 256), dtype=torch.float32), None, None

            ev = evaluate_passages_bpe_model(_UniformModel(), tok, passages, torch.device("cpu"))
            # Uniform distribution over 256 symbols => exact 8.0000 bpb on every byte, zero truncation.
            self.assertEqual(ev["clean"]["truncation_count"], 0)
            self.assertEqual(ev["clean"]["windowed_passage_ids"], ["p_long"])
            self.assertEqual(ev["clean"]["evaluated_total_bytes"], audit["clean"]["source_total_bytes"])
            self.assertAlmostEqual(ev["clean"]["bpb"], 8.0, places=3)

    def test_aggregate_two_seeds_and_refuses_exact_parity_on_byte_mismatch(self) -> None:
        base_probe = [
            {
                "id": "clitics",
                "label": "Clitics",
                "probs": [1.0, 0.2, 0.8],
                "boundaries": [1, 0, 1],
                "chunks": ["și", "-a"],
                "stats": {"bpic": 2.0, "mid_utf8_split_pct": 0.0},
            }
        ]
        bpe_run = {
            "arm": "bpe64k_shortconv",
            "tokenizer": "RO-native bpe-64k-ro70",
            "params": 124497152,
            "bytes_seen": 444000000,
            "seed": 42,
            "gpu": "RTX 5090",
            "final_val_bpb": 0.9963,
            "final_bpic": 3.63,
            "avg_bytes_per_sec": 600000.0,
            "flops_mflops_per_byte": 45.0,
            "kv_state_mb_8k_c16": 512.0,
            "eval_200_passages": {
                "clean": {"bpb": 0.9963, "nats_per_byte": 0.6906, "total_bytes": 390922},
                "plain": {"bpb": 1.4421, "nats_per_byte": 0.9996, "total_bytes": 376394},
                "cedilla": {"bpb": 0.9963, "nats_per_byte": 0.6906, "total_bytes": 390922},
                "typo": {"bpb": 1.1709, "nats_per_byte": 0.8116, "total_bytes": 390906},
            },
        }
        hnet_s42 = {
            "arm": "hnet_dynamic",
            "tokenizer": "none (raw UTF-8 bytes)",
            "params": 89600000,
            "bytes_seen": 444000000,
            "seed": 42,
            "gpu": "RTX 5090",
            "final_val_bpb": 1.1238,
            "final_bpic": 5.58,
            "avg_bytes_per_sec": 300000.0,
            "flops_mflops_per_byte": 52.0,
            "kv_state_mb_8k_c16": 380.0,
            "boundary_probes": base_probe,
            "eval_200_passages": {
                "clean": {"bpb": 1.1238, "nats_per_byte": 0.7790, "total_bytes": 391002, "bpic": 5.58, "mid_utf8_split_pct": 2.066},
                "plain": {"bpb": 1.5400, "nats_per_byte": 1.0674, "total_bytes": 376483, "bpic": 5.55, "mid_utf8_split_pct": 0.0},
                "cedilla": {"bpb": 1.3800, "nats_per_byte": 0.9565, "total_bytes": 391002, "bpic": 5.40, "mid_utf8_split_pct": 2.4},
                "typo": {"bpb": 1.2715, "nats_per_byte": 0.8813, "total_bytes": 391002, "bpic": 5.50, "mid_utf8_split_pct": 2.1},
            },
        }
        hnet_s43 = json.loads(json.dumps(hnet_s42))
        hnet_s43["seed"] = 43
        hnet_s43["final_val_bpb"] = 1.1898
        hnet_s43["eval_200_passages"]["clean"]["bpb"] = 1.1898
        hnet_s43["eval_200_passages"]["clean"]["mid_utf8_split_pct"] = 2.656
        hnet_s43["eval_200_passages"]["typo"]["bpb"] = 1.3375

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / "bpe64k_shortconv_s42_summary.json").write_text(json.dumps(bpe_run), encoding="utf-8")
            (td / "hnet_dynamic_s42_summary.json").write_text(json.dumps(hnet_s42), encoding="utf-8")
            (td / "hnet_dynamic_s43_summary.json").write_text(json.dumps(hnet_s43), encoding="utf-8")
            agg = aggregate_hnet_results(td)
            self.assertFalse(agg["exact_byte_match"])
            self.assertEqual(agg["parity"]["conditions"]["clean"]["delta_bytes"], 80)
            self.assertEqual(agg["parity"]["conditions"]["typo"]["delta_bytes"], 96)
            dyn = next(a for a in agg["arms"] if a["arm"] == "hnet_dynamic")
            # Simple arithmetic mean of 2.066 and 2.656 = 2.361
            self.assertAlmostEqual(dyn["eval_200_passages"]["clean"]["mid_utf8_split_pct"], 2.361, places=3)
            self.assertAlmostEqual(dyn["eval_200_passages"]["typo"]["bpb"], 1.3045, places=4)

            md = (td / "HNET_BYTE_ABLATION_REPORT.md").read_text(encoding="utf-8")
            svg = (td / "hnet_bpb_and_robustness_chart.svg").read_text(encoding="utf-8")
            self.assertIn("APPROXIMATE COMPARISON", md)
            self.assertIn("simple arithmetic mean across seeds", md)
            self.assertIn("2.361%", md)
            self.assertIn("unmeasured", md)
            self.assertNotIn("0.00% (BPE)", md)
            self.assertIn("seed=42", md)
            self.assertIn("1.3045", md)
            self.assertIn("1.1709", md)
            self.assertNotIn("exact same 200", md.lower())
            self.assertNotIn("Exact bpb", svg)
            self.assertIn("Approx.", svg)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in stdlib-only CI")
class TestHNetTorchMechanics(unittest.TestCase):
    def _small_cfg(self, mode: str) -> HNetByteConfig:
        return HNetByteConfig(
            chunk_mode=mode,
            vocab_size=256,
            seq_len_bytes=64,
            d_byte=32,
            n_enc_layer=2,
            n_dec_layer=2,
            ffn_byte=64,
            conv_kernel=4,
            d_main=48,
            n_main_layer=2,
            n_head=4,
            n_kv_head=2,
            ffn_main=96,
            target_ratio_n=6.0,
        )

    def test_exact_param_count_matches_analytical(self) -> None:
        for mode in ("dynamic", "space", "pool"):
            cfg = self._small_cfg(mode)
            m = build_hnet_byte_model(cfg)
            self.assertEqual(m.param_count(), analytical_hnet_param_count(cfg))

    def test_parallel_ema_scan_matches_sequential_forward_and_backward(self) -> None:
        import torch

        torch.manual_seed(7)
        b, m, d = 2, 19, 12
        z_seq = torch.randn(b, m, d, requires_grad=True)
        p_raw = torch.rand(b, m).clamp(0.1, 0.9)
        p_raw[:, 0] = 1.0
        p_seq = p_raw.clone().detach().requires_grad_(True)

        z_par = z_seq.clone().detach().requires_grad_(True)
        p_par = p_raw.clone().detach().requires_grad_(True)

        # Sequential reference Eq. (5)
        outs = [z_seq[:, 0]]
        for k in range(1, m):
            pk = p_seq[:, k].unsqueeze(-1)
            outs.append(pk * z_seq[:, k] + (1.0 - pk) * outs[-1])
        ref = torch.stack(outs, dim=1)
        got = parallel_ema_scan(z_par, p_par)

        self.assertLess(float((ref - got).abs().max().item()), 1e-5)

        w = torch.randn_like(ref)
        (ref * w).sum().backward()
        (got * w).sum().backward()
        self.assertLess(float((z_seq.grad - z_par.grad).abs().max().item()), 1e-5)
        self.assertLess(float((p_seq.grad[:, 1:] - p_par.grad[:, 1:]).abs().max().item()), 1e-5)

    def test_strict_byte_causal_invariance_all_modes(self) -> None:
        import torch

        for mode in ("dynamic", "space", "pool"):
            torch.manual_seed(123)
            cfg = self._small_cfg(mode)
            model = build_hnet_byte_model(cfg)
            diff = verify_byte_causal_invariance(model, seq_len=48, cut=21)
            self.assertLess(diff, 1e-4, f"Mode {mode} leaked future bytes: diff={diff}")

    def test_ratio_loss_gradient_pushes_prob_toward_target(self) -> None:
        import torch

        p = torch.full((4, 32), 0.55, requires_grad=True)
        b = (p >= 0.5).float().detach()
        n = 6.0
        f_t = b.mean()
        g_t = p.mean()
        r_loss = (n / (n - 1.0)) * ((n - 1.0) * f_t * g_t + (1.0 - f_t) * (1.0 - g_t))
        r_loss.backward()
        # Since F=1.0 > 1/6, gradient wrt p must be positive (so gradient descent reduces p toward 1/6)
        self.assertGreater(float(p.grad.mean().item()), 0.0)

    def test_aggregate_report_discloses_bpe_cedilla_norm_drift_despite_equal_bytes(self) -> None:
        src = REPO_ROOT / "results" / "hnet_exact_v2"
        if not src.is_dir():
            self.skipTest("hnet_exact_v2 JSONs not present")
        import shutil

        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "hnet_v2"
            shutil.copytree(src, dst)
            aggregate_hnet_results(dst)
            md = (dst / "HNET_BYTE_ABLATION_REPORT.md").read_text(encoding="utf-8")
            self.assertIn("norm_drift_count = 198/200", md)
            self.assertIn("does not demonstrate identity of the processed text", md)

    def test_hnet_safetensors_save_and_inspect_roundtrip(self) -> None:
        if importlib.util.find_spec("safetensors") is None:
            self.skipTest("safetensors not installed")
        import torch
        from safetensors.torch import load_file, save_file
        from hnet_byte_ablation import _save_model_safetensors, inspect_and_generate_hnet

        torch.manual_seed(7)
        cfg = self._small_cfg("dynamic")
        model = build_hnet_byte_model(cfg)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "toy_hnet_dynamic.safetensors"
            meta = _save_model_safetensors(model, ckpt)
            self.assertGreater(meta["size_bytes"], 0)
            # Simulate compiled `_orig_mod` key prefix in safetensors
            sd = load_file(str(ckpt), device="cpu")
            wrapped = {k.replace("main_blocks.", "main_blocks._orig_mod.", 1): v for k, v in sd.items()}
            ckpt_wrapped = Path(td) / "toy_hnet_wrapped.safetensors"
            save_file(wrapped, str(ckpt_wrapped))

            out = inspect_and_generate_hnet(
                ckpt_path=ckpt_wrapped,
                chunk_mode="dynamic",
                prompt="România și școala",
                max_new_bytes=8,
                temperature=0.0,
                device="cpu",
                cfg=cfg,
            )
            self.assertEqual(out["chunk_mode"], "dynamic")
            self.assertEqual(out["generated_bytes"], 8)
            self.assertGreater(len(out["chunks"]), 0)
            self.assertIn("bpic", out["stats"])


if __name__ == "__main__":
    unittest.main()
