#!/usr/bin/env python3
"""Unit tests for overnight/hnet_byte_ablation.py (analytical, corruption, causality, EMA, SVG)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "overnight"))

from hnet_byte_ablation import (  # noqa: E402
    DIAGNOSTIC_RO_SENTENCES,
    HNetByteConfig,
    analytical_hnet_flops_per_byte,
    analytical_hnet_kv_state_mb,
    analytical_hnet_param_count,
    build_hnet_byte_model,
    compute_utf8_split_stats,
    corrupt_cedillas,
    corrupt_char_swaps,
    default_hnet_config,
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


if __name__ == "__main__":
    unittest.main()
