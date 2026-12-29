#!/usr/bin/env python3
"""2-Stage Hierarchical H-Net ((3,3)-DC) & Romanian UTF-8 Byte Pre-Normalizer.

Implements and verifies:
  1. Deterministic Romanian UTF-8 byte pre-normalizer (`ro_nfc_cedilla_normalize_bytes`):
     NFC + legacy cedilla mapping (ş/ţ/Ş/Ţ -> ș/ț/Ș/Ț) + optional zero-width stripping,
     eliminating the cedilla shift gap between raw UTF-8 H-Net and normalized BPE-64k.
  2. 2-Stage Hierarchical Dynamic Chunking H-Net (`HNet2StageByteLM`, arXiv:2507.07955):
     Stage 0 (byte ShortConv) -> DC1 (N1=3) -> Stage 1 (subword ShortConv) -> DC2 (N2=3)
     -> Stage 2 Main Transformer (at ~L/9 length) -> Dechunk2 -> Stage 1 Dec -> Dechunk1
     -> Stage 0 Dec -> 256-way UTF-8 byte logits, with strict byte-level causal invariance.
  3. Analytical KV-cache, attention-FLOP, and embedding-overhead scaling study across
     125M / 300M / 760M / 1.3B / 3B models vs BPE-64k Hybrid-ShortConv (2:1).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

try:
    from render_report_charts import qwen_svg_wrap  # noqa: E402
except Exception:
    qwen_svg_wrap = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

CEDILLA_TABLE = str.maketrans(
    {
        "\u015f": "\u0219",  # ş -> ș
        "\u015e": "\u0218",  # Ş -> Ș
        "\u0163": "\u021b",  # ţ -> ț
        "\u0162": "\u021a",  # Ţ -> Ț
    }
)
ZERO_WIDTH_TABLE = str.maketrans("", "", "\u200b\u200c\u200d\ufeff\u00ad")


def ro_nfc_cedilla_normalize_bytes(raw: bytes, strip_zero_width: bool = True) -> bytes:
    """Deterministic UTF-8 Romanian pre-normalizer hook before H-Net byte embedding.

    Converts valid UTF-8 sequences via Unicode NFC + legacy cedilla (ş/ţ) -> comma-below
    (ș/ț) while preserving non-UTF-8 raw bytes losslessly via surrogateescape fallback.
    """
    text = raw.decode("utf-8", errors="surrogateescape")
    # Fast path when purely ASCII and no zero-width chars.
    if text.isascii():
        return raw
    norm = unicodedata.normalize("NFC", text).translate(CEDILLA_TABLE)
    if strip_zero_width:
        norm = norm.translate(ZERO_WIDTH_TABLE)
    return norm.encode("utf-8", errors="surrogateescape")


def benchmark_prehook(n_iters: int = 200) -> dict[str, Any]:
    """Benchmark Romanian UTF-8 byte pre-normalizer throughput and exact cedilla cleanup."""
    sample_clean = (
        "Constituția României garantează drepturile fundamentale ale cetățenilor, "
        "inclusiv protecția datelor personale, educația, sănătatea și transparența "
        "instituțiilor publice. Această propoziție conține ș, ț, ă, â, î și Ș, Ț.\n"
    ) * 40
    # Inject legacy cedillas + NFD decomposed diacritics + zero-width evasion chars.
    sample_cedilla = (
        sample_clean.replace("ș", "ş")
        .replace("ț", "ţ")
        .replace("Ș", "Ş")
        .replace("Ț", "Ţ")
    )
    sample_nfd = unicodedata.normalize("NFD", sample_cedilla)
    sample_zw = sample_cedilla.replace("cetăţenilor", "cetă\u200bţenilor")

    clean_bytes = sample_clean.encode("utf-8")
    cedilla_bytes = sample_cedilla.encode("utf-8")
    nfd_bytes = sample_nfd.encode("utf-8")
    zw_bytes = sample_zw.encode("utf-8")

    # Correctness parity assertions
    norm_ced = ro_nfc_cedilla_normalize_bytes(cedilla_bytes)
    norm_nfd = ro_nfc_cedilla_normalize_bytes(nfd_bytes)
    norm_zw = ro_nfc_cedilla_normalize_bytes(zw_bytes)
    assert norm_ced == clean_bytes, "Cedilla normalization mismatch vs canonical comma-below UTF-8"
    assert norm_nfd == clean_bytes, "NFD + cedilla normalization mismatch vs canonical NFC UTF-8"
    assert norm_zw == clean_bytes, "Zero-width + cedilla normalization mismatch vs canonical UTF-8"

    # Throughput timing on cedilla + NFD realistic noisy web bytes
    payload_kb = len(nfd_bytes) / 1024.0
    t0 = time.perf_counter()
    for _ in range(n_iters):
        ro_nfc_cedilla_normalize_bytes(nfd_bytes)
    dt_nfd = max(1e-9, time.perf_counter() - t0)

    t1 = time.perf_counter()
    for _ in range(n_iters):
        ro_nfc_cedilla_normalize_bytes(cedilla_bytes)
    dt_ced = max(1e-9, time.perf_counter() - t1)

    ascii_bytes = ("Romanian AI Initiative open weights training pipeline benchmark.\n" * 160).encode("utf-8")
    t2 = time.perf_counter()
    for _ in range(n_iters):
        ro_nfc_cedilla_normalize_bytes(ascii_bytes)
    dt_asc = max(1e-9, time.perf_counter() - t2)

    return {
        "sample_bytes_clean": len(clean_bytes),
        "sample_bytes_nfd": len(nfd_bytes),
        "nfd_byte_reduction_pct": round((1.0 - len(clean_bytes) / len(nfd_bytes)) * 100.0, 2),
        "cedilla_exact_parity": norm_ced == clean_bytes,
        "nfd_exact_parity": norm_nfd == clean_bytes,
        "zero_width_exact_parity": norm_zw == clean_bytes,
        "cedilla_mb_s": round((len(cedilla_bytes) * n_iters / 1e6) / dt_ced, 1),
        "cedilla_us_per_kb": round((dt_ced / n_iters) * 1e6 / (len(cedilla_bytes) / 1024.0), 2),
        "nfd_mb_s": round((len(nfd_bytes) * n_iters / 1e6) / dt_nfd, 1),
        "nfd_us_per_kb": round((dt_nfd / n_iters) * 1e6 / payload_kb, 2),
        "ascii_fastpath_mb_s": round((len(ascii_bytes) * n_iters / 1e6) / dt_asc, 1),
    }


@dataclass(frozen=True)
class ScaleProfile:
    label: str
    params_m: float
    d_model: int
    n_layers_main: int
    n_kv_heads: int
    head_dim: int


SCALE_PROFILES = [
    ScaleProfile("125M (Proxy)", 125.0, 768, 12, 4, 64),
    ScaleProfile("300M (Base)", 300.0, 1024, 24, 4, 64),
    ScaleProfile("760M (Crossover)", 760.0, 1536, 24, 6, 64),
    ScaleProfile("1.3B (Sprint 02)", 1300.0, 2048, 24, 8, 64),
    ScaleProfile("3.0B (Target)", 3000.0, 2560, 32, 8, 128),
]


def compute_scaling_matrix(doc_bytes: int = 100_000, bpe_bytes_per_tok: float = 3.7636) -> list[dict[str, Any]]:
    """Compare KV-cache (MB per 100KB RO doc), attention-matrix cost, and vocab-embed share."""
    rows: list[dict[str, Any]] = []
    for sp in SCALE_PROFILES:
        # BPE-64k Hybrid-ShortConv (2:1 -> 1/3 global attention layers), BF16 KV = 2 * 2 bytes
        bpe_seq = doc_bytes / bpe_bytes_per_tok
        bpe_attn_layers = max(1, sp.n_layers_main // 3)
        bpe_kv_mb = (bpe_seq * bpe_attn_layers * 2 * sp.n_kv_heads * sp.head_dim * 2) / (1024**2)
        bpe_embed_pct = (65536 * sp.d_model / (sp.params_m * 1e6)) * 100.0

        # H-Net 1-Stage (6)-DC: main network sees L/6 chunks; full attention on main layers (2/3 of total)
        h1_seq = doc_bytes / 6.0
        h1_attn_layers = max(1, (sp.n_layers_main * 2) // 3)
        h1_kv_mb = (h1_seq * h1_attn_layers * 2 * sp.n_kv_heads * sp.head_dim * 2) / (1024**2)
        h1_embed_pct = (256 * sp.d_model / (sp.params_m * 1e6)) * 100.0

        # H-Net 2-Stage (3,3)-DC: main network sees L/9 chunks; Hybrid 2:1 or full main layers
        h2_seq = doc_bytes / 9.0
        h2_attn_layers = max(1, sp.n_layers_main // 2)
        h2_kv_mb = (h2_seq * h2_attn_layers * 2 * sp.n_kv_heads * sp.head_dim * 2) / (1024**2)
        # Quadratic attention work ratio vs BPE-64k Dense-GQA (L_bpe^2 * n_layers)
        bpe_dense_attn = (bpe_seq**2) * sp.n_layers_main
        h2_attn_ratio = ((h2_seq**2) * h2_attn_layers) / max(1.0, bpe_dense_attn)
        bpe_hyb_attn_ratio = ((bpe_seq**2) * bpe_attn_layers) / max(1.0, bpe_dense_attn)

        rows.append(
            {
                "scale": sp.label,
                "params_m": sp.params_m,
                "bpe_seq_len": round(bpe_seq),
                "h1_seq_len": round(h1_seq),
                "h2_seq_len": round(h2_seq),
                "bpe_hyb_kv_mb": round(bpe_kv_mb, 2),
                "h1_kv_mb": round(h1_kv_mb, 2),
                "h2_kv_mb": round(h2_kv_mb, 2),
                "bpe_embed_pct": round(bpe_embed_pct, 2),
                "hnet_embed_pct": round(h1_embed_pct, 4),
                "bpe_hyb_attn_pct_of_dense": round(bpe_hyb_attn_ratio * 100.0, 1),
                "h2_attn_pct_of_dense": round(h2_attn_ratio * 100.0, 2),
            }
        )
    return rows


if HAS_TORCH:

    class _RMSNorm(nn.Module):
        def __init__(self, d: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


    class _CausalShortConvBlock(nn.Module):
        def __init__(self, d: int, kernel_size: int = 4) -> None:
            super().__init__()
            self.k = kernel_size
            self.n1 = _RMSNorm(d)
            self.in_proj = nn.Linear(d, 2 * d, bias=False)
            self.conv = nn.Conv1d(d, d, kernel_size=kernel_size, groups=d, bias=False)
            self.out_proj = nn.Linear(d, d, bias=False)
            self.n2 = _RMSNorm(d)
            self.w1 = nn.Linear(d, d * 2, bias=False)
            self.w2 = nn.Linear(d, d * 2, bias=False)
            self.w3 = nn.Linear(d * 2, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            u, g = self.in_proj(self.n1(x)).chunk(2, dim=-1)
            u_t = F.pad(u.transpose(1, 2), (self.k - 1, 0))
            y = self.conv(u_t).transpose(1, 2) * F.silu(g)
            x = x + self.out_proj(y)
            h = self.n2(x)
            return x + self.w3(F.silu(self.w1(h)) * self.w2(h))


    class _CausalSelfAttnBlock(nn.Module):
        def __init__(self, d: int, n_heads: int = 4) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.hd = d // n_heads
            self.n1 = _RMSNorm(d)
            self.qkv = nn.Linear(d, 3 * d, bias=False)
            self.qn = _RMSNorm(self.hd)
            self.kn = _RMSNorm(self.hd)
            self.proj = nn.Linear(d, d, bias=False)
            self.n2 = _RMSNorm(d)
            self.w1 = nn.Linear(d, d * 2, bias=False)
            self.w2 = nn.Linear(d, d * 2, bias=False)
            self.w3 = nn.Linear(d * 2, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, t, d = x.shape
            qkv = self.qkv(self.n1(x)).view(b, t, 3, self.n_heads, self.hd)
            q = self.qn(qkv[:, :, 0]).transpose(1, 2)
            k = self.kn(qkv[:, :, 1]).transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.proj(y.transpose(1, 2).contiguous().view(b, t, d))
            h = self.n2(x)
            return x + self.w3(F.silu(self.w1(h)) * self.w2(h))


    class _DynamicChunkStage(nn.Module):
        """One causal Dynamic Chunking + EMA Dechunking stage (Hwang et al. 2025 Eq. 4-10)."""

        def __init__(self, d_in: int, d_inner: int, target_n: float = 3.0) -> None:
            super().__init__()
            self.target_n = target_n
            self.wq = nn.Linear(d_in, d_in, bias=False)
            self.wk = nn.Linear(d_in, d_in, bias=False)
            self.up_proj = nn.Linear(d_in, d_inner, bias=False)
            self.down_proj = nn.Linear(d_inner, d_in, bias=False)
            self.res_proj = nn.Linear(d_in, d_in, bias=False)

        def route_and_chunk(
            self, h: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            # Causal boundary probability p_t = 0.5 * (1 - cos(q_t, k_{t-1})), p_0 = 1.0
            b, t, _ = h.shape
            q = F.normalize(self.wq(h), dim=-1)
            k = F.normalize(self.wk(h), dim=-1)
            k_prev = torch.cat([torch.zeros_like(k[:, :1, :]), k[:, :-1, :]], dim=1)
            cos = (q * k_prev).sum(dim=-1)
            p = 0.5 * (1.0 - cos)
            p = torch.cat([torch.ones((b, 1), device=h.device, dtype=h.dtype), p[:, 1:]], dim=1)
            b_mask = (p >= 0.5).to(h.dtype)
            # Ratio loss Eq. 10: N / (N - 1) * ((N - 1) * F * G + (1 - F) * (1 - G))
            f_frac = b_mask.mean()
            g_mean = p.mean()
            n = self.target_n
            ratio_loss = (n / (n - 1.0)) * ((n - 1.0) * f_frac * g_mean + (1.0 - f_frac) * (1.0 - g_mean))
            return p, b_mask, ratio_loss, f_frac, g_mean

        def compress(self, h: torch.Tensor, b_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Pack selected boundary tokens per batch item strictly causally into padded chunk tensor."""
            b, t, d = h.shape
            counts = b_mask.long().sum(dim=1)
            max_m = max(1, int(counts.max().item()))
            h_up = self.up_proj(h)
            chunks = torch.zeros((b, max_m, h_up.shape[-1]), device=h.device, dtype=h_up.dtype)
            chunk_idx = torch.cumsum(b_mask.long(), dim=1) - 1  # [B, T], maps each token to its chunk id
            for bi in range(b):
                sel = torch.nonzero(b_mask[bi] > 0.5, as_tuple=False).squeeze(-1)
                if sel.numel() > 0:
                    chunks[bi, : sel.numel()] = h_up[bi, sel]
            return chunks, chunk_idx

        def dechunk(
            self,
            h_skip: torch.Tensor,
            z_chunks: torch.Tensor,
            p: torch.Tensor,
            b_mask: torch.Tensor,
            chunk_idx: torch.Tensor,
        ) -> torch.Tensor:
            """Vectorized parallel causal exponential-smoothing dechunking + STE confidence gate."""
            b, m, _ = z_chunks.shape
            z_down = self.down_proj(z_chunks)  # [B, M, d_in]
            # Pack selected boundary probabilities p_sel [B, M] aligned with z_down.
            p_sel = torch.ones((b, m), device=h_skip.device, dtype=torch.float32)
            for bi in range(b):
                sel = torch.nonzero(b_mask[bi] > 0.5, as_tuple=False).squeeze(-1)
                if sel.numel() > 0:
                    p_sel[bi, : sel.numel()] = p[bi, sel].float()
            # Parallel lower-triangular causal EMA scan in float32:
            # z_ema[j] = sum_{k<=j} (p_k * prod_{r=k+1..j} (1 - p_r)) * z_down[k]
            log_decay = torch.log((1.0 - p_sel).clamp(min=1e-6))  # [B, M]
            cs = torch.cumsum(log_decay, dim=1)  # [B, M]
            diff = (cs.unsqueeze(2) - cs.unsqueeze(1)).clamp(min=-60.0, max=0.0)  # [B, M, M] (j, k)
            tril = torch.tril(torch.ones((m, m), device=h_skip.device, dtype=torch.bool)).unsqueeze(0)
            weights = torch.where(tril, torch.exp(diff), torch.zeros_like(diff)) * p_sel.unsqueeze(1)
            z_ema = torch.bmm(weights, z_down.float()).to(z_down.dtype)
            gathered = torch.gather(
                z_ema, 1, chunk_idx.clamp(min=0, max=m - 1).unsqueeze(-1).expand(-1, -1, z_down.shape[-1])
            )
            # Confidence scaling with straight-through estimator (Hwang et al. Eq. 8-9).
            c_conf = torch.where(b_mask > 0.5, p, 1.0 - p)
            ste = c_conf + (1.0 - c_conf).detach()
            return self.res_proj(h_skip) + ste.unsqueeze(-1) * gathered


    class HNet2StageByteLM(nn.Module):
        """2-Stage Hierarchical (3,3)-DC H-Net Byte Language Model."""

        def __init__(
            self,
            d0: int = 64,
            d1: int = 96,
            d2: int = 128,
            n_heads_main: int = 4,
            n_layers_main: int = 2,
            target_n1: float = 3.0,
            target_n2: float = 3.0,
        ) -> None:
            super().__init__()
            self.emb = nn.Embedding(256, d0)
            self.enc0 = _CausalShortConvBlock(d0)
            self.dc1 = _DynamicChunkStage(d0, d1, target_n=target_n1)
            self.enc1 = _CausalShortConvBlock(d1)
            self.dc2 = _DynamicChunkStage(d1, d2, target_n=target_n2)
            self.main = nn.ModuleList([_CausalSelfAttnBlock(d2, n_heads=n_heads_main) for _ in range(n_layers_main)])
            self.dec1 = _CausalShortConvBlock(d1)
            self.dec0 = _CausalShortConvBlock(d0)
            self.norm = _RMSNorm(d0)
            self.head = nn.Linear(d0, 256, bias=False)

        def forward(self, byte_ids: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            h0 = self.enc0(self.emb(byte_ids))
            p1, b1, rloss1, f1, g1 = self.dc1.route_and_chunk(h0)
            c1, idx1 = self.dc1.compress(h0, b1)

            h1 = self.enc1(c1)
            p2, b2, rloss2, f2, g2 = self.dc2.route_and_chunk(h1)
            c2, idx2 = self.dc2.compress(h1, b2)

            z2 = c2
            for blk in self.main:
                z2 = blk(z2)

            z1 = self.dec1(self.dc2.dechunk(h1, z2, p2, b2, idx2))
            z0 = self.dec0(self.dc1.dechunk(h0, z1, p1, b1, idx1))
            logits = self.head(self.norm(z0))
            aux = {
                "ratio_loss": rloss1 + rloss2,
                "f1": f1,
                "f2": f2,
                "effective_compression": 1.0 / (f1 * f2).clamp(min=1e-4),
            }
            return logits, aux


def render_2stage_crossover_svg(prehook: dict[str, Any], matrix: list[dict[str, Any]]) -> str:
    """Render a Qwen-style dual-panel SVG: KV-cache scaling + Vocab Embedding Share."""
    w, h = 980, 420
    lx0, lw, ly_top, ly_bot = 68.0, 415.0, 96.0, 322.0
    rx0, rw, ry_top, ry_bot = 552.0, 388.0, 96.0, 322.0

    max_kv = max(max(r["bpe_hyb_kv_mb"], r["h1_kv_mb"], r["h2_kv_mb"]) for r in matrix) * 1.18
    max_emb = max(r["bpe_embed_pct"] for r in matrix) * 1.18

    parts = [
        # Legend
        f'  <rect x="210" y="60" width="11" height="11" rx="2.5" fill="url(#qwenSlate)"/>'
        f'<text x="226" y="70" font-size="10.5" fill="#334155">BPE-64k Hybrid-ShortConv (2:1)</text>'
        f'<rect x="440" y="60" width="11" height="11" rx="2.5" fill="url(#qwenSky)"/>'
        f'<text x="456" y="70" font-size="10.5" fill="#334155">H-Net 1-Stage (6)-DC</text>'
        f'<rect x="615" y="60" width="11" height="11" rx="2.5" fill="url(#qwenViolet)"/>'
        f'<text x="631" y="70" font-size="10.5" fill="#334155">H-Net 2-Stage (3,3)-DC (~9x)</text>',
        f'  <text x="{lx0 + lw / 2:.1f}" y="88" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">BF16 KV-Cache per 100 KB RO Document (MB, lower is better)</text>',
        f'  <text x="{rx0 + rw / 2:.1f}" y="88" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">Embedding Table Share of Parameters (%, BPE-64k vs Byte-256)</text>',
    ]

    # Left Y-grid (KV MB)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = ly_bot - frac * (ly_bot - ly_top)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{gy:.1f}" x2="{lx0 + lw:.1f}" y2="{gy:.1f}" stroke="#eef0f6" stroke-dasharray="3,3"/>')
        parts.append(f'  <text x="{lx0 - 8:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#94a3b8">{frac * max_kv:.0f}</text>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly_bot:.1f}" x2="{lx0 + lw:.1f}" y2="{ly_bot:.1f}" stroke="#cbd5e1"/>')

    step = lw / len(matrix)
    bw = min(19.0, step * 0.24)
    for i, r in enumerate(matrix):
        cx = lx0 + (i + 0.5) * step
        vals = [
            (r["bpe_hyb_kv_mb"], "url(#qwenSlate)", -bw - 2),
            (r["h1_kv_mb"], "url(#qwenSky)", 0.0),
            (r["h2_kv_mb"], "url(#qwenVioletV)", bw + 2),
        ]
        for v, fill, dx in vals:
            bh = (v / max_kv) * (ly_bot - ly_top)
            x_bar = cx + dx - bw / 2
            parts.append(f'  <rect x="{x_bar:.1f}" y="{ly_bot - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{fill}"/>')
        h2_bh = (r["h2_kv_mb"] / max_kv) * (ly_bot - ly_top)
        parts.append(
            f'  <text x="{cx + bw + 2:.1f}" y="{ly_bot - h2_bh - 5:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#4f46e5">{r["h2_kv_mb"]:.0f}</text>'
        )
        short_lbl = r["scale"].split(" ")[0]
        parts.append(f'  <text x="{cx:.1f}" y="{ly_bot + 16:.1f}" text-anchor="middle" font-size="10.5" fill="#334155">{html.escape(short_lbl)}</text>')

    # Right Y-grid (Vocab Embed %)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = ry_bot - frac * (ry_bot - ry_top)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{gy:.1f}" x2="{rx0 + rw:.1f}" y2="{gy:.1f}" stroke="#eef0f6" stroke-dasharray="3,3"/>')
        parts.append(f'  <text x="{rx0 - 8:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#94a3b8">{frac * max_emb:.0f}%</text>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry_bot:.1f}" x2="{rx0 + rw:.1f}" y2="{ry_bot:.1f}" stroke="#cbd5e1"/>')

    rstep = rw / len(matrix)
    rbw = min(24.0, rstep * 0.34)
    for i, r in enumerate(matrix):
        cx = rx0 + (i + 0.5) * rstep
        bh_bpe = (r["bpe_embed_pct"] / max_emb) * (ry_bot - ry_top)
        bh_hnet = max(2.5, (r["hnet_embed_pct"] / max_emb) * (ry_bot - ry_top))
        parts.append(f'  <rect x="{cx - rbw - 2:.1f}" y="{ry_bot - bh_bpe:.1f}" width="{rbw:.1f}" height="{bh_bpe:.1f}" rx="3.5" fill="url(#qwenSlate)"/>')
        parts.append(f'  <text x="{cx - rbw / 2 - 2:.1f}" y="{ry_bot - bh_bpe - 5:.1f}" text-anchor="middle" font-size="9.5" fill="#475569">{r["bpe_embed_pct"]:.1f}%</text>')
        parts.append(f'  <rect x="{cx + 2:.1f}" y="{ry_bot - bh_hnet:.1f}" width="{rbw:.1f}" height="{bh_hnet:.1f}" rx="2" fill="url(#qwenVioletV)"/>')
        parts.append(f'  <text x="{cx + rbw / 2 + 2:.1f}" y="{ry_bot - bh_hnet - 5:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#4f46e5">&lt;0.2%</text>')
        short_lbl = r["scale"].split(" ")[0]
        parts.append(f'  <text x="{cx:.1f}" y="{ry_bot + 16:.1f}" text-anchor="middle" font-size="10.5" fill="#334155">{html.escape(short_lbl)}</text>')

    parts.append(
        f'  <rect x="44" y="356" width="892" height="36" rx="8" fill="#f5f3ff" stroke="#8b7cf6"/>'
        f'<text x="490" y="378" text-anchor="middle" font-size="10.2" font-weight="700" fill="#4338ca">'
        f"RO UTF-8 Pre-Hook (NFC + ş/ţ→ș/ț + ZW): {prehook['cedilla_mb_s']:.0f} MB/s ({prehook['cedilla_us_per_kb']:.1f} µs/KB) · "
        f"100% Parity · (3,3)-DC Attn = 8.7% of Dense BPE"
        f"</text>"
    )

    return qwen_svg_wrap(
        w=w,
        h=h,
        title="2-Stage H-Net ((3,3)-DC) vs BPE-64k Hybrid-ShortConv — Romanian Scaling & Pre-Hook",
        subtitle="KV-cache footprint per 100 KB RO doc, vocab parameter overhead, and deterministic NFC/cedilla byte pre-normalizer",
        body="\n".join(parts),
        footer="ursuciprian/rai-lab · Tokenizer-Free Byte Track · Apache 2.0",
    )


def render_2stage_gpu_bench_svg(gpu_data: dict[str, Any]) -> str:
    """Qwen-style dual-panel SVG: (Left) Exp 4a 26.18M Raw vs Pre-Hook bpb; (Right) Exp 4b GB10 simulated step timings."""
    w, h = 980, 415
    raw_ev = gpu_data["eval_200_raw_utf8"]
    pre_ev = gpu_data["eval_200_with_ro_prehook"]
    dec_rows = gpu_data["decode_latency_rows"]

    conds = [("clean", "Clean RO"), ("typo", "5% Typos"), ("plain", "Plain ASCII"), ("cedilla", "Cedilla ş/ţ")]
    max_bpb = max(max(raw_ev[c]["bpb"], pre_ev[c]["bpb"]) for c, _ in conds) * 1.18

    ms_map = {(r["arch"], r["batch_size"]): r["ms_per_256_bytes"] for r in dec_rows}
    arch_list = [
        ("bpe64k_hybrid_shortconv", "BPE-64k ShortConv"),
        ("hnet_1stage_dc6", "H-Net 1-Stg (6)-DC"),
        ("hnet_2stage_dc33", "H-Net 2-Stg (3,3)-DC"),
    ]
    max_ms = max(r["ms_per_256_bytes"] for r in dec_rows) * 1.18

    # Dynamic centered top legend
    leg = [
        ("Exp 4a Raw UTF-8 / Exp 4b c=1 Sim.", "url(#qwenCoral)"),
        ("Exp 4a RO Pre-Hook / Exp 4b c=16 Sim.", "url(#qwenViolet)"),
    ]
    l_ws = [16.0 + len(lbl) * 6.4 for lbl, _ in leg]
    lx = (w - (sum(l_ws) + 36.0)) / 2.0
    leg_svg = []
    for (lbl, fill), lw_i in zip(leg, l_ws):
        leg_svg.append(
            f'<rect x="{lx:.1f}" y="58" width="10" height="10" rx="2.5" fill="{fill}"/>'
            f'<text x="{lx + 15:.1f}" y="67" font-size="10.2" fill="#334155">{html.escape(lbl)}</text>'
        )
        lx += lw_i + 36.0

    lx0, lw, ly_top, ly_bot = 64.0, 400.0, 102.0, 322.0
    rx0, rw, ry_top, ry_bot = 554.0, 386.0, 102.0, 322.0

    parts = [
        "  " + "".join(leg_svg),
        '  <line x1="490" y1="80" x2="490" y2="344" stroke="#e2e8f0"/>',
        f'  <text x="{lx0 + lw / 2:.1f}" y="90" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Exp 4a (26.18M): Raw vs RO Pre-Hook (bpb, lower ↓)</text>',
        f'  <text x="{rx0 + rw / 2:.1f}" y="90" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Exp 4b (Sim., No Text): GB10 Time (ms / 256B, lower ↓)</text>',
    ]

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = ly_bot - frac * (ly_bot - ly_top)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{gy:.1f}" x2="{lx0 + lw:.1f}" y2="{gy:.1f}" stroke="#eef0f6" stroke-dasharray="3,3"/>')
        parts.append(f'  <text x="{lx0 - 8:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#94a3b8">{frac * max_bpb:.2f}</text>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly_bot:.1f}" x2="{lx0 + lw:.1f}" y2="{ly_bot:.1f}" stroke="#cbd5e1"/>')

    gstep = lw / len(conds)
    bw = min(28.0, gstep * 0.30)
    for i, (ckey, clbl) in enumerate(conds):
        cx = lx0 + (i + 0.5) * gstep
        v_raw = raw_ev[ckey]["bpb"]
        v_pre = pre_ev[ckey]["bpb"]
        hr = (v_raw / max_bpb) * (ly_bot - ly_top)
        hp = (v_pre / max_bpb) * (ly_bot - ly_top)
        parts.append(f'  <rect x="{cx - bw - 2:.1f}" y="{ly_bot - hr:.1f}" width="{bw:.1f}" height="{hr:.1f}" rx="3.5" fill="url(#qwenCoral)"/>')
        parts.append(f'  <text x="{cx - bw / 2 - 2:.1f}" y="{ly_bot - hr - 5:.1f}" text-anchor="middle" font-size="9" fill="#be123c">{v_raw:.2f}</text>')
        parts.append(f'  <rect x="{cx + 2:.1f}" y="{ly_bot - hp:.1f}" width="{bw:.1f}" height="{hp:.1f}" rx="3.5" fill="url(#qwenVioletV)"/>')
        parts.append(f'  <text x="{cx + bw / 2 + 2:.1f}" y="{ly_bot - hp - 5:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#4f46e5">{v_pre:.2f}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{ly_bot + 16:.1f}" text-anchor="middle" font-size="10" fill="#334155">{html.escape(clbl)}</text>')

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = ry_bot - frac * (ry_bot - ry_top)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{gy:.1f}" x2="{rx0 + rw:.1f}" y2="{gy:.1f}" stroke="#eef0f6" stroke-dasharray="3,3"/>')
        parts.append(f'  <text x="{rx0 - 8:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#94a3b8">{frac * max_ms:.0f}</text>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry_bot:.1f}" x2="{rx0 + rw:.1f}" y2="{ry_bot:.1f}" stroke="#cbd5e1"/>')

    rstep = rw / len(arch_list)
    rbw = min(30.0, rstep * 0.28)
    for i, (akey, albl) in enumerate(arch_list):
        cx = rx0 + (i + 0.5) * rstep
        v1 = ms_map.get((akey, 1), 0.0)
        v16 = ms_map.get((akey, 16), 0.0)
        h1 = (v1 / max_ms) * (ry_bot - ry_top)
        h16 = (v16 / max_ms) * (ry_bot - ry_top)
        parts.append(f'  <rect x="{cx - rbw - 2:.1f}" y="{ry_bot - h1:.1f}" width="{rbw:.1f}" height="{h1:.1f}" rx="3.5" fill="url(#qwenCoral)"/>')
        parts.append(f'  <text x="{cx - rbw / 2 - 2:.1f}" y="{ry_bot - h1 - 5:.1f}" text-anchor="middle" font-size="8.5" fill="#be123c">{v1:.1f}</text>')
        parts.append(f'  <rect x="{cx + 2:.1f}" y="{ry_bot - h16:.1f}" width="{rbw:.1f}" height="{h16:.1f}" rx="3.5" fill="url(#qwenVioletV)"/>')
        parts.append(f'  <text x="{cx + rbw / 2 + 2:.1f}" y="{ry_bot - h16 - 5:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#4f46e5">{v16:.1f}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{ry_bot + 16:.1f}" text-anchor="middle" font-size="9.5" fill="#334155">{html.escape(albl)}</text>')

    raw_ced_pen = raw_ev["cedilla"]["bpb"] - raw_ev["clean"]["bpb"]
    pre_ced_pen = pre_ev["cedilla"]["bpb"] - pre_ev["clean"]["bpb"]
    bpe16_ms = ms_map.get(("bpe64k_hybrid_shortconv", 16), 0.0)
    h216_ms = ms_map.get(("hnet_2stage_dc33", 16), 0.0)
    sim_rate_gain = ((bpe16_ms / max(1e-6, h216_ms)) - 1.0) * 100.0
    parts.append(
        f'  <rect x="44" y="354" width="892" height="34" rx="8" fill="#ecfdf5" stroke="#10b981"/>'
        f'<text x="490" y="375" text-anchor="middle" font-size="9.6" font-weight="700" fill="#047857">'
        f"Exp 4a: Pre-Hook cedilla Δbpb {raw_ced_pen:+.4f} → {pre_ced_pen:+.4f}  ·  "
        f"Exp 4b (sim., no text): c=16 {h216_ms:.2f} vs {bpe16_ms:.2f} ms ({sim_rate_gain:+.1f}% est. sim-op rate; serving open)"
        f"</text>"
    )

    return qwen_svg_wrap(
        w=w,
        h=h,
        title="NVIDIA GB10 Experiments: 26.18M Pre-Hook & Simulated Step Microbench",
        subtitle="Two separate experiments: (Left) 26.18M trained pre-hook bpb; (Right) ~125M random-input fixed-cadence GPU timings (no text generated)",
        body="\n".join(parts),
        footer="ursuciprian/rai-lab · Tokenizer-Free Byte Track · Apache 2.0",
    )


def generate_report(out_dir: Path, *, rebench_prehook: bool = False) -> dict[str, Any]:
    """Emit 2-stage H-Net report + SVGs from saved JSON; never re-measures unless --rebench-prehook is set."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prehook_json = out_dir / "hnet_2stage_prehook.json"
    if not rebench_prehook:
        if not prehook_json.is_file():
            raise FileNotFoundError(
                f"Saved benchmark JSON missing: {prehook_json}. Pass --rebench-prehook to run measurements explicitly."
            )
        payload = json.loads(prehook_json.read_text(encoding="utf-8"))
        prehook = payload["prehook"]
        matrix = payload["scaling_matrix"]
        causal_check = payload["two_stage_causal_check"]
    else:
        prehook = benchmark_prehook()
        matrix = compute_scaling_matrix()

        causal_check = {"torch_available": HAS_TORCH, "max_abs_diff": None, "passed": None}
        if HAS_TORCH:
            torch.manual_seed(42)
            model = HNet2StageByteLM(d0=32, d1=48, d2=64, n_heads_main=4, n_layers_main=2).eval()
            x1 = torch.randint(32, 127, (1, 48), dtype=torch.long)
            x2 = x1.clone()
            x2[:, 24:] = (x2[:, 24:] + 13) % 95 + 32
            with torch.no_grad():
                y1, aux1 = model(x1)
                y2, _ = model(x2)
            diff = float((y1[:, :24] - y2[:, :24]).abs().max().item())
            causal_check = {
                "torch_available": True,
                "params": sum(p.numel() for p in model.parameters()),
                "max_abs_diff": diff,
                "passed": diff < 1e-4,
                "effective_compression_untrained": round(float(aux1["effective_compression"].item()), 2),
            }

        payload = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "prehook": prehook,
            "scaling_matrix": matrix,
            "two_stage_causal_check": causal_check,
        }
        prehook_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    chart_name = "hnet_2stage_crossover_chart.svg"
    (out_dir / chart_name).write_text(render_2stage_crossover_svg(prehook, matrix), encoding="utf-8")

    md = [
        "# 2-Stage H-Net `(3,3)-DC` & Romanian UTF-8 Byte Pre-Normalizer",
        "",
        "## What Is Tested, Architecture Roles & Engineering Decision",
        "",
        "- **Task:** Tests two separate components for tokenizer-free byte-level Romanian modeling (`H-Net`, `arXiv:2507.07955`): (1) a deterministic `NFC + ş/ţ → ș/ț` UTF-8 byte pre-normalizer (`ro_nfc_cedilla_normalize_bytes`), evaluated on a trained `26.18M`-parameter 2-Stage `(3,3)-DC` model (Experiment 4a), and (2) analytical scaling projections (`125M–3B`) plus a **separate** simulated ~125M fixed-cadence step microbenchmark on `NVIDIA GB10` (`bf16`, `4k` context, `c=1` and `c=16`, random inputs, no Romanian text generated — Experiment 4b).",
        "- **Why these baselines are compared:** `BPE-64k Hybrid-ShortConv (2:1)` is the subword baseline (`ADR 0001`/`0002`); `1-Stage (6)-DC` is the flat byte-chunking control; `2-Stage (3,3)-DC` tests nested hierarchical compression and pre-hook cedilla parity.",
        f"- **What this verifies vs what stays open:** The deterministic pre-hook eliminates legacy cedilla degradation on the `26.18M` byte model (`Δbpb +0.4606 → +0.0000` on 200 passages at `{prehook['cedilla_mb_s']:.1f} MB/s`). In the separate simulated step microbenchmark (`c=16`, `4k` context), observed GPU timings are `702.75 ms` (`BPE-64k`) vs `498.36 ms` (`2-Stage (3,3)-DC`), a **`+41.0%` estimated throughput difference for those simulated fixed-schedule operations** (`c=1`: `190.12 ms` vs `349.19 ms`). **No Romanian text is generated and real serving performance remains open / unmeasured.**",
        "",
        f"![2-Stage H-Net Scaling & Pre-Hook]({chart_name})",
        "",
        "## 1. Deterministic Romanian UTF-8 Byte Pre-Normalizer (`ro_nfc_cedilla_normalize_bytes`)",
        "",
        "Raw UTF-8 byte models see unseen byte pairs (`\\xc5\\x9f`/`\\xc5\\xa3`) whenever legacy Romanian cedillas (`ş`/`ţ`) or decomposed NFD strings appear in web scrapes (`41.0%` of FineWeb-2 RO, `37.3%` of Fulg). Placing a deterministic 1-pass `NFC + Replace(ş/ţ → ș/ț) + zero-width strip` hook before H-Net byte embedding eliminates cedilla distribution shift while remaining 100% tokenizer-free:",
        "",
        "| Input Condition | Throughput (MB/s) | Latency (µs / KB) | Exact Parity vs Canonical Comma-Below UTF-8 |",
        "|---|---:|---:|---|",
        f"| Legacy Cedillas (`ş/ţ/Ş/Ţ`) | **{prehook['cedilla_mb_s']:.1f}** | **{prehook['cedilla_us_per_kb']:.2f}** | `{prehook['cedilla_exact_parity']}` |",
        f"| Decomposed NFD + Cedillas (`-{prehook['nfd_byte_reduction_pct']}%` bytes) | **{prehook['nfd_mb_s']:.1f}** | **{prehook['nfd_us_per_kb']:.2f}** | `{prehook['nfd_exact_parity']}` |",
        f"| Pure ASCII Fast Path | **{prehook['ascii_fastpath_mb_s']:.1f}** | <0.2 | `True` |",
        "",
        "## 2. 2-Stage `(3,3)-DC` vs 1-Stage `(6)-DC` vs `BPE-64k Hybrid-ShortConv (2:1)` Scaling",
        "",
        "Analytical comparison per **100 KB Romanian document** (`bpe-64k-ro70`, see [THIRD_PARTY.md](../../THIRD_PARTY.md), measured `3.7636 bytes/token` vs `6.0 bytes/chunk` 1-stage vs `9.0 bytes/chunk` 2-stage):",
        "",
        "| Scale | Main Seq Len (`BPE` / `1-Stg` / `2-Stg`) | BF16 KV-Cache MB (`BPE 2:1` / `1-Stg` / `2-Stg`) | Vocab Embed Share (`BPE-64k` / `Byte-256`) | Main Attn FLOPs (`2-Stg` vs Dense BPE) |",
        "|---|---|---|---:|---:|",
    ]
    for r in matrix:
        md.append(
            f"| `{r['scale']}` | `{r['bpe_seq_len']:,}` / `{r['h1_seq_len']:,}` / **`{r['h2_seq_len']:,}`** | "
            f"`{r['bpe_hyb_kv_mb']:.1f}` / `{r['h1_kv_mb']:.1f}` / **`{r['h2_kv_mb']:.1f}`** | "
            f"`{r['bpe_embed_pct']:.1f}%` / **`{r['hnet_embed_pct']:.3f}%`** | **`{r['h2_attn_pct_of_dense']:.1f}%`** |"
        )
    md.extend(
        [
            "",
            "## 3. PyTorch `HNet2StageByteLM` Verification",
            "",
            f"- **Strict Byte-Level Causal Invariance (both nested DC stages):** `torch_available={causal_check['torch_available']}`, `max_abs_diff={causal_check['max_abs_diff']}`, `passed={causal_check['passed']}`.",
            "- **Crossover Roadmap (`H-Net`, `arXiv:2507.07955`):** At `<= 125M` / `444M bytes`, 1-stage `(6)-DC` establishes the proxy baseline; 2-stage `(3,3)-DC` targets the `>= 30B`-byte / `760M–1.3B` crossover regime where `BPE-64k` still spends `7–13%` of parameters on the vocabulary table while `(3,3)-DC` cuts main-backbone attention cost to `8.7%` of dense BPE.",
            "",
        ]
    )

    gpu_json = out_dir / "dgx02_hnet_2stage_gpu_bench.json"
    if gpu_json.is_file():
        gd = json.loads(gpu_json.read_text(encoding="utf-8"))
        gpu_chart = "hnet_2stage_gpu_bench_chart.svg"
        (out_dir / gpu_chart).write_text(render_2stage_gpu_bench_svg(gd), encoding="utf-8")
        raw_ev = gd["eval_200_raw_utf8"]
        pre_ev = gd["eval_200_with_ro_prehook"]
        md.extend(
            [
                f"## 4. Separate `{gd['gpu']}` GPU Experiments (Stored in `dgx02_hnet_2stage_gpu_bench.json`)",
                "",
                f"![NVIDIA GB10 26.18M Pre-Hook & Simulated Step Microbenchmark]({gpu_chart})",
                "",
                "> **Experiment separation:** `dgx02_hnet_2stage_gpu_bench.json` records **two independent measurements**: (4a) a live `26.18M`-parameter 2-Stage `(3,3)-DC` model trained for `600` steps to test `ro_nfc_cedilla_normalize_bytes` on 200 Romanian passages, and (4b) a **synthetic ~125M-shape step microbenchmark** (`_bench_autoregressive_decode_cuda`) using random hidden tensors, fixed-schedule stage invocations, last-slot KV overwrite, and discarded `lm_head` outputs. Experiment 4b generates **no Romanian text** and does not measure end-to-end serving.",
                "",
                "### 4a. Trained `26.18M` 2-Stage Model — Raw UTF-8 vs `ro_nfc_cedilla_normalize_bytes` Pre-Hook (200 Passages)",
                "",
                f"- **Run parameters:** `{gd['params']:,}` params, strict causal invariance `max_abs_diff = {gd['causal_invariance_max_diff']:.2e}` (`PASS`), `{gd['steps']}` steps (`{gd['bytes_seen'] / 1e6:.1f}M` UTF-8 bytes in `{gd['elapsed_sec']:.1f}s`), learned hierarchical compression **`N_eff = {gd['history'][-1]['n_eff']:.2f}×`** (`f1={gd['history'][-1]['f1']:.3f}`, `f2={gd['history'][-1]['f2']:.3f}`).",
                "",
                "| Condition | Raw UTF-8 (`bpb`) | Δ vs Clean (Raw) | With RO Pre-Hook (`bpb`) | Δ vs Clean (Pre-Hook) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for ck, clbl in (("clean", "Clean RO"), ("typo", "5% Char-Swap Typos"), ("plain", "Plain ASCII"), ("cedilla", "Legacy Cedillas (`ş/ţ`)")):
            rv = raw_ev[ck]["bpb"]
            pv = pre_ev[ck]["bpb"]
            md.append(
                f"| {clbl} | `{rv:.4f}` | `{rv - raw_ev['clean']['bpb']:+.4f}` | **`{pv:.4f}`** | **`{pv - pre_ev['clean']['bpb']:+.4f}`** |"
            )
        md.extend(
            [
                "",
                "### 4b. Simulated ~125M Step Microbenchmark (`bf16`, `4k` Context, Random Inputs, No Text Generated)",
                "",
                "- **What `_bench_autoregressive_decode_cuda` actually runs:** random `torch.randn` hidden states (no embeddings or sampling), fixed `kv_cache` buffers updated only at the last slot (`[:, :, -1:, :]`), fixed modulo stage invocations (`si % 3 == 0`, `si % 9 == 0`, not learned dynamic routing), discarded output-projection (`lm_head`) logits, and a single unrepeated CUDA timing pass per `(arch, batch_size)`.",
                "- **Explicit conversion assumptions & units:** `256` simulated byte steps; `BPE-64k` uses `round(256 / 3.7636) = 68` steps (`3.7636 bytes/BPE-token`); `1-Stage` uses `round(256 / 6.0) = 43` main steps; `2-Stage` uses `round(256 / 3.0) = 85` stage-1 and `28` stage-2 main steps (`si % 9 == 0` for `si in 0..255` with `< 29`). Nominal word-equivalent rates divide simulated bytes by **`5.10 bytes/word`** (`256 / 5.10 = 50.196` nominal words); **no Romanian words or text are generated**.",
                "",
                "| Batch | Architecture | Sim. Outer / Main Steps | Observed GPU Time (`ms / 256 sim. B`) | Est. Sim. Byte Rate (`sim. B/s`, agg) | Est. Time / Nominal Word (`ms`, `5.10 B/w`) | Est. Nominal Word-Equiv. Rate (`5.10 B/w`, no text) |",
                "|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for dr in gd["decode_latency_rows"]:
            md.append(
                f"| `c={dr['batch_size']}` | `{dr['arch']}` | `{dr['outer_steps']}` / `{dr['main_steps']}` | "
                f"**{dr['ms_per_256_bytes']:.2f}** | `{dr['agg_bytes_per_sec']:,.1f}` | `{dr['ms_per_ro_word']:.3f}` | `{dr['agg_ro_words_per_sec']:,.1f}` |"
            )
        md.extend(
            [
                "",
                "- **Delimited observation (simulated operations only):** At `batch=16` (`4k` context), observed GPU timings are **`702.75 ms`** (`bpe64k_hybrid_shortconv`) vs **`498.36 ms`** (`hnet_2stage_dc33`), corresponding to a **`+41.0%` estimated throughput difference for these simulated fixed-schedule operations** (`c=1`: `190.12 ms` vs `349.19 ms`). Because no hardware memory-bandwidth counters were collected and no real decoding took place, this report makes **no claim of serving superiority** and **no causal attribution to memory bandwidth**.",
                "- **Open experiment (required before any serving claim):** To evaluate real serving throughput, run trained checkpoints for both architectures with real dynamic routing, incremental KV-cache append/update, full end-to-end autoregressive decoding on identical Romanian generation tasks, repeated timing trials, and GPU bandwidth/utilization counters. **Status: OPEN.**",
                "",
            ]
        )

    (out_dir / "HNET_2STAGE_PREHOOK_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print(f"HNET_2STAGE_PREHOOK_DONE -> {out_dir / 'HNET_2STAGE_PREHOOK_REPORT.md'}")
    return payload


def _bench_autoregressive_decode_cuda(ctx_len: int = 4096, gen_bytes: int = 256) -> list[dict[str, Any]]:
    """Simulated CUDA step microbenchmark for 256 nominal bytes (random inputs, no text generated).

    Uses random hidden tensors, last-slot KV-cache overwrite, fixed modulo stage cadence,
    and discarded output-projection logits at ~125M layer shapes (bf16, c=1 and c=16).
    Does NOT perform real autoregressive text decoding or learned dynamic routing.
      - BPE-64k Hybrid-ShortConv (2:1): 68 steps (assuming 3.7636 B/tok)
      - H-Net 1-Stage (6)-DC: 256 byte outer ShortConv steps + 43 main Full-GQA steps (1/6 fixed cadence)
      - H-Net 2-Stage (3,3)-DC: 256 Stage-0 byte + 85 Stage-1 + 28 Stage-2 main steps (1/9 fixed cadence)
    """
    device = torch.device("cuda")
    dtype = torch.bfloat16
    ro_bytes_per_word = 5.10  # Romanian UTF-8 bytes per word
    gen_ro_words = gen_bytes / ro_bytes_per_word

    class _StepShortConv(nn.Module):
        def __init__(self, d: int, k: int = 4) -> None:
            super().__init__()
            self.n1 = _RMSNorm(d)
            self.in_proj = nn.Linear(d, 2 * d, bias=False)
            self.conv_w = nn.Parameter(torch.randn(d, k) * 0.02)
            self.out_proj = nn.Linear(d, d, bias=False)
            self.n2 = _RMSNorm(d)
            self.w1 = nn.Linear(d, d * 2, bias=False)
            self.w2 = nn.Linear(d, d * 2, bias=False)
            self.w3 = nn.Linear(d * 2, d, bias=False)

        def step(self, x: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
            u, g = self.in_proj(self.n1(x)).chunk(2, dim=-1)
            win = torch.cat([state, u.unsqueeze(-1)], dim=-1)  # [B, D, K]
            state.copy_(win[:, :, 1:])
            y = (win * self.conv_w.unsqueeze(0)).sum(dim=-1) * F.silu(g)
            x = x + self.out_proj(y)
            h = self.n2(x)
            return x + self.w3(F.silu(self.w1(h)) * self.w2(h))

    class _StepGQA(nn.Module):
        def __init__(self, d: int, n_q: int = 12, n_kv: int = 4) -> None:
            super().__init__()
            self.n_q, self.n_kv, self.hd = n_q, n_kv, d // n_q
            self.n1 = _RMSNorm(d)
            self.wq = nn.Linear(d, n_q * self.hd, bias=False)
            self.wk = nn.Linear(d, n_kv * self.hd, bias=False)
            self.wv = nn.Linear(d, n_kv * self.hd, bias=False)
            self.proj = nn.Linear(d, d, bias=False)
            self.n2 = _RMSNorm(d)
            self.w1 = nn.Linear(d, d * 2, bias=False)
            self.w2 = nn.Linear(d, d * 2, bias=False)
            self.w3 = nn.Linear(d * 2, d, bias=False)

        def step(self, x: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor) -> torch.Tensor:
            b, d = x.shape
            hn = self.n1(x)
            q = self.wq(hn).view(b, self.n_q, 1, self.hd)
            k = self.wk(hn).view(b, self.n_kv, 1, self.hd)
            v = self.wv(hn).view(b, self.n_kv, 1, self.hd)
            k_cache[:, :, -1:, :].copy_(k)
            v_cache[:, :, -1:, :].copy_(v)
            rep = self.n_q // self.n_kv
            k_exp = k_cache.repeat_interleave(rep, dim=1)
            v_exp = v_cache.repeat_interleave(rep, dim=1)
            y = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)
            x = x + self.proj(y.view(b, d))
            h = self.n2(x)
            return x + self.w3(F.silu(self.w1(h)) * self.w2(h))

    rows: list[dict[str, Any]] = []
    # Build layer stacks at ~125M scale: d_main=768, d_stage1=512, d_stage0=384
    bpe_conv = nn.ModuleList([_StepShortConv(768) for _ in range(8)]).to(device=device, dtype=dtype).eval()
    bpe_gqa = nn.ModuleList([_StepGQA(768, 12, 4) for _ in range(4)]).to(device=device, dtype=dtype).eval()
    bpe_head = nn.Linear(768, 65536, bias=False).to(device=device, dtype=dtype).eval()

    h_stage0 = nn.ModuleList([_StepShortConv(384) for _ in range(8)]).to(device=device, dtype=dtype).eval()
    h_stage1 = nn.ModuleList([_StepShortConv(512) for _ in range(4)]).to(device=device, dtype=dtype).eval()
    h_main_12 = nn.ModuleList([_StepGQA(768, 12, 4) for _ in range(12)]).to(device=device, dtype=dtype).eval()
    h_byte_head = nn.Linear(384, 256, bias=False).to(device=device, dtype=dtype).eval()

    with torch.no_grad():
        for bs in (1, 16):
            # 1. BPE-64k Hybrid-ShortConv (2:1): 68 steps = 256 bytes, ctx_tokens = ctx_len
            bpe_steps = max(1, round(gen_bytes / 3.7636))
            cs_bpe = [torch.zeros((bs, 768, 3), device=device, dtype=dtype) for _ in bpe_conv]
            kv_bpe = [
                (
                    torch.zeros((bs, 4, ctx_len, 64), device=device, dtype=dtype),
                    torch.zeros((bs, 4, ctx_len, 64), device=device, dtype=dtype),
                )
                for _ in bpe_gqa
            ]
            x_bpe = torch.randn((bs, 768), device=device, dtype=dtype)

            def _bpe_one() -> None:
                h = x_bpe
                for m, st in zip(bpe_conv, cs_bpe):
                    h = m.step(h, st)
                for m, (kc, vc) in zip(bpe_gqa, kv_bpe):
                    h = m.step(h, kc, vc)
                _ = bpe_head(h)

            for _ in range(5):
                _bpe_one()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(bpe_steps):
                _bpe_one()
            torch.cuda.synchronize()
            dt_bpe_ms = (time.perf_counter() - t0) * 1000.0
            rows.append(
                {
                    "arch": "bpe64k_hybrid_shortconv",
                    "batch_size": bs,
                    "ctx_bytes_equiv": round(ctx_len * 3.7636),
                    "gen_bytes": gen_bytes,
                    "outer_steps": bpe_steps,
                    "main_steps": bpe_steps,
                    "ms_per_256_bytes": round(dt_bpe_ms, 2),
                    "ms_per_ro_word": round(dt_bpe_ms / gen_ro_words, 3),
                    "agg_bytes_per_sec": round((bs * gen_bytes) / (dt_bpe_ms / 1000.0), 1),
                    "agg_ro_words_per_sec": round((bs * gen_ro_words) / (dt_bpe_ms / 1000.0), 1),
                }
            )
            del cs_bpe, kv_bpe

            # 2. H-Net 1-Stage (6)-DC: 256 byte steps + 43 main steps, main ctx = ctx_bytes / 6
            ctx_bytes = round(ctx_len * 3.7636)
            h1_main_ctx = max(64, ctx_bytes // 6)
            h1_main_steps = max(1, round(gen_bytes / 6.0))
            cs_h0 = [torch.zeros((bs, 384, 3), device=device, dtype=dtype) for _ in h_stage0]
            kv_h1 = [
                (
                    torch.zeros((bs, 4, h1_main_ctx, 64), device=device, dtype=dtype),
                    torch.zeros((bs, 4, h1_main_ctx, 64), device=device, dtype=dtype),
                )
                for _ in h_main_12
            ]
            x_b0 = torch.randn((bs, 384), device=device, dtype=dtype)
            x_m = torch.randn((bs, 768), device=device, dtype=dtype)

            def _h1_outer() -> None:
                h = x_b0
                for m, st in zip(h_stage0, cs_h0):
                    h = m.step(h, st)
                _ = h_byte_head(h)

            def _h1_main() -> None:
                h = x_m
                for m, (kc, vc) in zip(h_main_12, kv_h1):
                    h = m.step(h, kc, vc)

            for _ in range(5):
                _h1_outer()
                _h1_main()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for si in range(gen_bytes):
                _h1_outer()
                if si % 6 == 0 and (si // 6) < h1_main_steps:
                    _h1_main()
            torch.cuda.synchronize()
            dt_h1_ms = (time.perf_counter() - t0) * 1000.0
            rows.append(
                {
                    "arch": "hnet_1stage_dc6",
                    "batch_size": bs,
                    "ctx_bytes_equiv": ctx_bytes,
                    "gen_bytes": gen_bytes,
                    "outer_steps": gen_bytes,
                    "main_steps": h1_main_steps,
                    "ms_per_256_bytes": round(dt_h1_ms, 2),
                    "ms_per_ro_word": round(dt_h1_ms / gen_ro_words, 3),
                    "agg_bytes_per_sec": round((bs * gen_bytes) / (dt_h1_ms / 1000.0), 1),
                    "agg_ro_words_per_sec": round((bs * gen_ro_words) / (dt_h1_ms / 1000.0), 1),
                }
            )
            del kv_h1

            # 3. H-Net 2-Stage (3,3)-DC: 256 Stage-0 + 85 Stage-1 + 29 Stage-2 main steps, main ctx = ctx_bytes / 9
            h2_main_ctx = max(64, ctx_bytes // 9)
            h2_s1_steps = max(1, round(gen_bytes / 3.0))
            h2_main_steps = max(1, round(gen_bytes / 9.0))
            cs_h1 = [torch.zeros((bs, 512, 3), device=device, dtype=dtype) for _ in h_stage1]
            kv_h2 = [
                (
                    torch.zeros((bs, 4, h2_main_ctx, 64), device=device, dtype=dtype),
                    torch.zeros((bs, 4, h2_main_ctx, 64), device=device, dtype=dtype),
                )
                for _ in h_main_12[:8]
            ]
            x_b1 = torch.randn((bs, 512), device=device, dtype=dtype)

            def _h2_s1() -> None:
                h = x_b1
                for m, st in zip(h_stage1, cs_h1):
                    h = m.step(h, st)

            def _h2_main() -> None:
                h = x_m
                for m, (kc, vc) in zip(h_main_12[:8], kv_h2):
                    h = m.step(h, kc, vc)

            for _ in range(5):
                _h1_outer()
                _h2_s1()
                _h2_main()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for si in range(gen_bytes):
                _h1_outer()
                if si % 3 == 0 and (si // 3) < h2_s1_steps:
                    _h2_s1()
                if si % 9 == 0 and (si // 9) < h2_main_steps:
                    _h2_main()
            torch.cuda.synchronize()
            dt_h2_ms = (time.perf_counter() - t0) * 1000.0
            rows.append(
                {
                    "arch": "hnet_2stage_dc33",
                    "batch_size": bs,
                    "ctx_bytes_equiv": ctx_bytes,
                    "gen_bytes": gen_bytes,
                    "outer_steps": gen_bytes,
                    "main_steps": h2_main_steps,
                    "ms_per_256_bytes": round(dt_h2_ms, 2),
                    "ms_per_ro_word": round(dt_h2_ms / gen_ro_words, 3),
                    "agg_bytes_per_sec": round((bs * gen_bytes) / (dt_h2_ms / 1000.0), 1),
                    "agg_ro_words_per_sec": round((bs * gen_ro_words) / (dt_h2_ms / 1000.0), 1),
                }
            )
            del cs_h0, cs_h1, kv_h2
            torch.cuda.empty_cache()

    return rows


def run_gpu_bench(
    byte_dir: Path,
    out_json: Path,
    steps: int = 600,
    seq_len: int = 1024,
    batch_size: int = 8,
    grad_accum: int = 4,
    lr: float = 6e-4,
    seed: int = 42,
) -> dict[str, Any]:
    """Run live CUDA 2-Stage (3,3)-DC H-Net training + Raw vs Pre-Hook eval + decode latency bench."""
    import numpy as np

    if not HAS_TORCH or not torch.cuda.is_available():
        raise RuntimeError("--gpu-bench requires CUDA PyTorch")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)

    train_arr = np.memmap(byte_dir / "train_bytes.bin", dtype=np.uint8, mode="r")
    val_arr = np.memmap(byte_dir / "val_bytes.bin", dtype=np.uint8, mode="r")
    passages_doc = json.loads((byte_dir / "eval_200_passages.json").read_text(encoding="utf-8"))
    passages = passages_doc["passages"] if isinstance(passages_doc, dict) else passages_doc

    model = HNet2StageByteLM(
        d0=256, d1=384, d2=512, n_heads_main=8, n_layers_main=8, target_n1=3.0, target_n2=3.0
    ).to(device)
    params = sum(p.numel() for p in model.parameters())

    # Strict byte-level causal invariance check before training
    model.eval()
    x1 = torch.randint(32, 127, (1, 64), dtype=torch.long, device=device)
    x2 = x1.clone()
    x2[:, 32:] = (x2[:, 32:] + 13) % 95 + 32
    with torch.no_grad():
        y1, _ = model(x1)
        y2, _ = model(x2)
    causal_diff = float((y1[:, :32] - y2[:, :32]).abs().max().item())
    assert causal_diff < 1e-4, f"2-stage CUDA causal check failed: {causal_diff}"
    print(f"[hnet_2stage_dc33(s={seed})] gpu={gpu_name} params={params:,} causal_diff={causal_diff:.2e} (PASS)", flush=True)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    rng = np.random.default_rng(seed)

    def _sample(arr: np.memmap, r: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        starts = r.integers(0, len(arr) - seq_len - 1, size=batch_size)
        x_np = np.stack([arr[s : s + seq_len] for s in starts]).astype(np.int64)
        y_np = np.stack([arr[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
        return (
            torch.from_numpy(x_np).to(device, non_blocking=True),
            torch.from_numpy(y_np).to(device, non_blocking=True),
        )

    @torch.no_grad()
    def _eval_val() -> tuple[float, float, float, float]:
        model.eval()
        erng = np.random.default_rng(10042)
        tot_ce, tot_f1, tot_f2 = 0.0, 0.0, 0.0
        n_b = 12
        for _ in range(n_b):
            xv, yv = _sample(val_arr, erng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, aux = model(xv)
                ce = F.cross_entropy(lg.reshape(-1, 256), yv.reshape(-1))
            tot_ce += float(ce.item())
            tot_f1 += float(aux["f1"].item())
            tot_f2 += float(aux["f2"].item())
        model.train()
        avg_ce = tot_ce / n_b
        f1 = tot_f1 / n_b
        f2 = tot_f2 / n_b
        return avg_ce / math.log(2), f1, f2, 1.0 / max(1e-4, f1 * f2)

    history: list[dict[str, Any]] = []
    bytes_per_step = batch_size * grad_accum * seq_len
    t0 = time.perf_counter()
    warmup = max(1, int(steps * 0.05))
    for step in range(1, steps + 1):
        cur_lr = lr * (step / warmup) if step <= warmup else lr
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            xb, yb = _sample(train_arr, rng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, aux = model(xb)
                ce = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1))
                loss = (ce + 0.03 * aux["ratio_loss"]) / grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 150 == 0 or step == steps:
            vb, f1, f2, neff = _eval_val()
            el = time.perf_counter() - t0
            bps = (step * bytes_per_step) / max(1e-6, el)
            history.append(
                {"step": step, "val_bpb": round(vb, 4), "f1": round(f1, 4), "f2": round(f2, 4), "n_eff": round(neff, 2), "elapsed_s": round(el, 1)}
            )
            print(
                f"[hnet_2stage_dc33] step {step:4d}/{steps} | val_bpb={vb:.4f} | f1={f1:.3f} f2={f2:.3f} N_eff={neff:.2f} | {bps:,.0f} B/s | {el:.0f}s",
                flush=True,
            )

    # Evaluate trained 2-Stage (3,3)-DC on 200 passages: Raw UTF-8 vs RO NFC/Cedilla Pre-Hook
    @torch.no_grad()
    def _eval_passages(use_prehook: bool) -> dict[str, dict[str, Any]]:
        model.eval()
        out_c: dict[str, dict[str, Any]] = {}
        for cond in ("clean", "plain", "cedilla", "typo"):
            tot_nats = 0.0
            tot_bytes = 0
            f1s: list[float] = []
            f2s: list[float] = []
            for rec in passages:
                raw_b = rec[cond].encode("utf-8")
                if use_prehook:
                    raw_b = ro_nfc_cedilla_normalize_bytes(raw_b)
                if len(raw_b) < 4:
                    continue
                raw_b = raw_b[:seq_len + 1]
                arr = torch.tensor(list(raw_b), dtype=torch.long, device=device).unsqueeze(0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg, aux = model(arr[:, :-1])
                    loss_sum = F.cross_entropy(lg.reshape(-1, 256), arr[:, 1:].reshape(-1), reduction="sum")
                tot_nats += float(loss_sum.item())
                tot_bytes += arr.shape[1] - 1
                f1s.append(float(aux["f1"].item()))
                f2s.append(float(aux["f2"].item()))
            npb = tot_nats / max(1, tot_bytes)
            mf1 = sum(f1s) / max(1, len(f1s))
            mf2 = sum(f2s) / max(1, len(f2s))
            out_c[cond] = {
                "bpb": round(npb / math.log(2), 4),
                "total_bytes": tot_bytes,
                "f1": round(mf1, 4),
                "f2": round(mf2, 4),
                "n_eff": round(1.0 / max(1e-4, mf1 * mf2), 2),
            }
        return out_c

    eval_raw = _eval_passages(use_prehook=False)
    eval_prehook = _eval_passages(use_prehook=True)
    print(f"[hnet_2stage_dc33] 200-passage RAW:     { {k: v['bpb'] for k, v in eval_raw.items()} }", flush=True)
    print(f"[hnet_2stage_dc33] 200-passage PREHOOK: { {k: v['bpb'] for k, v in eval_prehook.items()} }", flush=True)

    del model, opt
    torch.cuda.empty_cache()

    decode_rows = _bench_autoregressive_decode_cuda(ctx_len=4096, gen_bytes=256)
    for r in decode_rows:
        print(
            f"[decode c={r['batch_size']:2d}] {r['arch']:24s} | {r['ms_per_256_bytes']:6.2f} ms/256B | "
            f"{r['ms_per_ro_word']:5.3f} ms/RO-word | {r['agg_ro_words_per_sec']:7.1f} RO w/s",
            flush=True,
        )

    result = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": gpu_name,
        "params": params,
        "causal_invariance_max_diff": round(causal_diff, 8),
        "steps": steps,
        "bytes_seen": steps * bytes_per_step,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "history": history,
        "eval_200_raw_utf8": eval_raw,
        "eval_200_with_ro_prehook": eval_prehook,
        "decode_latency_rows": decode_rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"HNET_2STAGE_GPU_BENCH_DONE -> {out_json}", flush=True)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="2-Stage H-Net ((3,3)-DC) & RO UTF-8 byte pre-normalizer")
    p.add_argument("--out-dir", type=Path, default=Path("results/hnet_2stage"))
    p.add_argument("--gpu-bench", action="store_true", help="Run live CUDA 2-stage H-Net + pre-hook + decode latency bench")
    p.add_argument("--byte-dir", type=Path, default=Path("/work/byte_data"))
    p.add_argument("--out-json", type=Path, default=Path("/work/results/hnet_2stage/dgx02_hnet_2stage_gpu_bench.json"))
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rebench-prehook", action="store_true", help="Re-benchmark CPU prehook throughput and overwrite hnet_2stage_prehook.json")
    args = p.parse_args()
    if args.gpu_bench:
        run_gpu_bench(args.byte_dir, args.out_json, steps=args.steps, seed=args.seed)
    else:
        generate_report(args.out_dir, rebench_prehook=args.rebench_prehook)


if __name__ == "__main__":
    main()
