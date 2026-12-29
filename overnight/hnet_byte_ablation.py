#!/usr/bin/env python3
"""Tokenizer-Free H-Net (arXiv:2507.07955) Byte-Level Ablation on Romanian UTF-8 Bytes.

Matched-byte, matched-data comparison on the frozen Romanian Wikipedia corpus
(reconstructed losslessly from RO-native bpe-64k-ro70 shards) across 4 arms:
  - hnet_dynamic    : 1-stage H-Net ((6)-DC) with learned cosine boundary routing,
                      ratio loss (Eq. 10), causal EMA smoothing (Eq. 5), STE
                      upsampler (Eq. 6-9), residual projection & 2x outer LR
  - hnet_space      : H-Net (space) / SpaceByte++ causal ASCII-delimiter baseline
  - hnet_pool       : H-Net (pool) fixed k=6 byte stride baseline
  - bpe64k_shortconv: Tokenized bpe-64k-ro70 Hybrid-ShortConv reference evaluated
                      on the exact same 200 held-out passages under 4 conditions:
                      Clean RO, Plain ASCII, Legacy Cedilla (ş/ţ), and 5% Char-Swap Typos

All PyTorch imports are lazy so stdlib-only CI environments can test analytical
formulas, corruption invariants, and SVG renderers without GPU/PyTorch.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


# ── Analytical Config & Helpers (Zero-PyTorch Stdlib) ────────────────────────


@dataclass(frozen=True)
class HNetByteConfig:
    chunk_mode: str = "dynamic"  # "dynamic" | "space" | "pool"
    vocab_size: int = 256
    seq_len_bytes: int = 2048
    d_byte: int = 384
    n_enc_layer: int = 4
    n_dec_layer: int = 4
    ffn_byte: int = 1024
    conv_kernel: int = 4
    d_main: int = 768
    n_main_layer: int = 12
    n_head: int = 12
    n_kv_head: int = 4
    ffn_main: int = 2048
    target_ratio_n: float = 6.0
    ratio_loss_alpha: float = 0.03
    outer_lr_mult: float = 2.0
    rope_theta: float = 10000.0
    z_loss_weight: float = 1e-4
    use_qk_norm: bool = True
    dropout: float = 0.0


def default_hnet_config(chunk_mode: str = "dynamic", seq_len_bytes: int = 2048) -> HNetByteConfig:
    if chunk_mode not in ("dynamic", "space", "pool"):
        raise ValueError(f"Unknown chunk_mode: {chunk_mode}")
    return HNetByteConfig(chunk_mode=chunk_mode, seq_len_bytes=seq_len_bytes)


def analytical_hnet_param_count(cfg: HNetByteConfig) -> int:
    """Exact parameter count (tied byte_emb/lm_head) without requiring PyTorch."""
    head_dim = cfg.d_main // cfg.n_head
    # Byte embedding (tied with lm_head) + post-encoder, post-main, post-decoder RMSNorms
    total = cfg.vocab_size * cfg.d_byte + cfg.d_byte + cfg.d_main + cfg.d_byte
    # Outer encoder + decoder blocks (GatedShortConv + SwiGLU)
    outer_block = (
        2 * cfg.d_byte  # norm1 + norm2
        + cfg.d_byte * (2 * cfg.d_byte)
        + cfg.d_byte * cfg.conv_kernel
        + cfg.d_byte * cfg.d_byte
        + 3 * cfg.d_byte * cfg.ffn_byte
    )
    total += (cfg.n_enc_layer + cfg.n_dec_layer) * outer_block
    # Routing module (dynamic only)
    if cfg.chunk_mode == "dynamic":
        total += 2 * cfg.d_byte * cfg.d_byte  # wq + wk
    # Up/down stream projections + residual projection
    total += cfg.d_byte * cfg.d_main + cfg.d_main * cfg.d_byte + cfg.d_byte * cfg.d_byte
    # Inner Main Transformer blocks (Full-GQA + SwiGLU)
    qkv_out = (cfg.n_head + 2 * cfg.n_kv_head) * head_dim
    main_block = (
        2 * cfg.d_main
        + cfg.d_main * qkv_out
        + cfg.d_main * cfg.d_main
        + (2 * head_dim if cfg.use_qk_norm else 0)
        + 3 * cfg.d_main * cfg.ffn_main
    )
    total += cfg.n_main_layer * main_block
    return total


def analytical_hnet_flops_per_byte(cfg: HNetByteConfig, bpic: float = 5.65) -> float:
    """Approximate forward dense matmul MFLOPs/byte at compression ratio `bpic` bytes/chunk."""
    head_dim = cfg.d_main // cfg.n_head
    outer_block = (
        cfg.d_byte * (2 * cfg.d_byte)
        + cfg.d_byte * cfg.conv_kernel
        + cfg.d_byte * cfg.d_byte
        + 3 * cfg.d_byte * cfg.ffn_byte
    )
    outer_params = (
        (cfg.n_enc_layer + cfg.n_dec_layer) * outer_block
        + cfg.d_byte * cfg.d_byte  # res_proj
        + cfg.vocab_size * cfg.d_byte  # lm_head
        + (2 * cfg.d_byte * cfg.d_byte if cfg.chunk_mode == "dynamic" else 0)
    )
    qkv_out = (cfg.n_head + 2 * cfg.n_kv_head) * head_dim
    main_block = cfg.d_main * qkv_out + cfg.d_main * cfg.d_main + 3 * cfg.d_main * cfg.ffn_main
    inner_params = cfg.n_main_layer * main_block + 2 * cfg.d_byte * cfg.d_main
    flops = 2.0 * outer_params + (2.0 * inner_params) / max(1.0, bpic)
    return round(flops / 1e6, 2)


def analytical_hnet_kv_state_mb(
    cfg: HNetByteConfig, context_bytes: int, batch_size: int = 16, bpic: float = 5.65, bytes_per_elem: int = 2
) -> float:
    """Theoretical KV-cache + byte-conv + DC state memory (MiB) at (context_bytes, batch_size)."""
    head_dim = cfg.d_main // cfg.n_head
    n_chunks = max(1, int(round(context_bytes / max(1.0, bpic))))
    # Main Transformer KV cache on compressed chunks
    kv_bytes = cfg.n_main_layer * 2 * batch_size * cfg.n_kv_head * n_chunks * head_dim * bytes_per_elem
    # Outer encoder + decoder depthwise conv states (constant w.r.t. context length)
    conv_bytes = (cfg.n_enc_layer + cfg.n_dec_layer) * batch_size * cfg.d_byte * (cfg.conv_kernel - 1) * bytes_per_elem
    # Routing last key + EMA last z_bar state
    dc_bytes = batch_size * (cfg.d_byte + cfg.d_byte) * bytes_per_elem
    return round((kv_bytes + conv_bytes + dc_bytes) / (1024 * 1024), 2)


def ratio_loss_analytical(f_val: float, g_val: float, target_n: float) -> float:
    """H-Net ratio loss Eq. (10): N/(N-1) * ((N-1)*F*G + (1-F)*(1-G))."""
    return (target_n / (target_n - 1.0)) * ((target_n - 1.0) * f_val * g_val + (1.0 - f_val) * (1.0 - g_val))


# ── Romanian Text Perturbations (Strict UTF-8 & 1:1 Byte-Length Preserving) ──

_CEDILLA_TABLE = str.maketrans({"ș": "ş", "Ș": "Ş", "ț": "ţ", "Ț": "Ţ"})
_PLAIN_TABLE = str.maketrans(
    {
        "ă": "a",
        "Ă": "A",
        "â": "a",
        "Â": "A",
        "î": "i",
        "Î": "I",
        "ș": "s",
        "Ș": "S",
        "ț": "t",
        "Ț": "T",
        "ş": "s",
        "Ş": "S",
        "ţ": "t",
        "Ţ": "T",
    }
)


def corrupt_cedillas(text: str) -> str:
    """Replace standard comma-below ș/ț with legacy Windows/PDF cedillas ş/ţ (preserves exact UTF-8 byte length)."""
    return text.translate(_CEDILLA_TABLE)


def strip_ro_diacritics(text: str) -> str:
    """Strip Romanian diacritics to plain ASCII equivalents."""
    return text.translate(_PLAIN_TABLE)


def corrupt_char_swaps(text: str, rate: float = 0.05, seed: int = 20270104) -> str:
    """Deterministic adjacent interior Unicode-character swaps inside words of length >= 4.

    Swapping whole Unicode characters preserves both UTF-8 validity and exact UTF-8 byte length.
    """
    rng = random.Random(seed)
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i].isalpha():
            j = i
            while j < n and text[j].isalpha():
                j += 1
            word = text[i:j]
            if len(word) >= 4 and rng.random() < rate:
                chars = list(word)
                pos = rng.randint(1, len(chars) - 3)
                chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
                out.append("".join(chars))
            else:
                out.append(word)
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def compute_utf8_split_stats(raw_bytes: bytes, boundaries: list[int]) -> dict[str, Any]:
    """Compute effective BPIC and UTF-8 multi-byte continuation split statistics."""
    n_bytes = len(raw_bytes)
    if n_bytes == 0:
        return {"n_bytes": 0, "n_chunks": 0, "bpic": 0.0, "mid_utf8_split_count": 0, "mid_utf8_split_pct": 0.0}
    if len(boundaries) != n_bytes:
        raise ValueError(f"boundaries length {len(boundaries)} != raw_bytes length {n_bytes}")
    b_indices = [idx for idx, flag in enumerate(boundaries) if flag]
    n_chunks = max(1, len(b_indices))
    # Continuation bytes in UTF-8 are 0x80..0xBF (10xxxxxx)
    non_zero_b = [idx for idx in b_indices if idx > 0]
    mid_utf8 = sum(1 for idx in non_zero_b if 0x80 <= raw_bytes[idx] <= 0xBF)
    at_space = sum(1 for idx in non_zero_b if raw_bytes[idx] in (0x20, 0x0A, 0x09))
    after_space = sum(1 for idx in non_zero_b if raw_bytes[idx - 1] in (0x20, 0x0A, 0x09))
    at_hyphen = sum(1 for idx in non_zero_b if raw_bytes[idx] == 0x2D or raw_bytes[idx - 1] == 0x2D)
    denom = max(1, len(non_zero_b))
    return {
        "n_bytes": n_bytes,
        "n_chunks": n_chunks,
        "bpic": round(n_bytes / n_chunks, 3),
        "mid_utf8_split_count": mid_utf8,
        "mid_utf8_split_pct": round((100.0 * mid_utf8) / denom, 3),
        "at_space_pct": round((100.0 * at_space) / denom, 2),
        "after_space_pct": round((100.0 * after_space) / denom, 2),
        "hyphen_clitic_pct": round((100.0 * at_hyphen) / denom, 2),
    }


DIAGNOSTIC_RO_SENTENCES: list[dict[str, str]] = [
    {
        "id": "clitics_diacritics",
        "label": "Clitics & Diacritics",
        "text": "Într-adevăr, și-a amintit văzându-le că școala românească își păstrează tradiția.",
    },
    {
        "id": "agglutinated_morphology",
        "label": "Morphology & Definite Articles",
        "text": "Principiul constituționalității reglementează responsabilitățile instituțiilor publice.",
    },
    {
        "id": "legal_numbers",
        "label": "Legal Citation & Numbers",
        "text": "Conform Art. 14 din Legea nr. 31/1990, societățile comerciale depun situațiile financiare.",
    },
    {
        "id": "cedilla_corruption",
        "label": "Legacy Windows/PDF Cedillas (ş/ţ)",
        "text": "Într-adevăr, şi-a amintit văzându-le că şcoala românească îşi păstrează tradiţia.",
    },
    {
        "id": "char_swap_typos",
        "label": "Character-Swap Typos",
        "text": "Într-adeăvr, și-a amnitit văzndu-le că șcaola românască își păstraeză trdaiția.",
    },
]


# ── PyTorch Model Definitions (Lazy Import) ──────────────────────────────────


def parallel_ema_scan(z_hat: Any, p_chunk: Any) -> Any:
    """Strictly causal parallel associative scan for H-Net EMA smoothing (Eq. 5).

    Computes z_bar[:, k] = P[:, k] * z_hat[:, k] + (1 - P[:, k]) * z_bar[:, k - 1]
    in float32 using O(log M) vectorized Hillis-Steele steps with exact autograd gradients.
    """
    import torch

    p32 = p_chunk.float()
    a = 1.0 - p32  # [B, M], a[:, 0] == 0.0 because P[:, 0] == 1.0
    u = p32.unsqueeze(-1) * z_hat.float()  # [B, M, D]
    m_len = u.size(1)
    stride = 1
    while stride < m_len:
        u = torch.cat([u[:, :stride], u[:, stride:] + a[:, stride:].unsqueeze(-1) * u[:, :-stride]], dim=1)
        a = torch.cat([a[:, :stride], a[:, stride:] * a[:, :-stride]], dim=1)
        stride *= 2
    return u


def _bucket_m_pad(m_max: int, seq_len: int) -> int:
    """Quantize M_pad into coarse buckets to avoid dynamic-shape recompilation thrashing."""
    if seq_len < 256:
        return max(1, min(m_max, seq_len))
    for bucket in (256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096):
        if m_max <= bucket:
            return min(bucket, seq_len)
    return seq_len


def build_hnet_byte_model(cfg: HNetByteConfig) -> Any:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
            return (x.float() * norm).type_as(x) * self.weight

    def build_rope(seq_len: int, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]

    def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        x1, x2 = xf[..., 0::2], xf[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2).type_as(x)

    class GatedShortConvMixer(nn.Module):
        def __init__(self, dim: int, kernel: int) -> None:
            super().__init__()
            self.kernel = kernel
            self.in_proj = nn.Linear(dim, 2 * dim, bias=False)
            self.dw_conv = nn.Conv1d(dim, dim, kernel_size=kernel, groups=dim, bias=False)
            self.wo = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            gate, val = self.in_proj(x).chunk(2, dim=-1)
            val_pad = F.pad(val.transpose(1, 2), (self.kernel - 1, 0))
            conv_out = self.dw_conv(val_pad).transpose(1, 2)
            return self.wo(F.silu(gate) * conv_out)

    class SwiGLU(nn.Module):
        def __init__(self, dim: int, hidden: int, dropout: float = 0.0) -> None:
            super().__init__()
            self.w_gate_up = nn.Linear(dim, 2 * hidden, bias=False)
            self.w_down = nn.Linear(hidden, dim, bias=False)
            self.drop = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            g, u = self.w_gate_up(x).chunk(2, dim=-1)
            return self.drop(self.w_down(F.silu(g) * u))

    class ByteConvBlock(nn.Module):
        def __init__(self, dim: int, hidden: int, kernel: int, dropout: float = 0.0) -> None:
            super().__init__()
            self.norm1 = RMSNorm(dim)
            self.mixer = GatedShortConvMixer(dim, kernel)
            self.norm2 = RMSNorm(dim)
            self.mlp = SwiGLU(dim, hidden, dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.mixer(self.norm1(x))
            return x + self.mlp(self.norm2(x))

    class GQAMixer(nn.Module):
        def __init__(self, c: HNetByteConfig) -> None:
            super().__init__()
            self.n_head = c.n_head
            self.n_kv_head = c.n_kv_head
            self.head_dim = c.d_main // c.n_head
            self.n_rep = self.n_head // self.n_kv_head
            self.dropout = c.dropout
            self.wq = nn.Linear(c.d_main, self.n_head * self.head_dim, bias=False)
            self.wk = nn.Linear(c.d_main, self.n_kv_head * self.head_dim, bias=False)
            self.wv = nn.Linear(c.d_main, self.n_kv_head * self.head_dim, bias=False)
            self.wo = nn.Linear(c.d_main, c.d_main, bias=False)
            self.q_norm = RMSNorm(self.head_dim) if c.use_qk_norm else nn.Identity()
            self.k_norm = RMSNorm(self.head_dim) if c.use_qk_norm else nn.Identity()

        def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
            b, t, ch = x.shape
            q = self.wq(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
            k = self.wk(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)
            v = self.wv(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)
            q = apply_rope(self.q_norm(q), cos, sin)
            k = apply_rope(self.k_norm(k), cos, sin)
            if self.n_rep > 1:
                k = k.repeat_interleave(self.n_rep, dim=1)
                v = v.repeat_interleave(self.n_rep, dim=1)
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
            )
            return self.wo(out.transpose(1, 2).contiguous().view(b, t, ch))

    class MainGQABlock(nn.Module):
        def __init__(self, c: HNetByteConfig) -> None:
            super().__init__()
            self.norm1 = RMSNorm(c.d_main)
            self.mixer = GQAMixer(c)
            self.norm2 = RMSNorm(c.d_main)
            self.mlp = SwiGLU(c.d_main, c.ffn_main, c.dropout)

        def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
            x = x + self.mixer(self.norm1(x), cos, sin)
            return x + self.mlp(self.norm2(x))

    class OuterStack(nn.Module):
        def __init__(self, n_layers: int, dim: int, hidden: int, kernel: int, dropout: float) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([ByteConvBlock(dim, hidden, kernel, dropout) for _ in range(n_layers)])
            self.norm = RMSNorm(dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for blk in self.blocks:
                x = blk(x)
            return self.norm(x)

    class MainTransformerStack(nn.Module):
        def __init__(self, c: HNetByteConfig) -> None:
            super().__init__()
            self.cfg = c
            self.blocks = nn.ModuleList([MainGQABlock(c) for _ in range(c.n_main_layer)])
            self.norm = RMSNorm(c.d_main)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            cos, sin = build_rope(z.size(1), self.cfg.d_main // self.cfg.n_head, self.cfg.rope_theta, z.device)
            for blk in self.blocks:
                z = blk(z, cos, sin)
            return self.norm(z)

    class HNetByteLM(nn.Module):
        def __init__(self, c: HNetByteConfig) -> None:
            super().__init__()
            self.cfg = c
            self.byte_emb = nn.Embedding(c.vocab_size, c.d_byte)
            self.encoder = OuterStack(c.n_enc_layer, c.d_byte, c.ffn_byte, c.conv_kernel, c.dropout)
            if c.chunk_mode == "dynamic":
                self.wq = nn.Linear(c.d_byte, c.d_byte, bias=False)
                self.wk = nn.Linear(c.d_byte, c.d_byte, bias=False)
            else:
                self.wq = None
                self.wk = None
            self.proj_up = nn.Linear(c.d_byte, c.d_main, bias=False)
            self.main_net = MainTransformerStack(c)
            self.proj_down = nn.Linear(c.d_main, c.d_byte, bias=False)
            self.res_proj = nn.Linear(c.d_byte, c.d_byte, bias=False)
            self.decoder = OuterStack(c.n_dec_layer, c.d_byte, c.ffn_byte, c.conv_kernel, c.dropout)
            self.lm_head = nn.Linear(c.d_byte, c.vocab_size, bias=False)
            self.lm_head.weight = self.byte_emb.weight

            self.apply(self._init_weights)
            depth_scale_outer = 0.02 / math.sqrt(2 * (c.n_enc_layer + c.n_dec_layer))
            depth_scale_main = 0.02 / math.sqrt(2 * c.n_main_layer)
            for name, param in self.named_parameters():
                if name.endswith("wo.weight") or name.endswith("w_down.weight"):
                    std = depth_scale_main if name.startswith("main_net.") else depth_scale_outer
                    nn.init.normal_(param, mean=0.0, std=std)
            # Section 2.3: initialize residual projection near zero so main network carries signal
            nn.init.normal_(self.res_proj.weight, mean=0.0, std=1e-3)

            # Compiled sub-callables (populated optionally by compile_submodules())
            self._enc_fn: Any = self.encoder
            self._main_fn: Any = self.main_net
            self._dec_fn: Any = self.decoder

        @staticmethod
        def _init_weights(m: nn.Module) -> None:
            if isinstance(m, (nn.Linear, nn.Embedding, nn.Conv1d)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        def compile_submodules(self) -> None:
            self._enc_fn = torch.compile(self.encoder)
            self._main_fn = torch.compile(self.main_net)
            self._dec_fn = torch.compile(self.decoder)

        def param_count(self) -> int:
            return sum(p.numel() for p in self.parameters())

        def split_param_groups(self, lr: float, weight_decay: float) -> list[dict[str, Any]]:
            """Apply H-Net Section 2.3 LR modulation: outer stages get lr * outer_lr_mult."""
            inner_decay, inner_nodecay = [], []
            outer_decay, outer_nodecay = [], []
            for name, p in self.named_parameters():
                is_inner = name.startswith(("main_net.", "proj_up.", "proj_down."))
                is_decay = p.dim() >= 2
                if is_inner:
                    (inner_decay if is_decay else inner_nodecay).append(p)
                else:
                    (outer_decay if is_decay else outer_nodecay).append(p)
            outer_lr = lr * self.cfg.outer_lr_mult
            return [
                {"params": inner_decay, "weight_decay": weight_decay, "lr": lr, "lr_mult": 1.0},
                {"params": inner_nodecay, "weight_decay": 0.0, "lr": lr, "lr_mult": 1.0},
                {"params": outer_decay, "weight_decay": weight_decay, "lr": outer_lr, "lr_mult": self.cfg.outer_lr_mult},
                {"params": outer_nodecay, "weight_decay": 0.0, "lr": outer_lr, "lr_mult": self.cfg.outer_lr_mult},
            ]

        def compute_boundaries(self, x: torch.Tensor, h_enc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            b, seq_len = x.shape
            device = x.device
            if self.cfg.chunk_mode == "dynamic":
                assert self.wq is not None and self.wk is not None
                q = self.wq(h_enc).float()
                k = self.wk(h_enc).float()
                if seq_len > 1:
                    q_cur = q[:, 1:, :]
                    k_prev = k[:, :-1, :]
                    cos = F.cosine_similarity(q_cur, k_prev, dim=-1, eps=1e-6).clamp(-1.0, 1.0)
                    p_rest = 0.5 * (1.0 - cos)
                    p0 = torch.ones((b, 1), device=device, dtype=torch.float32)
                    p = torch.cat([p0, p_rest], dim=1)
                else:
                    p = torch.ones((b, 1), device=device, dtype=torch.float32)
                b_mask = p >= 0.5
                b_mask[:, 0] = True
                return p, b_mask

            if self.cfg.chunk_mode == "space":
                # Causal ASCII delimiter transitions: never split multi-byte UTF-8 (>= 0x80)
                is_delim = (
                    (x <= 0x2F)
                    | ((x >= 0x3A) & (x <= 0x40))
                    | ((x >= 0x5B) & (x <= 0x60))
                    | ((x >= 0x7B) & (x <= 0x7F))
                )
                b_mask = torch.zeros((b, seq_len), device=device, dtype=torch.bool)
                b_mask[:, 0] = True
                if seq_len > 1:
                    b_mask[:, 1:] = is_delim[:, 1:] & (~is_delim[:, :-1])
                return b_mask.float(), b_mask

            if self.cfg.chunk_mode == "pool":
                stride = max(1, int(round(self.cfg.target_ratio_n)))
                pos = torch.arange(seq_len, device=device)
                b_mask = (pos % stride == 0).unsqueeze(0).expand(b, seq_len).clone()
                return b_mask.float(), b_mask

            raise ValueError(f"Unknown chunk_mode: {self.cfg.chunk_mode}")

        def forward(
            self, x: torch.Tensor, y: torch.Tensor | None = None, return_routing: bool = False
        ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, dict[str, Any]]:
            bsz, seq_len = x.shape
            h_enc = self._enc_fn(self.byte_emb(x))  # [B, L, D0]
            p, b_mask = self.compute_boundaries(x, h_enc)  # [B, L] fp32, [B, L] bool
            bf = b_mask.float()

            # Causal chunk index 0..M_i-1 per sequence
            chunk_idx = torch.cumsum(b_mask.long(), dim=1) - 1
            m_max = int(b_mask.sum(dim=1).max().item())
            m_pad = _bucket_m_pad(m_max, seq_len)

            # Vectorized downsampling: scatter only boundary positions into [B, M_pad, D_main]
            h_up = self.proj_up(h_enc) * bf.unsqueeze(-1).type_as(h_enc)
            z_in = torch.zeros((bsz, m_pad, self.cfg.d_main), device=x.device, dtype=h_enc.dtype)
            z_in.scatter_add_(1, chunk_idx.unsqueeze(-1).expand(-1, -1, self.cfg.d_main), h_up)

            p_chunk = torch.zeros((bsz, m_pad), device=x.device, dtype=torch.float32)
            p_chunk.scatter_add_(1, chunk_idx, p * bf)

            # Main causal Transformer on compressed chunks + linear down-projection (commutes with EMA/gather)
            z_main = self._main_fn(z_in)
            z_hat = self.proj_down(z_main)  # [B, M_pad, D0]

            # Causal EMA smoothing (Eq. 5) in fp32
            z_bar = parallel_ema_scan(z_hat, p_chunk).type_as(h_enc)

            # Causal upsampling + confidence STE (Eq. 6-9)
            z_tilde = torch.gather(z_bar, dim=1, index=chunk_idx.unsqueeze(-1).expand(-1, -1, self.cfg.d_byte))
            conf = bf * p + (1.0 - bf) * (1.0 - p)
            conf_ste = (conf + (1.0 - conf).detach()).type_as(h_enc)
            h_dec_in = conf_ste.unsqueeze(-1) * z_tilde + self.res_proj(h_enc)

            h_dec = self._dec_fn(h_dec_in)
            logits = self.lm_head(h_dec)

            f_mean = float(bf.mean().item())
            g_mean = float(p.mean().item())
            stats: dict[str, Any] = {
                "f_boundary": f_mean,
                "g_prob": g_mean,
                "bpic": round(1.0 / max(1e-6, f_mean), 3),
                "m_max": m_max,
                "m_pad": m_pad,
            }
            if return_routing:
                stats["p"] = p.detach().cpu()
                stats["b"] = b_mask.detach().cpu()

            if y is None:
                return logits, None, None, stats

            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            lse = torch.logsumexp(logits.float(), dim=-1)
            loss = ce + self.cfg.z_loss_weight * lse.pow(2).mean()

            if self.cfg.chunk_mode == "dynamic":
                n_t = self.cfg.target_ratio_n
                f_t = bf.mean().detach()
                g_t = p.mean()
                r_loss = (n_t / (n_t - 1.0)) * ((n_t - 1.0) * f_t * g_t + (1.0 - f_t) * (1.0 - g_t))
                loss = loss + self.cfg.ratio_loss_alpha * r_loss
                stats["ratio_loss"] = float(r_loss.item())
            else:
                stats["ratio_loss"] = 0.0

            return logits, loss, ce, stats

    return HNetByteLM(cfg)


def verify_byte_causal_invariance(model: Any, seq_len: int = 48, cut: int = 21) -> float:
    """Strictly verify zero future-byte leakage across all chunking modes even when M_max changes after `cut`."""
    import torch

    model.eval()
    device = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(20270104)
    x1 = torch.randint(32, 126, (2, seq_len), generator=gen).to(device)
    x2 = x1.clone()
    # Force markedly different byte patterns & delimiter counts after `cut` (so M_max differs!)
    tail_pattern = torch.tensor(
        [0x20 if i % 2 == 0 else (0x61 + (i % 13)) for i in range(seq_len - cut)],
        dtype=x2.dtype,
        device=device,
    )
    x2[0, cut:] = tail_pattern
    x2[1, cut:] = (x2[1, cut:] + 17) % 256
    with torch.no_grad():
        l1, _, _, _ = model(x1)
        l2, _, _, _ = model(x2)
    max_diff = float((l1[:, :cut] - l2[:, :cut]).abs().max().item())
    if max_diff > 1e-4:
        raise AssertionError(f"Causal leakage detected in H-Net ({model.cfg.chunk_mode}): max_diff={max_diff}")
    return max_diff


# ── Deterministic Byte Shard & 200-Passage 4-Condition Eval Builder ──────────


def prepare_byte_data(
    data_dir: Path,
    byte_dir: Path,
    max_train_bytes: int = 180_000_000,
    n_eval_passages: int = 200,
    passage_target_bytes: int = 1900,
) -> dict[str, Any]:
    """Losslessly decode bpe-64k-ro70 shards into UTF-8 byte memmaps + 200-passage 4-condition eval suite."""
    import numpy as np
    from tokenizers import Tokenizer

    byte_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    nl_ids = tok.encode("\n").ids
    nl_id = int(nl_ids[-1]) if nl_ids else -1

    def _decode_memmap_to_bytes(bin_path: Path, out_bin: Path, byte_cap: int | None) -> tuple[int, int]:
        arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
        total_tok = len(arr)
        written = 0
        fffd_count = 0
        step = 262_144
        pos = 0
        with out_bin.open("wb") as fout:
            while pos < total_tok:
                end = min(total_tok, pos + step)
                if end < total_tok and nl_id >= 0:
                    # Align chunk split to newline token so UTF-8 codepoints never break mid-character
                    window = arr[max(pos + 1, end - 4096) : end]
                    hits = np.nonzero(window == nl_id)[0]
                    if len(hits) > 0:
                        end = max(pos + 1, end - 4096) + int(hits[-1]) + 1
                ids = arr[pos:end].astype(np.int64).tolist()
                text = tok.decode(ids, skip_special_tokens=False)
                fffd_count += text.count("\ufffd")
                raw = text.encode("utf-8")
                if byte_cap is not None and written + len(raw) > byte_cap:
                    # Trim cleanly on a newline byte boundary
                    rem = byte_cap - written
                    cut = raw.rfind(b"\n", 0, rem)
                    raw = raw[: cut + 1] if cut > 0 else raw[:rem]
                    fout.write(raw)
                    written += len(raw)
                    break
                fout.write(raw)
                written += len(raw)
                pos = end
        return written, fffd_count

    train_bin_out = byte_dir / "train_bytes.bin"
    val_bin_out = byte_dir / "val_bytes.bin"
    val_plain_out = byte_dir / "val_plain_bytes.bin"
    if train_bin_out.is_file() and train_bin_out.stat().st_size > 50_000_000:
        train_bytes, train_fffd = train_bin_out.stat().st_size, 0
    else:
        train_bytes, train_fffd = _decode_memmap_to_bytes(data_dir / "train.bin", train_bin_out, max_train_bytes)
    if val_bin_out.is_file() and val_bin_out.stat().st_size > 1_000_000:
        val_bytes, val_fffd = val_bin_out.stat().st_size, 0
    else:
        val_bytes, val_fffd = _decode_memmap_to_bytes(data_dir / "val.bin", val_bin_out, None)
    if val_plain_out.is_file() and val_plain_out.stat().st_size > 1_000_000:
        val_plain_bytes, plain_fffd = val_plain_out.stat().st_size, 0
    else:
        val_plain_bytes, plain_fffd = _decode_memmap_to_bytes(data_dir / "val_plain.bin", val_plain_out, None)

    # Build 200 clean held-out Romanian passages (each <= 1,980 UTF-8 bytes) from val_bytes.bin
    val_raw = val_bin_out.read_bytes()
    val_text = val_raw.decode("utf-8", errors="replace")
    passages: list[dict[str, str]] = []
    # Stride evenly across val_text so all 200 passages span the entire held-out validation split
    n_candidates = n_eval_passages * 4
    stride = max(passage_target_bytes + 400, (len(val_text) - 4000) // max(1, n_candidates))
    for i in range(n_candidates):
        if len(passages) >= n_eval_passages:
            break
        start = i * stride
        if start + passage_target_bytes >= len(val_text):
            break
        # Align start to newline or sentence boundary
        nl_pos = val_text.find("\n", start, start + 3000)
        if nl_pos != -1:
            p_start = nl_pos + 1
        else:
            dot_pos = val_text.find(". ", start, start + 3000)
            if dot_pos == -1:
                continue
            p_start = dot_pos + 2
        # Accumulate characters until UTF-8 byte length is close to passage_target_bytes (strictly <= 1980 bytes)
        chunk = val_text[p_start : p_start + passage_target_bytes]
        while len(chunk.encode("utf-8")) > 1980:
            chunk = chunk[:-40]
        # Trim to last whitespace/newline for clean passage boundary
        last_sp = max(chunk.rfind("\n"), chunk.rfind(" "))
        if last_sp > 800:
            chunk = chunk[:last_sp].strip()
        if len(chunk.encode("utf-8")) < 600 or "\ufffd" in chunk:
            continue
        ced = corrupt_cedillas(chunk)
        typ = corrupt_char_swaps(chunk, rate=0.05, seed=20270104 + len(passages))
        pln = strip_ro_diacritics(chunk)
        assert len(ced.encode("utf-8")) == len(chunk.encode("utf-8"))
        assert len(typ.encode("utf-8")) == len(chunk.encode("utf-8"))
        passages.append({"id": f"val_{len(passages):03d}", "clean": chunk, "plain": pln, "cedilla": ced, "typo": typ})

    assert len(passages) == n_eval_passages, f"Only extracted {len(passages)}/{n_eval_passages} passages"
    (byte_dir / "eval_200_passages.json").write_text(json.dumps(passages, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compute exact BPE-64k token inflation stats on the 200 passages
    bpe_stats: dict[str, dict[str, float]] = {}
    for cond in ("clean", "plain", "cedilla", "typo"):
        tot_b = sum(len(p[cond].encode("utf-8")) for p in passages)
        tot_t = sum(len(tok.encode(p[cond]).ids) for p in passages)
        bpe_stats[cond] = {
            "total_utf8_bytes": tot_b,
            "total_bpe64k_tokens": tot_t,
            "bytes_per_token": round(tot_b / max(1, tot_t), 4),
        }

    meta = {
        "source_data_dir": str(data_dir),
        "train_bytes": train_bytes,
        "train_fffd": train_fffd,
        "val_bytes": val_bytes,
        "val_fffd": val_fffd,
        "val_plain_bytes": val_plain_bytes,
        "val_plain_fffd": plain_fffd,
        "n_eval_passages": len(passages),
        "eval_200_bpe64k_stats": bpe_stats,
    }
    (byte_dir / "byte_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


# ── Exact Passage-Level 4-Condition Evaluation (Byte Models & BPE-64k) ──────


def evaluate_passages_byte_model(model: Any, passages: list[dict[str, str]], device: Any) -> dict[str, Any]:
    """Evaluate a byte-level H-Net on all 4 conditions using exact -log2 P(passage | '\\n') / N_bytes."""
    import torch
    import torch.nn.functional as F

    model.eval()
    results: dict[str, Any] = {}
    with torch.no_grad():
        for cond in ("clean", "plain", "cedilla", "typo"):
            total_nats = 0.0
            total_bytes = 0
            total_chunks = 0
            total_mid_utf8 = 0
            total_non_zero_b = 0
            for p in passages:
                raw = p[cond].encode("utf-8")
                seq = b"\n" + raw
                ids = torch.tensor(list(seq), dtype=torch.long, device=device).unsqueeze(0)
                x = ids[:, :-1]
                y = ids[:, 1:]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits, _, _, st = model(x, return_routing=True)
                ce_sum = float(F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1), reduction="sum").item())
                total_nats += ce_sum
                total_bytes += len(raw)
                b_flags = st["b"][0].tolist()
                total_chunks += int(sum(1 for f in b_flags if f))
                # Alignment of b_flags[i] corresponds to input byte seq[i] (raw starts at seq[1])
                for idx in range(1, len(b_flags)):
                    if b_flags[idx]:
                        total_non_zero_b += 1
                        if 0x80 <= seq[idx] <= 0xBF:
                            total_mid_utf8 += 1
            bpb = total_nats / (max(1, total_bytes) * math.log(2))
            results[cond] = {
                "bpb": round(bpb, 4),
                "nats_per_byte": round(total_nats / max(1, total_bytes), 5),
                "total_bytes": total_bytes,
                "bpic": round(total_bytes / max(1, total_chunks), 3),
                "mid_utf8_split_pct": round((100.0 * total_mid_utf8) / max(1, total_non_zero_b), 3),
            }
    model.train()
    return results


def evaluate_passages_bpe_model(model: Any, tok: Any, passages: list[dict[str, str]], device: Any) -> dict[str, Any]:
    """Evaluate a tokenized bpe-64k-ro70 model on exact -log2 P(passage | '\\n') / N_utf8_bytes."""
    import torch
    import torch.nn.functional as F

    model.eval()
    nl_ids = tok.encode("\n").ids
    assert len(nl_ids) >= 1
    bos_id = nl_ids[-1]
    max_seq = model.cfg.seq_len
    results: dict[str, Any] = {}
    with torch.no_grad():
        for cond in ("clean", "plain", "cedilla", "typo"):
            total_nats = 0.0
            total_bytes = 0
            total_tokens = 0
            for p in passages:
                text = p[cond]
                raw = text.encode("utf-8")
                t_ids = tok.encode(text).ids
                if len(t_ids) >= max_seq:
                    t_ids = t_ids[: max_seq - 1]
                    raw = tok.decode(t_ids, skip_special_tokens=False).encode("utf-8")
                seq = [bos_id] + t_ids
                ids = torch.tensor(seq, dtype=torch.long, device=device).unsqueeze(0)
                x = ids[:, :-1]
                y = ids[:, 1:]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits, _, _ = model(x)
                ce_sum = float(
                    F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item()
                )
                total_nats += ce_sum
                total_bytes += len(raw)
                total_tokens += len(t_ids)
            bpb = total_nats / (max(1, total_bytes) * math.log(2))
            results[cond] = {
                "bpb": round(bpb, 4),
                "nats_per_byte": round(total_nats / max(1, total_bytes), 5),
                "total_bytes": total_bytes,
                "total_tokens": total_tokens,
                "bytes_per_token": round(total_bytes / max(1, total_tokens), 3),
            }
    model.train()
    return results


def inspect_romanian_boundaries(model: Any, device: Any) -> list[dict[str, Any]]:
    """Record byte-level boundary probabilities p_t and segmented chunks on curated Romanian probes."""
    import torch

    model.eval()
    out: list[dict[str, Any]] = []
    with torch.no_grad():
        for item in DIAGNOSTIC_RO_SENTENCES:
            raw = item["text"].encode("utf-8")
            x = torch.tensor(list(raw), dtype=torch.long, device=device).unsqueeze(0)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, _, _, st = model(x, return_routing=True)
            probs = [round(float(v), 4) for v in st["p"][0].tolist()]
            flags = [int(v) for v in st["b"][0].tolist()]
            chunks: list[str] = []
            cur = bytearray()
            for byte_val, flag in zip(raw, flags):
                if flag and cur:
                    chunks.append(cur.decode("utf-8", errors="replace"))
                    cur = bytearray()
                cur.append(byte_val)
            if cur:
                chunks.append(cur.decode("utf-8", errors="replace"))
            split_stats = compute_utf8_split_stats(raw, flags)
            out.append(
                {
                    "id": item["id"],
                    "label": item["label"],
                    "text": item["text"],
                    "bytes_hex": [f"{b:02x}" for b in raw],
                    "probs": probs,
                    "boundaries": flags,
                    "chunks": chunks,
                    "stats": split_stats,
                }
            )
    model.train()
    return out


# ── Training Loops (H-Net Byte Arms + Matched-Byte BPE-64k Reference) ───────


def train_hnet_arm(
    chunk_mode: str,
    byte_dir: Path,
    out_json: Path,
    steps: int = 3600,
    seq_len_bytes: int = 2048,
    batch_size: int = 16,
    grad_accum: int = 4,
    lr: float = 6e-4,
    weight_decay: float = 0.1,
    eval_interval: int = 600,
    eval_batches: int = 20,
    seed: int = 42,
    eval_seed: int = 10042,
    compile_model: bool = True,
) -> dict[str, Any]:
    import numpy as np
    import torch

    train_arr = np.memmap(byte_dir / "train_bytes.bin", dtype=np.uint8, mode="r")
    val_arr = np.memmap(byte_dir / "val_bytes.bin", dtype=np.uint8, mode="r")
    val_plain_arr = np.memmap(byte_dir / "val_plain_bytes.bin", dtype=np.uint8, mode="r")
    passages = json.loads((byte_dir / "eval_200_passages.json").read_text(encoding="utf-8"))

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")
    cfg = default_hnet_config(chunk_mode=chunk_mode, seq_len_bytes=seq_len_bytes)
    model = build_hnet_byte_model(cfg).to(device)
    causal_diff = verify_byte_causal_invariance(model, seq_len=48, cut=21)
    arm_name = f"hnet_{chunk_mode}"
    print(
        f"[{arm_name}(s={seed})] params={model.param_count():,} causal_diff={causal_diff:.2e} (PASS)",
        flush=True,
    )
    if compile_model:
        model.compile_submodules()

    param_groups = model.split_param_groups(lr=lr, weight_decay=weight_decay)
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=True)

    def _sample(arr: np.memmap, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        starts = rng.integers(0, len(arr) - seq_len_bytes - 1, size=batch_size)
        x_np = np.stack([arr[s : s + seq_len_bytes] for s in starts]).astype(np.int64)
        y_np = np.stack([arr[s + 1 : s + 1 + seq_len_bytes] for s in starts]).astype(np.int64)
        return (
            torch.from_numpy(x_np).to(device, non_blocking=True),
            torch.from_numpy(y_np).to(device, non_blocking=True),
        )

    @torch.no_grad()
    def _eval_window(arr: np.memmap) -> tuple[float, float, float]:
        model.eval()
        erng = np.random.default_rng(eval_seed)
        tot_ce = 0.0
        tot_f = 0.0
        tot_g = 0.0
        for _ in range(eval_batches):
            x, y = _sample(arr, erng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, _, ce, st = model(x, y)
            tot_ce += float(ce.item())
            tot_f += st["f_boundary"]
            tot_g += st["g_prob"]
        model.train()
        return tot_ce / eval_batches, tot_f / eval_batches, tot_g / eval_batches

    train_rng = np.random.default_rng(seed)
    warmup = max(1, int(steps * 0.05))
    bytes_per_step = batch_size * grad_accum * seq_len_bytes
    history: list[dict[str, Any]] = []
    best_val_bpb = float("inf")
    best_step = 0
    t_start = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        base_lr = lr * (step / warmup) if step <= warmup else lr
        for pg in opt.param_groups:
            pg["lr"] = base_lr * pg["lr_mult"]
        opt.zero_grad(set_to_none=True)
        ce_accum = 0.0
        f_accum = 0.0
        g_accum = 0.0
        rl_accum = 0.0
        for _ in range(grad_accum):
            x, y = _sample(train_arr, train_rng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss, ce, st = model(x, y)
            (loss / grad_accum).backward()
            ce_accum += float(ce.item()) / grad_accum
            f_accum += st["f_boundary"] / grad_accum
            g_accum += st["g_prob"] / grad_accum
            rl_accum += st["ratio_loss"] / grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % eval_interval == 0 or step == steps:
            val_ce, val_f, val_g = _eval_window(val_arr)
            plain_ce, _, _ = _eval_window(val_plain_arr)
            val_bpb = round(val_ce / math.log(2), 4)
            plain_bpb = round(plain_ce / math.log(2), 4)
            elapsed = time.perf_counter() - t_start
            bytes_s = round((step * bytes_per_step) / max(1e-6, elapsed), 1)
            bpic = round(1.0 / max(1e-6, val_f), 3)
            if val_bpb < best_val_bpb:
                best_val_bpb = val_bpb
                best_step = step
            rec = {
                "step": step,
                "bytes_seen": step * bytes_per_step,
                "train_bpb": round(ce_accum / math.log(2), 4),
                "val_bpb": val_bpb,
                "val_plain_bpb": plain_bpb,
                "val_f_boundary": round(val_f, 4),
                "val_g_prob": round(val_g, 4),
                "val_bpic": bpic,
                "train_ratio_loss": round(rl_accum, 4),
                "bytes_per_sec": bytes_s,
                "elapsed_sec": round(elapsed, 2),
            }
            history.append(rec)
            print(
                f"[{arm_name}(s={seed})] step {step:4d}/{steps} | val_bpb={val_bpb:.4f} plain={plain_bpb:.4f} "
                f"| bpic={bpic:.2f} (F={val_f:.3f}, G={val_g:.3f}) | {bytes_s:,.0f} B/s | {elapsed:.0f}s",
                flush=True,
            )

    total_elapsed = round(time.perf_counter() - t_start, 2)
    passages_eval = evaluate_passages_byte_model(model, passages, device)
    boundary_probes = inspect_romanian_boundaries(model, device)
    final_rec = history[-1]
    summary = {
        "arm": arm_name,
        "chunk_mode": chunk_mode,
        "tokenizer": "none (raw UTF-8 bytes, vocab=256)",
        "gpu": torch.cuda.get_device_name(0),
        "config": asdict(cfg),
        "params": model.param_count(),
        "flops_mflops_per_byte": analytical_hnet_flops_per_byte(cfg, final_rec["val_bpic"]),
        "kv_state_mb_8k_c16": analytical_hnet_kv_state_mb(cfg, int(8192 * 3.7636), 16, final_rec["val_bpic"]),
        "causal_invariance_max_diff": round(causal_diff, 8),
        "steps": steps,
        "bytes_seen": steps * bytes_per_step,
        "schedule": "constant",
        "lr": lr,
        "outer_lr_mult": cfg.outer_lr_mult,
        "weight_decay": weight_decay,
        "seed": seed,
        "eval_seed": eval_seed,
        "best_step": best_step,
        "best_val_bpb": best_val_bpb,
        "final_val_bpb": final_rec["val_bpb"],
        "final_plain_bpb": final_rec["val_plain_bpb"],
        "final_bpic": final_rec["val_bpic"],
        "avg_bytes_per_sec": round((steps * bytes_per_step) / max(1e-6, total_elapsed), 1),
        "elapsed_sec": total_elapsed,
        "eval_200_passages": passages_eval,
        "boundary_probes": boundary_probes,
        "history": history,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    del model, opt
    torch.cuda.empty_cache()
    return summary


def train_bpe_reference(
    data_dir: Path,
    byte_dir: Path,
    out_json: Path,
    bytes_budget: int = 471_859_200,
    lr: float = 6e-4,
    weight_decay: float = 0.1,
    batch_size: int = 8,
    grad_accum: int = 4,
    eval_interval: int = 600,
    eval_batches: int = 25,
    seed: int = 42,
    eval_seed: int = 10042,
    compile_model: bool = True,
) -> dict[str, Any]:
    """Train bpe-64k-ro70 Hybrid-ShortConv on exact matched UTF-8 bytes & score 4-condition 200 passages."""
    import sys

    import numpy as np
    import torch
    from tokenizers import Tokenizer

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from arch_proxy_ablation import (  # noqa: E402
        analytical_active_param_count,
        analytical_kv_state_mb,
        build_torch_model,
        default_arch_config,
        verify_causal_invariance,
    )

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    bpt_ro = float(manifest["val"]["bytes_per_token"])
    bpt_plain = float(manifest["val_plain"]["bytes_per_token"])
    train_arr = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_arr = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    val_plain_arr = np.memmap(data_dir / "val_plain.bin", dtype=np.uint16, mode="r")
    passages = json.loads((byte_dir / "eval_200_passages.json").read_text(encoding="utf-8"))

    seq_len = 1024
    tokens_per_step = batch_size * grad_accum * seq_len
    bytes_per_step = tokens_per_step * bpt_ro
    steps = max(1, int(round(bytes_budget / bytes_per_step)))

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")
    cfg = default_arch_config("hybrid_shortconv_gqa", vocab_size=tok.get_vocab_size(), seq_len=seq_len)
    base_model = build_torch_model(cfg).to(device)
    causal_diff = verify_causal_invariance(base_model, seq_len=32, cut=16)
    print(
        f"[bpe64k_shortconv(s={seed})] params={base_model.param_count():,} steps={steps} "
        f"(~{int(steps * bytes_per_step):,} bytes) causal_diff={causal_diff:.2e} (PASS)",
        flush=True,
    )
    model = torch.compile(base_model) if compile_model else base_model
    decay_p = [p for _, p in base_model.named_parameters() if p.dim() >= 2]
    nodecay_p = [p for _, p in base_model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
        fused=True,
    )

    def _sample(arr: np.memmap, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        starts = rng.integers(0, len(arr) - seq_len - 1, size=batch_size)
        x_np = np.stack([arr[s : s + seq_len] for s in starts]).astype(np.int64)
        y_np = np.stack([arr[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
        return (
            torch.from_numpy(x_np).to(device, non_blocking=True),
            torch.from_numpy(y_np).to(device, non_blocking=True),
        )

    @torch.no_grad()
    def _eval(arr: np.memmap) -> float:
        model.eval()
        erng = np.random.default_rng(eval_seed)
        tot = 0.0
        for _ in range(eval_batches):
            x, y = _sample(arr, erng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, _, ce = model(x, y)
            tot += float(ce.item())
        model.train()
        return tot / eval_batches

    train_rng = np.random.default_rng(seed)
    warmup = max(1, int(steps * 0.05))
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        cur_lr = lr * (step / warmup) if step <= warmup else lr
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        ce_accum = 0.0
        for _ in range(grad_accum):
            x, y = _sample(train_arr, train_rng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss, ce = model(x, y)
            (loss / grad_accum).backward()
            ce_accum += float(ce.item()) / grad_accum
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % eval_interval == 0 or step == steps:
            val_ce = _eval(val_arr)
            plain_ce = _eval(val_plain_arr)
            val_bpb = round((val_ce / bpt_ro) / math.log(2), 4)
            plain_bpb = round((plain_ce / bpt_plain) / math.log(2), 4)
            elapsed = time.perf_counter() - t_start
            bytes_s = round((step * bytes_per_step) / max(1e-6, elapsed), 1)
            rec = {
                "step": step,
                "tokens_seen": step * tokens_per_step,
                "bytes_seen": int(round(step * bytes_per_step)),
                "val_bpb": val_bpb,
                "val_plain_bpb": plain_bpb,
                "bytes_per_sec": bytes_s,
                "elapsed_sec": round(elapsed, 2),
            }
            history.append(rec)
            print(
                f"[bpe64k_shortconv(s={seed})] step {step:4d}/{steps} | val_bpb={val_bpb:.4f} plain={plain_bpb:.4f} "
                f"| {bytes_s:,.0f} B/s | {elapsed:.0f}s",
                flush=True,
            )

    total_elapsed = round(time.perf_counter() - t_start, 2)
    passages_eval = evaluate_passages_bpe_model(base_model, tok, passages, device)
    final_rec = history[-1]
    summary = {
        "arm": "bpe64k_shortconv",
        "chunk_mode": "bpe_64k",
        "tokenizer": "RO-native bpe-64k-ro70 (vocab=64000)",
        "gpu": torch.cuda.get_device_name(0),
        "config": asdict(cfg),
        "params": base_model.param_count(),
        "active_params": analytical_active_param_count(cfg),
        "flops_mflops_per_byte": round((2.0 * base_model.param_count() / bpt_ro) / 1e6, 2),
        "kv_state_mb_8k_c16": analytical_kv_state_mb(cfg, 8192, 16),
        "causal_invariance_max_diff": round(causal_diff, 8),
        "steps": steps,
        "tokens_seen": steps * tokens_per_step,
        "bytes_seen": int(round(steps * bytes_per_step)),
        "schedule": "constant",
        "lr": lr,
        "weight_decay": weight_decay,
        "seed": seed,
        "eval_seed": eval_seed,
        "final_val_bpb": final_rec["val_bpb"],
        "final_plain_bpb": final_rec["val_plain_bpb"],
        "final_bpic": round(bpt_ro, 3),
        "avg_bytes_per_sec": round((steps * bytes_per_step) / max(1e-6, total_elapsed), 1),
        "elapsed_sec": total_elapsed,
        "eval_200_passages": passages_eval,
        "history": history,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    del model, base_model, opt
    torch.cuda.empty_cache()
    return summary


# ── Publication SVG Renderers & Report Aggregator ────────────────────────────


def render_hnet_bpb_robustness_svg(arms: list[dict[str, Any]]) -> str:
    """Two-panel Qwen-style chart: (Left) 4-condition Romanian passage bpb; (Right) Degradation Δbpb vs Clean RO."""
    w, h = 980, 140 + len(arms) * 80
    arm_labels = {
        "bpe64k_shortconv": "BPE-64k Hybrid-ShortConv (124.5M)",
        "hnet_dynamic": "H-Net Dynamic (6)-DC (89.6M, Byte)",
        "hnet_space": "H-Net Space Delimiter (89.3M, Byte)",
        "hnet_pool": "H-Net Fixed Pool k=6 (89.3M, Byte)",
    }
    conds = [
        ("clean", "Clean RO", "url(#qwenViolet)"),
        ("plain", "Plain ASCII", "url(#qwenSky)"),
        ("cedilla", "Cedilla (ş/ţ)", "#8b5cf6"),
        ("typo", "5% Char Typos", "url(#qwenCoral)"),
    ]
    all_bpbs = [
        float(a["eval_200_passages"][c]["bpb"])
        for a in arms
        for c, _, _ in conds
        if c in a.get("eval_200_passages", {})
    ]
    max_bpb = max(all_bpbs, default=2.0) * 1.06

    all_deltas = [
        float(a["eval_200_passages"][c]["bpb"]) - float(a["eval_200_passages"]["clean"]["bpb"])
        for a in arms
        for c in ("plain", "cedilla", "typo")
        if c in a.get("eval_200_passages", {}) and "clean" in a.get("eval_200_passages", {})
    ]
    max_delta = max(max(all_deltas, default=0.5), 0.1) * 1.15

    defs = """  <defs>
    <linearGradient id="qwenViolet" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#615ced"/><stop offset="100%" stop-color="#8b7cf6"/></linearGradient>
    <linearGradient id="qwenSky" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0ea5e9"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>
    <linearGradient id="qwenCoral" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#f43f5e"/><stop offset="100%" stop-color="#fb7185"/></linearGradient>
  </defs>"""
    parts = [
        f'  <text x="{w / 2:.1f}" y="30" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">Tokenizer-Free H-Net vs BPE-64k on 200 Held-Out Romanian Passages (Exact bpb ↓)</text>',
        f'  <text x="{w / 2:.1f}" y="49" text-anchor="middle" font-size="11.5" fill="#64748b">Matched UTF-8 byte budget · Left: Absolute bpb across 4 conditions · Right: Corruption Penalty Δbpb vs Clean RO</text>',
    ]
    cond_widths = [18.0 + len(clbl) * 6.8 for _, clbl, _ in conds]
    gap = 28.0
    lx = (w - (sum(cond_widths) + gap * max(0, len(conds) - 1))) / 2.0
    for (_, clbl, col), cw in zip(conds, cond_widths):
        parts.append(
            f'  <rect x="{lx:.1f}" y="60" width="10" height="10" rx="2.5" fill="{col}"/>'
            f'<text x="{lx + 15:.1f}" y="69" font-size="10.5" fill="#334155">{html.escape(clbl)}</text>'
        )
        lx += cw + gap
    parts.append(f'  <line x1="500" y1="80" x2="500" y2="{h - 24}" stroke="#e2e8f0"/>')

    for idx, a in enumerate(arms):
        y0 = 92 + idx * 80
        lbl = arm_labels.get(a["arm"], a["arm"])
        p_eval = a.get("eval_200_passages", {})
        clean_bpb = float(p_eval.get("clean", {}).get("bpb", 0.0))
        parts.append(
            f'  <text x="22" y="{y0}" font-size="11.5" font-weight="700" fill="#0f172a">{html.escape(lbl)}</text>'
            f'<text x="518" y="{y0}" font-size="11.5" font-weight="700" fill="#0f172a">{html.escape(lbl)} (Δbpb vs Clean)</text>'
        )
        for ci, (ckey, clbl, col) in enumerate(conds):
            val = float(p_eval.get(ckey, {}).get("bpb", 0.0))
            by = y0 + 8 + ci * 14
            bw = max(6.0, (val / max(1e-6, max_bpb)) * 255.0)
            parts.append(
                f'  <rect x="22" y="{by}" width="{bw:.1f}" height="11" rx="3" fill="{col}"/>'
                f'<text x="{28 + bw:.1f}" y="{by + 9}" font-size="9.5" fill="#334155">{val:.4f} ({html.escape(clbl)})</text>'
            )
            if ckey != "clean":
                delta = val - clean_bpb
                dw = max(4.0, (max(0.0, delta) / max(1e-6, max_delta)) * 265.0)
                dy = y0 + 12 + (ci - 1) * 18
                parts.append(
                    f'  <rect x="518" y="{dy}" width="{dw:.1f}" height="13" rx="3" fill="{col}"/>'
                    f'<text x="{524 + dw:.1f}" y="{dy + 10}" font-size="9.5" font-weight="600" fill="#0f172a">{delta:+.4f} bpb ({html.escape(clbl)})</text>'
                )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'font-family="Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif">\n'
        f"{defs}\n"
        f'  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" fill="#ffffff" stroke="#e5e7eb"/>\n'
        + "\n".join(parts)
        + f'\n  <text x="{w - 18}" y="{h - 10}" text-anchor="end" font-size="9.5" fill="#94a3b8">ursuciprian/rai-lab · Apache 2.0</text>\n</svg>\n'
    )


def render_hnet_chunk_boundaries_svg(
    dynamic_arm: dict[str, Any], byte_arms: list[dict[str, Any]]
) -> str:
    """Qwen-style visualization of learned H-Net dynamic boundary probabilities p_t on Romanian + mid-UTF8 split rates."""
    probes = dynamic_arm.get("boundary_probes", [])[:3]
    w = 980
    h = 160 + len(probes) * 86 + max(1, len(byte_arms)) * 28
    parts = [
        f'  <text x="{w / 2:.1f}" y="30" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">Learned H-Net Dynamic Chunk Boundaries on Raw Romanian UTF-8 Bytes</text>',
        f'  <text x="{w / 2:.1f}" y="49" text-anchor="middle" font-size="11.5" fill="#64748b">Violet bars = boundary probability p_t ≥ 0.5 (selected chunk boundary b_t=1) · Slate = p_t &lt; 0.5 · Segments below</text>',
    ]

    y = 74
    for pr in probes:
        probs = pr.get("probs", [])
        flags = pr.get("boundaries", [])
        chunks = pr.get("chunks", [])
        st = pr.get("stats", {})
        parts.append(
            f'  <text x="22" y="{y}" font-size="11.5" font-weight="700" fill="#0f172a">'
            f'{html.escape(pr.get("label", pr["id"]))} '
            f'<tspan font-weight="400" fill="#64748b">(BPIC={st.get("bpic", 0):.2f} B/chunk · mid-UTF8 splits={st.get("mid_utf8_split_pct", 0):.1f}%)</tspan></text>'
        )
        plot_x, plot_w, bar_h = 22.0, 936.0, 32.0
        n_b = max(1, len(probs))
        step_x = plot_w / n_b
        base_y = y + 40.0
        parts.append(f'  <line x1="{plot_x}" y1="{base_y}" x2="{plot_x + plot_w}" y2="{base_y}" stroke="#cbd5e1"/>')
        parts.append(
            f'  <line x1="{plot_x}" y1="{base_y - bar_h * 0.5:.1f}" x2="{plot_x + plot_w}" '
            f'y2="{base_y - bar_h * 0.5:.1f}" stroke="#eef0f6" stroke-dasharray="3,3"/>'
        )
        for bi, (pv, bf) in enumerate(zip(probs, flags)):
            bh = max(1.5, float(pv) * bar_h)
            bx = plot_x + bi * step_x
            bw = max(1.5, step_x - 1.0)
            col = "#615ced" if bf else "#cbd5e1"
            parts.append(
                f'  <rect x="{bx:.1f}" y="{base_y - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="1" fill="{col}"/>'
            )
        seg_str = " | ".join(chunks)
        if len(seg_str) > 125:
            seg_str = seg_str[:122] + "..."
        parts.append(
            f'  <text x="22" y="{y + 58}" font-size="10" fill="#334155" font-family="ui-monospace,SFMono-Regular,monospace">'
            f'{html.escape(seg_str)}</text>'
        )
        y += 86

    parts.append(f'  <line x1="22" y1="{y}" x2="918" y2="{y}" stroke="#e2e8f0"/>')
    y += 22
    parts.append(
        f'  <text x="22" y="{y}" font-size="12" font-weight="700" fill="#0f172a">'
        f'UTF-8 Multi-Byte Diacritic Integrity on 200 Clean Romanian Passages (% Boundaries Splitting Inside ă/â/î/ș/ț)</text>'
    )
    y += 14
    max_split = max(
        (float(a.get("eval_200_passages", {}).get("clean", {}).get("mid_utf8_split_pct", 0.0)) for a in byte_arms),
        default=10.0,
    )
    max_split = max(max_split, 1.0)
    col_map = {"hnet_dynamic": "#615ced", "hnet_space": "#10b981", "hnet_pool": "#f43f5e"}
    for a in byte_arms:
        cl = a.get("eval_200_passages", {}).get("clean", {})
        sp = float(cl.get("mid_utf8_split_pct", 0.0))
        bpic = float(cl.get("bpic", a.get("final_bpic", 0.0)))
        bw = max(5.0, (sp / max_split) * 440.0)
        parts.append(
            f'  <text x="215" y="{y + 13}" text-anchor="end" font-size="11" font-weight="600" fill="#0f172a">{html.escape(a["arm"])}</text>'
            f'<rect x="225" y="{y + 2}" width="{bw:.1f}" height="14" rx="3" fill="{col_map.get(a["arm"], "#94a3b8")}"/>'
            f'<text x="{233 + bw:.1f}" y="{y + 13}" font-size="10.5" fill="#334155">{sp:.2f}% mid-UTF8 splits · BPIC={bpic:.2f} B/chunk</text>'
        )
        y += 28

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'font-family="Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif">\n'
        f'  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" fill="#ffffff" stroke="#e5e7eb"/>\n'
        + "\n".join(parts)
        + f'\n  <text x="{w - 18}" y="{h - 10}" text-anchor="end" font-size="9.5" fill="#94a3b8">ursuciprian/rai-lab · Apache 2.0</text>\n</svg>\n'
    )


def aggregate_hnet_results(res_dir: Path) -> None:
    """Aggregate H-Net & BPE-64k summary JSONs into Markdown report + 2 publication SVGs."""
    all_runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(res_dir.glob("*_summary.json"))]
    if not all_runs:
        raise FileNotFoundError(f"No *_summary.json found in {res_dir}")

    order = ["bpe64k_shortconv", "hnet_dynamic", "hnet_space", "hnet_pool"]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in all_runs:
        grouped.setdefault(r["arm"], []).append(r)

    summary_arms: list[dict[str, Any]] = []
    for arm in order:
        runs = grouped.get(arm, [])
        if not runs:
            continue
        rep = dict(runs[0])
        rep["n_seeds"] = len(runs)
        rep["seeds"] = [r["seed"] for r in runs]
        # Average 200-passage metrics across seeds if multi-seed
        avg_eval: dict[str, dict[str, Any]] = {}
        for cond in ("clean", "plain", "cedilla", "typo"):
            vals = [r["eval_200_passages"][cond]["bpb"] for r in runs if cond in r.get("eval_200_passages", {})]
            if not vals:
                continue
            entry = dict(runs[0]["eval_200_passages"][cond])
            entry["bpb"] = round(statistics.mean(vals), 4)
            entry["bpb_std"] = round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0
            avg_eval[cond] = entry
        rep["eval_200_passages"] = avg_eval
        rep["final_val_bpb"] = round(statistics.mean([r["final_val_bpb"] for r in runs]), 4)
        rep["final_val_bpb_std"] = round(statistics.stdev([r["final_val_bpb"] for r in runs]), 4) if len(runs) > 1 else 0.0
        rep["final_bpic"] = round(statistics.mean([r["final_bpic"] for r in runs]), 3)
        summary_arms.append(rep)

    svg_bpb = render_hnet_bpb_robustness_svg(summary_arms)
    (res_dir / "hnet_bpb_and_robustness_chart.svg").write_text(svg_bpb, encoding="utf-8")

    byte_arms = [a for a in summary_arms if a["arm"].startswith("hnet_")]
    dyn_arm = next((a for a in summary_arms if a["arm"] == "hnet_dynamic"), byte_arms[0] if byte_arms else summary_arms[0])
    svg_bounds = render_hnet_chunk_boundaries_svg(dyn_arm, byte_arms)
    (res_dir / "hnet_romanian_chunk_boundaries.svg").write_text(svg_bounds, encoding="utf-8")

    # Build Markdown Report
    bpe_ref = next((a for a in summary_arms if a["arm"] == "bpe64k_shortconv"), None)
    bytes_seen = summary_arms[0].get("bytes_seen", 0)
    lines = [
        "# Tokenizer-Free H-Net (`arXiv:2507.07955`) Byte-Level Ablation on Romanian",
        "",
        "## What Is Tested, Arm Roles & Engineering Decision",
        "",
        f"- **Task:** Controlled matched-byte (`~{bytes_seen / 1e6:.1f}M` UTF-8 bytes of `rowiki-20251229`, losslessly decoded with `0` `U+FFFD` artifacts) pretraining comparison between a subword BPE baseline and 3 tokenizer-free `1-Stage` byte-level `H-Net` architectures (`vocab=256`, `89.3M–89.6M` params, `4+4` causal `GatedShortConv` outer byte layers + `12L-768d` Full-GQA main backbone, strict byte-level causal invariance `max_diff = 0.00e+00`), evaluated in universal **bits-per-UTF-8-byte (`bpb`)** on the exact same `200` held-out Romanian passages under 4 conditions (`Clean RO`, `Plain ASCII`, `Legacy Cedilla ş/ţ`, and `5% Char-Swap Typos`).",
        "- **Why all 4 arms are included:**",
        "  1. **`bpe64k_shortconv` (`RO-Native BPE Reference`):** `124.5M`-param `2:1 Hybrid-ShortConv` baseline with `bpe-64k-ro70` (`ADR 0001`/`0002`) — the subword standard to compare against.",
        "  2. **`hnet_dynamic` (`Learned (6)-DC`):** End-to-end learned cosine boundary router + ratio loss + causal EMA smoothing + STE upsampler (`2` seeds).",
        "  3. **`hnet_space` (`Whitespace/Punctuation Control`):** Deterministic UTF-8 delimiter chunking control showing whether learned routing beats hand-crafted word splitting.",
        "  4. **`hnet_pool` (`Fixed k=6 Stride Control`):** Non-adaptive pooling baseline isolating the gain from content-aware boundaries.",
        "- **What this fixes / drives (`ADR 0004`):** Quantifies exact Romanian clean `bpb`, noise robustness, and UTF-8 diacritic boundary integrity at `~90M–125M` scale, keeping `bpe-64k-ro70 + NFC/cedilla normalizer` as the primary `1B–3B` serving track while establishing `2-Stage (3,3)-DC + ro_nfc_cedilla_normalize_bytes` (`results/hnet_2stage/HNET_2STAGE_PREHOOK_REPORT.md`) as the byte-level research track.",
        "",
        "![H-Net vs BPE-64k 4-Condition Romanian Passage bpb and Robustness](hnet_bpb_and_robustness_chart.svg)",
        "",
        "## 1. Matched-Byte 200-Passage Romanian Evaluation (`Clean`, `Plain`, `Cedilla`, `5% Typos`)",
        "",
        "All models are scored on the **exact same 200 held-out Romanian passages** using true passage-level bits-per-byte: `bpb = -log2 P(passage | '\\n') / N_utf8_bytes` (so BPE token fragmentation under cedillas or typos is penalized accurately with zero denominator bias).",
        "",
        "| Arm | Tokenizer | Params | Seeds | BPIC (`B/chunk`) | Clean RO `bpb` ↓ | Plain ASCII `bpb` (`Δ`) | Cedilla `ş/ţ` `bpb` (`Δ`) | 5% Char Typo `bpb` (`Δ`) | Mid-UTF8 Splits |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in summary_arms:
        ev = a["eval_200_passages"]
        cl = ev["clean"]["bpb"]
        pl = ev["plain"]["bpb"]
        cd = ev["cedilla"]["bpb"]
        ty = ev["typo"]["bpb"]
        sd_s = f" ±{ev['clean']['bpb_std']:.4f}" if a.get("n_seeds", 1) > 1 else ""
        mid_s = f"{ev['clean'].get('mid_utf8_split_pct', 0.0):.2f}%" if a["arm"].startswith("hnet_") else "0.00% (BPE)"
        tok_disp = str(a["tokenizer"]).replace("pax ", "RO-native ").replace("Pax ", "RO-native ")
        lines.append(
            f"| `{a['arm']}` | {tok_disp} | {a['params'] / 1e6:.1f}M | `{a['n_seeds']}` | "
            f"{a['final_bpic']:.2f} | **{cl:.4f}**{sd_s} | {pl:.4f} (`{pl - cl:+.4f}`) | "
            f"{cd:.4f} (`{cd - cl:+.4f}`) | {ty:.4f} (`{ty - cl:+.4f}`) | {mid_s} |"
        )

    lines.extend(
        [
            "",
            "## 2. Learned Dynamic Chunking on Romanian Clitics, Morphology & Multi-Byte UTF-8 Diacritics",
            "",
            "![Learned H-Net Dynamic Chunk Boundaries on Romanian](hnet_romanian_chunk_boundaries.svg)",
            "",
        ]
    )
    for pr in dyn_arm.get("boundary_probes", []):
        st = pr.get("stats", {})
        seg = " `|` ".join(pr.get("chunks", []))
        lines.append(
            f"- **{pr['label']}** (`BPIC={st.get('bpic', 0):.2f}`, `mid-UTF8 splits={st.get('mid_utf8_split_pct', 0):.1f}%`): {seg}"
        )

    lines.extend(
        [
            "",
            "## 3. Systems & Co-Design Trade-Off (`#g1` + `#g2`)",
            "",
            "| Arm | Params (Δ vs BPE-64k) | Est. Forward `MFLOPs/byte` | `8k`-equiv `c=16` KV+State (MB) | Measured Train Speed (`KB/s`) | GPU(s) |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    bpe_p = bpe_ref["params"] if bpe_ref else 124_497_152
    for a in summary_arms:
        runs = grouped[a["arm"]]
        gpus = ", ".join(sorted({r["gpu"] for r in runs}))
        avg_kbs = statistics.mean([r["avg_bytes_per_sec"] for r in runs]) / 1000.0
        dp_pct = ((a["params"] - bpe_p) / bpe_p) * 100.0
        lines.append(
            f"| `{a['arm']}` | {a['params'] / 1e6:.1f}M ({dp_pct:+.1f}%) | "
            f"{a.get('flops_mflops_per_byte', 0.0):.1f} | {a.get('kv_state_mb_8k_c16', 0.0):.1f} | "
            f"{avg_kbs:,.1f} KB/s | {gpus} |"
        )

    lines.extend(
        [
            "",
            "## 4. Key Takeaways & Caveats",
            "",
            "- **Parameter & Embedding Efficiency:** Removing the `64,000 × 768` BPE embedding/`lm_head` table (`49.15M` params) and replacing it with `vocab=256` + `4+4` `GatedShortConv` byte layers (`14.0M` params) cuts total model size by **`-28.0%`** (`89.6M` vs `124.5M`) while keeping the exact same `12L-768d` (`75.5M`) main reasoning backbone.",
            "- **Clean vs Corrupted Romanian:** Compare both absolute Clean RO `bpb` and the corruption deltas (`Δbpb` on `Plain ASCII`, `Legacy Cedilla ş/ţ`, and `5% Char-Swap Typos`) in Section 1 above before deciding between BPE-64k (with mandatory NFC + cedilla normalizer) and 1-stage/2-stage H-Net at larger scale (`> 30B` bytes where `H-Net`, `arXiv:2507.07955` observes crossover). See `results/hnet_2stage/HNET_2STAGE_PREHOOK_REPORT.md` for our deterministic byte pre-normalizer (`cedilla Δbpb -> +0.0000`) and live `NVIDIA GB10` `2-Stage (3,3)-DC` `c=16` decode crossover (`+41.0%` RO words/s over BPE-64k).",
            "- **Scope Caveat:** This is a controlled `~90M–125M` proxy study on `~444M` UTF-8 bytes of Romanian Wikipedia (`1-stage` H-Net; `2-stage (3,3)-DC` verification lives in `results/hnet_2stage/HNET_2STAGE_PREHOOK_REPORT.md`). No `.pt`/`.bin` weights are committed to Git.",
            "",
        ]
    )
    (res_dir / "HNET_BYTE_ABLATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Tokenizer-Free H-Net (arXiv:2507.07955) Romanian Byte Ablation")
    ap.add_argument("--prepare-bytes", action="store_true")
    ap.add_argument("--train-hnet", action="store_true")
    ap.add_argument("--train-bpe-ref", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--chunk-mode", choices=("dynamic", "space", "pool"), default="dynamic")
    ap.add_argument("--data-dir", type=Path, default=Path("/work/data"))
    ap.add_argument("--byte-dir", type=Path, default=Path("/work/byte_data"))
    ap.add_argument("--out-json", type=Path, default=Path("/work/results/hnet_summary.json"))
    ap.add_argument("--results-dir", type=Path, default=Path("results/hnet_byte_ablation"))
    ap.add_argument("--steps", type=int, default=3600)
    ap.add_argument("--bytes-budget", type=int, default=471_859_200)
    ap.add_argument("--seq-len-bytes", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-seed", type=int, default=10042)
    ap.add_argument("--eval-interval", type=int, default=600)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    if args.prepare_bytes:
        meta = prepare_byte_data(args.data_dir, args.byte_dir)
        print(f"PREPARE_BYTES_DONE: {json.dumps(meta, indent=2)}", flush=True)
    elif args.train_hnet:
        train_hnet_arm(
            chunk_mode=args.chunk_mode,
            byte_dir=args.byte_dir,
            out_json=args.out_json,
            steps=args.steps,
            seq_len_bytes=args.seq_len_bytes,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            eval_interval=args.eval_interval,
            seed=args.seed,
            eval_seed=args.eval_seed,
            compile_model=args.compile,
        )
        print(f"TRAIN_HNET_DONE: hnet_{args.chunk_mode} s={args.seed} -> {args.out_json}", flush=True)
    elif args.train_bpe_ref:
        train_bpe_reference(
            data_dir=args.data_dir,
            byte_dir=args.byte_dir,
            out_json=args.out_json,
            bytes_budget=args.bytes_budget,
            lr=args.lr,
            eval_interval=args.eval_interval,
            seed=args.seed,
            eval_seed=args.eval_seed,
            compile_model=args.compile,
        )
        print(f"TRAIN_BPE_REF_DONE: bpe64k_shortconv s={args.seed} -> {args.out_json}", flush=True)
    elif args.aggregate:
        aggregate_hnet_results(args.results_dir)
        print(f"AGGREGATE_HNET_DONE -> {args.results_dir / 'HNET_BYTE_ABLATION_REPORT.md'}", flush=True)
    else:
        ap.error("Specify one of --prepare-bytes, --train-hnet, --train-bpe-ref, or --aggregate")


if __name__ == "__main__":
    main()
