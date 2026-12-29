#!/usr/bin/env python3
"""Overnight RAI-100M / Proxy Pretrainer for NVIDIA GB10 (DGX Spark).

Features:
  - Modern SOTA architecture: Pre-RMSNorm + QK-Norm + RoPE + GQA + SwiGLU + Z-loss + weight tying
  - Memory-mapped uint16 token shards (`train.bin`, `val.bin`, `val_plain.bin`)
  - WSD (Warmup-Stable-Decay) or Cosine schedule + gradient accumulation + fused AdamW + bf16 + torch.compile
  - Dual Romanian validation every `--eval-interval`: held-out WITH diacritics (`val_bpb`) AND WITHOUT (`val_plain_bpb`)
  - Best-val Safetensors checkpointing (zero pickle) + live SVG training curve + Romanian text samples
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save
from tokenizers import Tokenizer


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 32768
    seq_len: int = 1024
    n_layer: int = 12
    n_embd: int = 768
    n_head: int = 12
    n_kv_head: int = 4
    ffn_hidden: int = 2048
    rope_theta: float = 10000.0
    z_loss_weight: float = 1e-4
    use_qk_norm: bool = True
    dropout: float = 0.0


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


class GQAAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.n_rep = self.n_head // self.n_kv_head
        self.use_qk_norm = cfg.use_qk_norm
        self.dropout = cfg.dropout
        self.wq = nn.Linear(cfg.n_embd, self.n_head * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.q_norm = RMSNorm(self.head_dim) if cfg.use_qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if cfg.use_qk_norm else nn.Identity()

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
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
        return self.wo(out.transpose(1, 2).contiguous().view(b, t, c))


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(cfg.n_embd, 2 * cfg.ffn_hidden, bias=False)
        self.w_down = nn.Linear(cfg.ffn_hidden, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.drop(self.w_down(F.silu(g) * u))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = GQAAttention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class RAILanguageModel(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        for name, param in self.named_parameters():
            if name.endswith("wo.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        _, t = x.shape
        cos, sin = build_rope(t, self.cfg.n_embd // self.cfg.n_head, self.cfg.rope_theta, x.device)
        h = self.tok_emb(x)
        for blk in self.blocks:
            h = blk(h, cos, sin)
        logits = self.lm_head(self.norm_f(h))
        if y is None:
            return logits, None, None
        ce = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        lse = torch.logsumexp(logits.float(), dim=-1)
        loss = ce + self.cfg.z_loss_weight * lse.pow(2).mean()
        return logits, loss, ce

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new: int = 80, temperature: float = 0.7, top_k: int = 40, seed: int = 42) -> torch.Tensor:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        out = idx
        for _ in range(max_new):
            ctx = out[:, -self.cfg.seq_len :]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _, _ = self(ctx)
            nl = logits[:, -1, :].float() / max(temperature, 1e-5)
            vals, _ = torch.topk(nl, min(top_k, nl.size(-1)))
            nl = nl.masked_fill(nl < vals[:, [-1]], float("-inf"))
            probs = F.softmax(nl, dim=-1).cpu()
            nxt = torch.multinomial(probs, 1, generator=gen).to(out.device)
            out = torch.cat((out, nxt), dim=1)
        return out


def sample_mmap_batch(arr: np.memmap, batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if len(arr) < seq_len + 1:
        raise ValueError(f"Token shard length {len(arr)} is shorter than seq_len + 1 ({seq_len + 1})")
    num_windows = len(arr) - seq_len
    starts = rng.integers(0, num_windows, size=batch_size)
    x_np = np.stack([arr[s : s + seq_len] for s in starts]).astype(np.int64)
    y_np = np.stack([arr[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
    return (
        torch.from_numpy(x_np).to(device, non_blocking=True),
        torch.from_numpy(y_np).to(device, non_blocking=True),
    )


def compute_eval_window_starts(arr_len: int, batch_size: int, seq_len: int, eval_batches: int, seed: int) -> list[int]:
    if arr_len < seq_len + 1:
        raise ValueError(f"Token shard length {arr_len} is shorter than seq_len + 1 ({seq_len + 1})")
    num_windows = arr_len - seq_len
    rng = np.random.default_rng(seed)
    starts: list[int] = []
    for _ in range(eval_batches):
        starts.extend(int(s) for s in rng.integers(0, num_windows, size=batch_size))
    return starts


@torch.no_grad()
def evaluate_split(model: nn.Module, arr: np.memmap, batch_size: int, seq_len: int, eval_batches: int, seed: int, device: torch.device) -> float:
    model.eval()
    rng = np.random.default_rng(seed)
    total = 0.0
    amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else contextlib.nullcontext
    for _ in range(eval_batches):
        x, y = sample_mmap_batch(arr, batch_size, seq_len, rng, device)
        with amp_ctx():
            _, _, ce = model(x, y)
        assert ce is not None
        total += float(ce.item())
    model.train()
    return round(total / eval_batches, 4)


def _build_bytelevel_unicode_to_byte() -> dict[str, int]:
    """Invert GPT-2 / HF ByteLevel unicode bijection (256 distinct chars -> 0..255 raw bytes)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


BYTELEVEL_UNICODE_TO_BYTE: dict[str, int] = _build_bytelevel_unicode_to_byte()


def build_bytelevel_token_byte_info(tok: Tokenizer) -> tuple[np.ndarray, set[int]]:
    """Return exact raw UTF-8 byte lengths per token ID and special token IDs without U+FFFD decoding.

    Special tokens (e.g. ``<|endoftext|>``) map to 0 content bytes; regular ByteLevel BPE tokens
    map directly via the lossless 1-char-per-raw-byte ByteLevel bijection so multi-byte UTF-8
    diacritics split across tokens or window boundaries count their exact original raw bytes.
    """
    vocab_size = tok.get_vocab_size()
    added = tok.get_added_tokens_decoder()
    byte_lens = np.zeros(vocab_size, dtype=np.int64)
    special_ids: set[int] = set()
    for tid in range(vocab_size):
        if tid in added:
            at = added[tid]
            if at.special:
                special_ids.add(tid)
                byte_lens[tid] = 0
            else:
                byte_lens[tid] = len(at.content.encode("utf-8"))
            continue
        tstr = tok.id_to_token(tid)
        if tstr is None:
            raise ValueError(f"Tokenizer missing token string for id {tid}")
        if not all(ch in BYTELEVEL_UNICODE_TO_BYTE for ch in tstr):
            raise ValueError(
                f"Token id {tid} ({tstr!r}) contains non-ByteLevel characters; exact ByteLevel byte counting requires a ByteLevel BPE tokenizer"
            )
        byte_lens[tid] = len(tstr)
    return byte_lens, special_ids


@torch.no_grad()
def evaluate_split_exact_bytes(
    model: nn.Module,
    arr: np.ndarray,
    tok: Tokenizer,
    seq_len: int,
    max_windows: int,
    device: torch.device,
) -> dict[str, Any]:
    """Deterministic non-overlapping evaluation dividing summed NLL by exact raw ByteLevel target bytes.

    EOS / special-token semantics:
      - Numerator (``total_nll_nats``): includes both content tokens (``content_nll_nats``) and
        special/EOS tokens (``special_nll_nats``), matching corpus training loss.
      - Denominator (``exact_utf8_bytes``): counts exact raw UTF-8 bytes of non-special ByteLevel
        target tokens (0 bytes for special/EOS tokens), matching ``prepare_rowiki.py``'s ``utf8_bytes``
        accounting without decoding windows or inserting ``U+FFFD`` on split multi-byte characters.
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1 (got {seq_len})")
    if max_windows < 1:
        raise ValueError(f"max_windows must be >= 1 (got {max_windows})")
    if len(arr) < seq_len + 1:
        raise ValueError(f"Token shard length {len(arr)} is shorter than seq_len + 1 ({seq_len + 1})")
    byte_lens, special_ids = build_bytelevel_token_byte_info(tok)
    vocab_size = len(byte_lens)
    special_arr = np.asarray(sorted(special_ids), dtype=np.int64) if special_ids else None
    starts = list(range(0, len(arr) - seq_len, seq_len))[:max_windows]
    model.eval()
    amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else contextlib.nullcontext
    content_nll = 0.0
    special_nll = 0.0
    total_bytes = 0
    total_tokens = 0
    special_tokens = 0
    for s in starts:
        x_np = np.asarray(arr[s : s + seq_len], dtype=np.int64)[None, :]
        y_np = np.asarray(arr[s + 1 : s + 1 + seq_len], dtype=np.int64)[None, :]
        y_flat = y_np[0]
        if int(y_flat.min()) < 0 or int(y_flat.max()) >= vocab_size:
            raise ValueError(f"Target token ID out of tokenizer range [0, {vocab_size - 1}]")
        x = torch.from_numpy(x_np).to(device, non_blocking=True)
        y = torch.from_numpy(y_np).to(device, non_blocking=True)
        with amp_ctx():
            logits, _, _ = model(x, y)
        token_nll = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none"
        ).detach().cpu().numpy()
        if special_arr is not None:
            is_special = np.isin(y_flat, special_arr)
        else:
            is_special = np.zeros(seq_len, dtype=bool)
        special_nll += float(token_nll[is_special].sum())
        content_nll += float(token_nll[~is_special].sum())
        special_tokens += int(is_special.sum())
        total_tokens += seq_len
        total_bytes += int(byte_lens[y_flat].sum())
    model.train()
    if total_bytes <= 0:
        raise ValueError(
            "Evaluated target windows contain 0 UTF-8 content bytes (only special/0-byte tokens); "
            "exact_nats_per_byte is undefined"
        )
    total_nll = content_nll + special_nll
    return {
        "windows": len(starts),
        "window_starts": starts,
        "tokens_evaluated": total_tokens,
        "content_tokens_evaluated": total_tokens - special_tokens,
        "special_tokens_evaluated": special_tokens,
        "exact_utf8_bytes": total_bytes,
        "content_nll_nats": round(content_nll, 4),
        "special_nll_nats": round(special_nll, 4),
        "total_nll_nats": round(total_nll, 4),
        "eos_semantics": "included_in_nll_numerator_zero_bytes_in_denominator",
        "exact_nats_per_byte": round(total_nll / total_bytes, 5),
    }


def compute_lr(step: int, total_steps: int, peak_lr: float, warmup: int, schedule: str) -> float:
    if step <= warmup:
        return peak_lr * (step / max(1, warmup))
    if schedule == "constant":
        return peak_lr
    if schedule == "wsd":
        decay_start = int(total_steps * 0.85)
        if step < decay_start:
            return peak_lr
        prog = (step - decay_start) / max(1, total_steps - decay_start)
        return peak_lr * max(0.05, 1.0 - 0.95 * prog)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return peak_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))


def render_curve_svg(history: list[dict[str, Any]], title: str) -> str:
    w, h = 760, 320
    pl, pr, pt, pb = 68, 30, 44, 48
    pw, ph = w - pl - pr, h - pt - pb
    if not history:
        return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}"/>'
    xs = [r["step"] for r in history]
    y_ro = [r["val_nats_per_byte"] for r in history]
    y_pl = [r["val_plain_nats_per_byte"] for r in history]
    xmin, xmax = min(xs), max(xs) or 1
    ymin = min(min(y_ro), min(y_pl)) * 0.98
    ymax = max(max(y_ro), max(y_pl)) * 1.02
    if ymin == ymax:
        ymax += 0.1

    def sx(v: float) -> float:
        return pl + ((v - xmin) / max(1e-9, xmax - xmin)) * pw

    def sy(v: float) -> float:
        return pt + (1.0 - (v - ymin) / max(1e-9, ymax - ymin)) * ph

    p_ro = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(zip(xs, y_ro)))
    p_pl = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(zip(xs, y_pl)))
    grid = []
    for k in range(5):
        frac = k / 4.0
        yy = pt + frac * ph
        vv = ymax - frac * (ymax - ymin)
        grid.append(
            f'<line x1="{pl}" y1="{yy:.1f}" x2="{w - pr}" y2="{yy:.1f}" stroke="#e5e7eb"/>'
            f'<text x="{pl - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#52525b">{vv:.3f}</text>'
        )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" style="font-family:system-ui,sans-serif">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#faf9f6"/>
  <text x="{pl}" y="24" font-size="14" font-weight="700" fill="#18181b">{title}</text>
  {"".join(grid)}
  <path d="{p_ro}" fill="none" stroke="#1d4ed8" stroke-width="2.5"/>
  <path d="{p_pl}" fill="none" stroke="#d97706" stroke-width="2" stroke-dasharray="5,3"/>
  <text x="{w - pr}" y="{h - 10}" text-anchor="end" font-size="11" fill="#52525b">Blue = Romanian w/ diacritics (nats/byte) · Amber dashed = stripped diacritics · step 0..{xmax}</text>
</svg>
"""


def save_safetensors_checkpoint(base_model: RAILanguageModel, out_path: Path) -> str:
    tensors = {
        k: v.detach().cpu().contiguous()
        for k, v in base_model.state_dict().items()
        if k != "lm_head.weight"
    }
    safetensors_save(tensors, str(out_path))
    return hashlib.sha256(out_path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-layer", type=int, default=12)
    p.add_argument("--n-embd", type=int, default=768)
    p.add_argument("--n-head", type=int, default=12)
    p.add_argument("--n-kv-head", type=int, default=4)
    p.add_argument("--ffn-hidden", type=int, default=2048)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--schedule", choices=("wsd", "cosine", "constant"), default="wsd")
    p.add_argument("--no-qk-norm", action="store_true")
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-batches", type=int, default=25)
    p.add_argument("--sample-interval", type=int, default=1000)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-seed", type=int, default=10042, help="Fixed validation sampling seed independent of --seed")
    args = p.parse_args()

    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(args.data_dir / "tokenizer.json"))
    bpt_ro = float(manifest["val"]["bytes_per_token"])
    bpt_plain = float(manifest["val_plain"]["bytes_per_token"])

    train_arr = np.memmap(args.data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_arr = np.memmap(args.data_dir / "val.bin", dtype=np.uint16, mode="r")
    val_plain_arr = np.memmap(args.data_dir / "val_plain.bin", dtype=np.uint16, mode="r")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")

    cfg = ModelConfig(
        vocab_size=tok.get_vocab_size(),
        seq_len=args.seq_len,
        n_layer=args.n_layer,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_kv_head=args.n_kv_head,
        ffn_hidden=args.ffn_hidden,
        use_qk_norm=not args.no_qk_norm,
        dropout=args.dropout,
    )
    base_model = RAILanguageModel(cfg).to(device)
    n_params = base_model.param_count()
    model: nn.Module = torch.compile(base_model) if args.compile else base_model
    opt = torch.optim.AdamW(
        base_model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay, fused=True
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "metrics.jsonl"
    samples_path = args.out_dir / "samples.jsonl"
    best_ckpt_path = args.out_dir / "best_model.safetensors"

    tokens_per_opt_step = args.batch_size * args.grad_accum * args.seq_len
    warmup = max(20, min(500, args.steps // 20))
    rng = np.random.default_rng(args.seed)

    print(
        f"starting RAI pretrain: {n_params:,} params | {args.steps:,} steps "
        f"| {tokens_per_opt_step:,} tok/step ({tokens_per_opt_step * args.steps / 1e6:.1f}M total tok) "
        f"| compile={args.compile} | schedule={args.schedule}",
        flush=True,
    )

    history: list[dict[str, Any]] = []
    best_npb = float("inf")
    best_step = 0
    best_sha = ""
    t_start = time.perf_counter()

    def run_eval_and_log(step: int, lr_val: float, dt_window: float, window_tokens: int) -> None:
        nonlocal best_npb, best_step, best_sha
        val_ro = evaluate_split(model, val_arr, args.batch_size, args.seq_len, args.eval_batches, args.eval_seed, device)
        val_pl = evaluate_split(model, val_plain_arr, args.batch_size, args.seq_len, args.eval_batches, args.eval_seed + 100, device)
        npb_ro = round(val_ro / bpt_ro, 5)
        npb_pl = round(val_pl / bpt_plain, 5)
        tok_s = round(window_tokens / max(dt_window, 1e-6), 1) if window_tokens else 0.0
        elapsed = round(time.perf_counter() - t_start, 2)
        rec = {
            "step": step,
            "tokens_seen": step * tokens_per_opt_step,
            "lr": round(lr_val, 7),
            "val_loss": val_ro,
            "val_plain_loss": val_pl,
            "val_nats_per_byte": npb_ro,
            "val_plain_nats_per_byte": npb_pl,
            "diacritic_gap_npb": round(npb_pl - npb_ro, 5),
            "tok_per_sec": tok_s,
            "elapsed_sec": elapsed,
        }
        history.append(rec)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if npb_ro < best_npb:
            best_npb = npb_ro
            best_step = step
            best_sha = save_safetensors_checkpoint(base_model, best_ckpt_path)
        (args.out_dir / "train_curve.svg").write_text(
            render_curve_svg(history, f"RAI Pretrain ({n_params/1e6:.1f}M, {args.schedule}) — best {best_npb:.4f} nats/byte @ step {best_step}"),
            encoding="utf-8",
        )
        print(
            f"step {step:6d} | tok {rec['tokens_seen']/1e6:6.1f}M | val_npb {npb_ro:.4f} "
            f"| plain_npb {npb_pl:.4f} | best {best_npb:.4f}@{best_step} | {tok_s:,.0f} tok/s | {elapsed:.1f}s",
            flush=True,
        )

        if step == 0 or (args.sample_interval > 0 and step % args.sample_interval == 0) or step == args.steps:
            base_model.eval()
            s_out = {}
            for key, prompt in (
                ("ro", "România este o țară situată în sud-estul Europei, iar capitala sa este"),
                ("plain", "Romania este o tara situata in sud-estul Europei, iar capitala sa este"),
            ):
                ids = tok.encode(prompt).ids
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                gen_ids = base_model.generate(inp, max_new=60, temperature=0.7, top_k=40, seed=42)[0].tolist()
                s_out[key] = tok.decode(gen_ids)
            base_model.train()
            with samples_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": step, "val_npb": npb_ro, **s_out}, ensure_ascii=False) + "\n")

    run_eval_and_log(0, 0.0, 0.0, 0)
    t_win = time.perf_counter()
    win_toks = 0

    for step in range(1, args.steps + 1):
        lr_val = compute_lr(step, args.steps, args.lr, warmup, args.schedule)
        for pg in opt.param_groups:
            pg["lr"] = lr_val

        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x, y = sample_mmap_batch(train_arr, args.batch_size, args.seq_len, rng, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = model(x, y)
            assert loss is not None
            (loss / args.grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        opt.step()
        win_toks += tokens_per_opt_step

        if step == args.steps or (args.eval_interval > 0 and step % args.eval_interval == 0):
            torch.cuda.synchronize()
            dt_win = time.perf_counter() - t_win
            run_eval_and_log(step, lr_val, dt_win, win_toks)
            t_win = time.perf_counter()
            win_toks = 0

    exact_eval_windows = args.batch_size * args.eval_batches
    final_exact_eval = {
        "val": evaluate_split_exact_bytes(base_model, val_arr, tok, args.seq_len, exact_eval_windows, device),
        "val_plain": evaluate_split_exact_bytes(base_model, val_plain_arr, tok, args.seq_len, exact_eval_windows, device),
    }
    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "config": asdict(cfg),
        "params": n_params,
        "steps": args.steps,
        "tokens_seen": args.steps * tokens_per_opt_step,
        "schedule": args.schedule,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "estimation_note": (
            "Periodic history uses sampled windows divided by split-mean bytes_per_token; "
            "final_exact_eval uses non-overlapping windows and exact decoded target UTF-8 byte counts."
        ),
        "run_args": {
            "seed": args.seed,
            "eval_seed": args.eval_seed,
            "plain_eval_seed": args.eval_seed + 100,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "seq_len": args.seq_len,
            "eval_interval": args.eval_interval,
            "eval_batches": args.eval_batches,
            "compile": args.compile,
        },
        "artifacts": {
            "manifest_sha256": hashlib.sha256((args.data_dir / "manifest.json").read_bytes()).hexdigest(),
            "tokenizer_sha256": hashlib.sha256((args.data_dir / "tokenizer.json").read_bytes()).hexdigest(),
            "train_sha256": manifest.get("train", {}).get("sha256", ""),
            "val_sha256": manifest.get("val", {}).get("sha256", ""),
            "val_plain_sha256": manifest.get("val_plain", {}).get("sha256", ""),
        },
        "eval_window_starts_ro": compute_eval_window_starts(
            len(val_arr), args.batch_size, args.seq_len, args.eval_batches, args.eval_seed
        ),
        "best_step": best_step,
        "best_val_nats_per_byte": best_npb,
        "final_val_nats_per_byte": history[-1]["val_nats_per_byte"],
        "final_plain_nats_per_byte": history[-1]["val_plain_nats_per_byte"],
        "final_exact_eval": final_exact_eval,
        "best_checkpoint_sha256": best_sha,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("DONE:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
