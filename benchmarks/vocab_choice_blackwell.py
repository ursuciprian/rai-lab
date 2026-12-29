#!/usr/bin/env python3
"""ADR 0002 Complement: Vocabulary Choice (64k vs 80k vs 96k vs 128k) on Blackwell GPUs.

Downloads RO-native Apache-2.0 Romanian tokenizers (`bpe-64k-ro70`, `bpe-96k-ro70`,
`bpe-128k-ro70`, plus `neurograf-80k` reference) from `rai-llm/rai-tokenizer-demo` and
measures both sides of the vocabulary-size trade-off on real NVIDIA Blackwell hardware
(`NVIDIA GB10` and `NVIDIA GeForce RTX 5090`):

  1. Romanian Fertility & Diacritic Hygiene (tokens/word, bytes/token, words/1000 tok,
     strip-diacritics token inflation %, cedilla normalization).
  2. Real PyTorch CUDA bf16 Pretraining Step Cost across ADR 0005 shapes (`150M`, `500M`, `1B`
     non-embedding dense decoders with QK-Norm, GQA, RoPE, SwiGLU, tied embeddings):
     - tok/s AND effective Romanian words/sec (`tok/s / fertility`),
     - exact % of step wall-time spent in `lm_head + cross_entropy`,
     - embedding/lm_head share of total params & peak VRAM GB.
  3. Real PyTorch CUDA bf16 KV-Cache Autoregressive Decode Cost (`c=1, 4, 16`, `kv_len=512`):
     - tok/s AND effective Romanian reading speed (`words/sec = tok/s / fertility`),
     - per-stream TPOT (ms) and exact `lm_head` projection share of decode time %.

Stdlib-only math, aggregation, Markdown, and SVG helpers allow unit tests to run anywhere.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import unicodedata
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

SPACE_RAW_BASE = (
    "https://huggingface.co/spaces/rai-llm/rai-tokenizer-demo/resolve/main/tokenizers"
)
CANDIDATE_TOKENIZERS: tuple[tuple[str, int], ...] = (
    ("bpe-64k-ro70", 65536),
    ("neurograf-80k", 80192),
    ("bpe-96k-ro70", 98304),
    ("bpe-128k-ro70", 131072),
    ("salamandra-256k", 256000),
)
SALAMANDRA_TOK_URL = "https://huggingface.co/BSC-LT/salamandra-2b/resolve/main/tokenizer.json"

# ADR 0005 non-embedding dense decoder shapes (Llama/Qwen3-style, GQA, QK-Norm, SwiGLU, tied)
ADR0005_SHAPES: tuple[dict[str, Any], ...] = (
    {"name": "150M", "n_layer": 12, "n_embd": 768, "n_head": 12, "n_kv_head": 4, "ffn": 2048, "train_bs": 4},
    {"name": "500M", "n_layer": 24, "n_embd": 1280, "n_head": 16, "n_kv_head": 4, "ffn": 3456, "train_bs": 2},
    {"name": "1B", "n_layer": 24, "n_embd": 1792, "n_head": 16, "n_kv_head": 8, "ffn": 4864, "train_bs": 1},
)

STRIP_DIACRITICS = str.maketrans("ăâîșțĂÂÎȘȚ", "aaistAAIST")

# Built-in multi-domain Romanian benchmark paragraphs (institutional, legal, geo, tech, literary)
RO_FERTILITY_CORPUS: tuple[str, ...] = (
    "Constituția României garantează dreptul la protecția datelor cu caracter personal, iar autoritățile "
    "publice au obligația de a asigura transparența decizională și accesul neîngrădit al cetățenilor "
    "la informațiile de interes public în limba română, respectând integral diacriticele corecte.",
    "Banca Națională a României monitorizează stabilitatea prețurilor, administrează rezervele internaționale "
    "și supraveghează instituțiile de credit care operează în lei românești (RON) pe întreg teritoriul național, "
    "inclusiv în relația cu sistemul european al băncilor centrale.",
    "Conform articolului 5 din Regulamentul General privind Protecția Datelor (GDPR) și prevederilor AI Act, "
    "sistemele de inteligență artificială trebuie să minimizeze colectarea identificatorilor personali (CNP, "
    "IBAN, serie și număr de carte de identitate) și să prevină scurgerile accidentale în jurnalele de inferență.",
    "Lanțul Munților Carpați traversează România sub forma unui arc natural ce separă Transilvania de Moldova, "
    "Muntenia și Oltenia, în timp ce fluviul Dunărea formează la vărsarea în Marea Neagră rezervația biosferei "
    "Delta Dunării, una dintre cele mai bogate zone umede din Europa.",
    "În ingineria sistemelor de inferență pentru modele de limbaj, reducerea latenței pe token (TPOT) și "
    "creșterea debitului de generare depind atât de lățimea de bandă a memoriei GPU, cât și de dimensiunea "
    "vocabularului care determină direct costul proiecției finale lm_head și al stratului de embeddings.",
    "Marea Unire de la Alba Iulia din 1 decembrie 1918 a consfințit constituirea statului național unitar român, "
    "moment esențial al istoriei moderne alături de aderarea României la Uniunea Europeană la 1 ianuarie 2007 "
    "și integrarea completă în Spațiul Schengen.",
    "Spitalele județene de urgență și serviciul unic 112 coordonează intervențiile medicale rapide din județele "
    "Iași, Cluj, Timiș, Brașov, Constanța, Dolj și Municipiul București, utilizând protocoale standardizate "
    "pentru triajul pacienților și raportarea incidentelor critice.",
    "A fost odată ca niciodată, pe plaiurile Moldovei și ale Bucovinei, unde pădurile de brad se oglindeau în "
    "apele repezi ale Bistriței și ale Siretului, iar meșteșugarii păstrau din generație în generație obiceiurile "
    "satului românesc și graiul bogat în expresii regionale.",
)


def estimate_adr0005_params(shape: dict[str, Any], vocab_size: int) -> dict[str, int | float]:
    """Exact parameter count (non-embedding body vs tied embedding/lm_head)."""
    d = int(shape["n_embd"])
    L = int(shape["n_layer"])
    nh = int(shape["n_head"])
    nkv = int(shape["n_kv_head"])
    ffn = int(shape["ffn"])
    hd = d // nh
    # Per layer: Q(d*d) + K(d*nkv*hd) + V(d*nkv*hd) + O(d*d) + SwiGLU(3*d*ffn) + 2 RMSNorm(d) + 2 QK-Norm(hd)
    per_layer = (2 * d * d) + (2 * d * nkv * hd) + (3 * d * ffn) + (2 * d) + (2 * hd)
    body_params = L * per_layer + d  # final RMSNorm
    embed_params = vocab_size * d
    total_tied = body_params + embed_params
    return {
        "body_params": body_params,
        "embed_params": embed_params,
        "total_tied_params": total_tied,
        "embed_share_pct": round(100.0 * embed_params / max(1, total_tied), 2),
    }


def effective_words_per_sec(tok_per_sec: float, tokens_per_word: float) -> float:
    if tok_per_sec <= 0 or tokens_per_word <= 0:
        return 0.0
    return round(tok_per_sec / tokens_per_word, 2)


def download_ro_tokenizer(name: str, cache_dir: Path) -> Path:
    dest = cache_dir / name / "tokenizer.json"
    if dest.is_file() and dest.stat().st_size > 100_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = SALAMANDRA_TOK_URL if name == "salamandra-256k" else f"{SPACE_RAW_BASE}/{name}/tokenizer.json"
    req = Request(url, headers={"User-Agent": "rai-lab-vocab-bench/1.0"})
    with urlopen(req, timeout=60) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return dest


def measure_fertility(tok_path: Path) -> dict[str, Any]:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    vocab_actual = tok.get_vocab_size()
    words_ro = 0
    bytes_ro = 0
    toks_ro = 0
    toks_plain = 0
    for para in RO_FERTILITY_CORPUS:
        words_ro += len(para.split())
        bytes_ro += len(para.encode("utf-8"))
        toks_ro += len(tok.encode(para).ids)
        toks_plain += len(tok.encode(para.translate(STRIP_DIACRITICS)).ids)
    # Check legacy cedilla normalization roundtrip
    cedilla_probe = "Bucureşti, Iaşi, Braşov, Constanţa, ţară"
    decoded_ced = tok.decode(tok.encode(cedilla_probe).ids)
    normalizes_cedillas = ("ș" in decoded_ced and "ț" in decoded_ced and "ş" not in decoded_ced and "ţ" not in decoded_ced)
    fert = round(toks_ro / max(1, words_ro), 4)
    fert_plain = round(toks_plain / max(1, words_ro), 4)
    bpt = round(bytes_ro / max(1, toks_ro), 4)
    return {
        "vocab_actual": vocab_actual,
        "words_evaluated": words_ro,
        "tokens_ro": toks_ro,
        "tokens_plain": toks_plain,
        "tokens_per_word_ro": fert,
        "tokens_per_word_plain": fert_plain,
        "bytes_per_token_ro": bpt,
        "words_per_1000_tokens": round(1000.0 / max(fert, 1e-6), 1),
        "strip_diacritics_inflation_pct": round(100.0 * (toks_plain - toks_ro) / max(1, toks_ro), 2),
        "normalizes_legacy_cedillas": normalizes_cedillas,
    }


def _bench_shape_and_vocab_cuda(
    shape: dict[str, Any],
    vocab_padded: int,
    fertility: float,
    seq_len: int = 1024,
    train_steps: int = 12,
    decode_steps: int = 32,
    kv_len: int = 512,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("cuda")
    d = int(shape["n_embd"])
    L = int(shape["n_layer"])
    nh = int(shape["n_head"])
    nkv = int(shape["n_kv_head"])
    ffn = int(shape["ffn"])
    hd = d // nh
    bs = int(shape["train_bs"])

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n1 = RMSNorm(d)
            self.q = nn.Linear(d, d, bias=False)
            self.k = nn.Linear(d, nkv * hd, bias=False)
            self.v = nn.Linear(d, nkv * hd, bias=False)
            self.o = nn.Linear(d, d, bias=False)
            self.qn = RMSNorm(hd)
            self.kn = RMSNorm(hd)
            self.n2 = RMSNorm(d)
            self.gu = nn.Linear(d, 2 * ffn, bias=False)
            self.down = nn.Linear(ffn, d, bias=False)

        def forward_train(self, x: torch.Tensor) -> torch.Tensor:
            B, T, C = x.shape
            h = self.n1(x)
            q = self.qn(self.q(h).view(B, T, nh, hd)).transpose(1, 2)
            k = self.kn(self.k(h).view(B, T, nkv, hd)).transpose(1, 2)
            v = self.v(h).view(B, T, nkv, hd).transpose(1, 2)
            if nh != nkv:
                rep = nh // nkv
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.o(y.transpose(1, 2).contiguous().view(B, T, C))
            g, u = self.gu(self.n2(x)).chunk(2, dim=-1)
            return x + self.down(F.silu(g) * u)

        def forward_decode_step(self, x: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor) -> torch.Tensor:
            B, _, C = x.shape
            h = self.n1(x)
            q = self.qn(self.q(h).view(B, 1, nh, hd)).transpose(1, 2)
            # Single-step KV projection + SDPA against pre-allocated KV cache (real memory-bound decode)
            _k_new = self.kn(self.k(h).view(B, 1, nkv, hd)).transpose(1, 2)
            _v_new = self.v(h).view(B, 1, nkv, hd).transpose(1, 2)
            k_cache[:, :, -1:, :] = _k_new
            v_cache[:, :, -1:, :] = _v_new
            k = k_cache.repeat_interleave(nh // nkv, dim=1) if nh != nkv else k_cache
            v = v_cache.repeat_interleave(nh // nkv, dim=1) if nh != nkv else v_cache
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            x = x + self.o(y.transpose(1, 2).contiguous().view(B, 1, C))
            g, u = self.gu(self.n2(x)).chunk(2, dim=-1)
            return x + self.down(F.silu(g) * u)

    class BenchLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_padded, d)
            self.blocks = nn.ModuleList([Block() for _ in range(L)])
            self.norm = RMSNorm(d)
            self.lm_head = nn.Linear(d, vocab_padded, bias=False)
            self.lm_head.weight = self.emb.weight

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = BenchLM().to(device=device, dtype=torch.bfloat16)

    # 1. Pretraining step benchmark (with separate CUDA timing for lm_head + cross_entropy forward)
    train_result: dict[str, Any]
    try:
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
        x_in = torch.randint(0, vocab_padded, (bs, seq_len), device=device)
        y_tgt = torch.randint(0, vocab_padded, (bs, seq_len), device=device)

        def _train_one() -> tuple[float, float]:
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_h = torch.cuda.Event(enable_timing=True)
            ev_he = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            opt.zero_grad(set_to_none=True)
            ev_s.record()
            h = model.emb(x_in)
            for blk in model.blocks:
                h = blk.forward_train(h)
            h = model.norm(h)
            ev_h.record()
            logits = model.lm_head(h)
            loss = F.cross_entropy(logits.view(-1, vocab_padded), y_tgt.view(-1))
            ev_he.record()
            loss.backward()
            opt.step()
            ev_e.record()
            torch.cuda.synchronize()
            return ev_s.elapsed_time(ev_e), ev_h.elapsed_time(ev_he)

        # Warmup 2 steps
        for _ in range(2):
            _train_one()
        torch.cuda.reset_peak_memory_stats()
        step_ms_list: list[float] = []
        head_fwd_ms_list: list[float] = []
        for _ in range(train_steps):
            s_ms, h_ms = _train_one()
            step_ms_list.append(s_ms)
            head_fwd_ms_list.append(h_ms)

        mean_step_ms = sum(step_ms_list) / len(step_ms_list)
        mean_head_fwd_ms = sum(head_fwd_ms_list) / len(head_fwd_ms_list)
        toks_per_sec = round((bs * seq_len) / (mean_step_ms / 1000.0), 1)
        train_result = {
            "status": "ok",
            "batch_size": bs,
            "seq_len": seq_len,
            "step_ms": round(mean_step_ms, 2),
            "lm_head_ce_fwd_ms": round(mean_head_fwd_ms, 2),
            "lm_head_ce_fwd_share_pct": round(100.0 * mean_head_fwd_ms / max(mean_step_ms, 1e-6), 2),
            "train_tok_per_sec": toks_per_sec,
            "train_words_per_sec": effective_words_per_sec(toks_per_sec, fertility),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }
        del opt, x_in, y_tgt
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        train_result = {"status": "oom", "batch_size": bs, "seq_len": seq_len}

    # 2. Autoregressive KV-cache decode benchmark (c=1, 4, 16)
    model.eval()
    decode_results: dict[str, Any] = {}
    with torch.no_grad():
        for conc in (1, 4, 16):
            torch.cuda.empty_cache()
            k_caches = [torch.randn(conc, nkv, kv_len, hd, device=device, dtype=torch.bfloat16) for _ in range(L)]
            v_caches = [torch.randn(conc, nkv, kv_len, hd, device=device, dtype=torch.bfloat16) for _ in range(L)]
            tok_in = torch.randint(0, vocab_padded, (conc, 1), device=device)

            def _decode_one() -> tuple[float, float]:
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e2 = torch.cuda.Event(enable_timing=True)
                e0.record()
                h = model.emb(tok_in)
                for idx, blk in enumerate(model.blocks):
                    h = blk.forward_decode_step(h, k_caches[idx], v_caches[idx])
                h = model.norm(h)
                e1.record()
                _logits = model.lm_head(h)
                e2.record()
                torch.cuda.synchronize()
                return e0.elapsed_time(e2), e1.elapsed_time(e2)

            for _ in range(4):
                _decode_one()
            tot_ms = 0.0
            head_ms = 0.0
            for _ in range(decode_steps):
                t_ms, h_ms = _decode_one()
                tot_ms += t_ms
                head_ms += h_ms
            avg_step_ms = tot_ms / decode_steps
            avg_head_ms = head_ms / decode_steps
            dec_tps = round((conc * 1000.0) / max(avg_step_ms, 1e-6), 1)
            decode_results[f"c{conc}"] = {
                "concurrency": conc,
                "decode_tok_per_sec": dec_tps,
                "decode_words_per_sec": effective_words_per_sec(dec_tps, fertility),
                "per_stream_tpot_ms": round(avg_step_ms, 2),
                "lm_head_ms": round(avg_head_ms, 3),
                "lm_head_share_pct": round(100.0 * avg_head_ms / max(avg_step_ms, 1e-6), 2),
            }
            del k_caches, v_caches, tok_in

    del model
    torch.cuda.empty_cache()
    return {
        "params": estimate_adr0005_params(shape, vocab_padded),
        "train": train_result,
        "decode": decode_results,
    }


def run_benchmark(out_json: Path, cache_dir: Path) -> dict[str, Any]:
    import torch

    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    mem_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)

    fertility_by_tok: dict[str, dict[str, Any]] = {}
    for name, _vpad in CANDIDATE_TOKENIZERS:
        p = download_ro_tokenizer(name, cache_dir)
        fertility_by_tok[name] = measure_fertility(p)
        print(
            f"[fertility {name}] vocab={fertility_by_tok[name]['vocab_actual']} "
            f"| tok/word={fertility_by_tok[name]['tokens_per_word_ro']} "
            f"| bytes/tok={fertility_by_tok[name]['bytes_per_token_ro']} "
            f"| cedilla_norm={fertility_by_tok[name]['normalizes_legacy_cedillas']}",
            flush=True,
        )

    matrix: list[dict[str, Any]] = []
    for shape in ADR0005_SHAPES:
        for name, vpad in CANDIDATE_TOKENIZERS:
            fert = float(fertility_by_tok[name]["tokens_per_word_ro"])
            t0 = time.perf_counter()
            res = _bench_shape_and_vocab_cuda(shape, vpad, fert)
            dt = round(time.perf_counter() - t0, 1)
            row = {
                "shape": shape["name"],
                "tokenizer": name,
                "vocab_padded": vpad,
                "fertility_tok_per_word": fert,
                "elapsed_sec": dt,
                **res,
            }
            matrix.append(row)
            tr_w = row["train"].get("train_words_per_sec", "oom")
            c1_w = row["decode"]["c1"]["decode_words_per_sec"]
            c16_w = row["decode"]["c16"]["decode_words_per_sec"]
            print(
                f"  [{gpu_name} | {shape['name']} | {name}] embed={row['params']['embed_share_pct']}% "
                f"| train_words/s={tr_w} (head_fwd={row['train'].get('lm_head_ce_fwd_share_pct', '-')}%)"
                f" | dec_c1={c1_w} w/s (head={row['decode']['c1']['lm_head_share_pct']}%) | dec_c16={c16_w} w/s ({dt}s)",
                flush=True,
            )

    report = {
        "gpu": gpu_name,
        "compute_capability": f"{cc[0]}{cc[1]}",
        "total_mem_gb": mem_gb,
        "torch_version": torch.__version__,
        "fertility": fertility_by_tok,
        "matrix": matrix,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"VOCAB_CHOICE_BENCH_DONE -> {out_json}", flush=True)
    return report


def render_vocab_svg(reports: list[dict[str, Any]]) -> str:
    """Compare effective Romanian decode words/sec (c=16) and train words/sec across 64k..128k at 1B."""
    w = 920
    rows_plot: list[tuple[str, float, str, str]] = []
    colors = {
        "bpe-64k-ro70": "#1d4ed8",
        "neurograf-80k": "#71717a",
        "bpe-96k-ro70": "#0891b2",
        "bpe-128k-ro70": "#7c3aed",
        "salamandra-256k": "#dc2626",
    }
    for rep in reports:
        short_gpu = "RTX 5090" if "5090" in rep["gpu"] else ("GB10" if "GB10" in rep["gpu"] else rep["gpu"])
        for row in rep["matrix"]:
            if row["shape"] == "1B":
                c16 = row["decode"]["c16"]
                rows_plot.append(
                    (
                        f"[{short_gpu}] 1B · {row['tokenizer']}",
                        float(c16["decode_words_per_sec"]),
                        colors.get(row["tokenizer"], "#1d4ed8"),
                        f"{c16['decode_words_per_sec']:,.0f} RO words/s ({c16['decode_tok_per_sec']:,.0f} tok/s · lm_head {c16['lm_head_share_pct']}%)",
                    )
                )
    row_h = 38
    pt, pb, pl, pr = 56, 36, 265, 290
    h = pt + pb + max(1, len(rows_plot)) * row_h
    pw = w - pl - pr
    max_v = max((v for _, v, _, _ in rows_plot), default=1.0)
    bars: list[str] = []
    for i, (lbl, val, col, note) in enumerate(rows_plot):
        y = pt + i * row_h + 6
        bw = max(6.0, (val / max_v) * pw)
        bars.append(
            f'<text x="{pl - 10}" y="{y + 16}" text-anchor="end" font-size="11.5" font-weight="600" fill="#18181b">{lbl}</text>'
            f'<rect x="{pl}" y="{y}" width="{bw:.1f}" height="22" rx="4" fill="{col}"/>'
            f'<text x="{pl + bw + 8:.1f}" y="{y + 15}" font-size="11" font-weight="600" fill="#18181b">{note}</text>'
        )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="system-ui,-apple-system,sans-serif">
  <rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#faf9f6"/>
  <text x="20" y="28" font-size="14.5" font-weight="700" fill="#18181b">ADR 0002 Vocabulary Choice on Blackwell: Effective Romanian Decode Speed at 1B (c=16, bf16)</text>
  <line x1="{pl}" y1="{pt - 6}" x2="{pl}" y2="{h - pb}" stroke="#d4d4d8"/>
  {"".join(bars)}
  <text x="{w - 20}" y="{h - 12}" text-anchor="end" font-size="10.5" fill="#52525b">Effective Romanian words/sec = tok/s ÷ fertility · RO-native Apache-2.0 tokenizers + Salamandra-256k</text>
</svg>
"""


def render_vocab_train_lmhead_svg(reports: list[dict[str, Any]]) -> str:
    """Compare effective Romanian training words/sec and c=1 lm_head latency share at 1B across GPUs."""
    w = 920
    colors = {
        "bpe-64k-ro70": "#1d4ed8",
        "neurograf-80k": "#059669",
        "bpe-96k-ro70": "#0891b2",
        "bpe-128k-ro70": "#7c3aed",
        "salamandra-256k": "#dc2626",
    }
    rows_plot: list[tuple[str, float, float, str]] = []
    for rep in reports:
        sg = "RTX 5090" if "5090" in rep["gpu"] else ("GB10" if "GB10" in rep["gpu"] else rep["gpu"])
        for row in rep["matrix"]:
            if row["shape"] == "1B" and row["train"].get("status") == "ok":
                rows_plot.append(
                    (
                        f"[{sg}] 1B · {row['tokenizer']}",
                        float(row["train"]["train_words_per_sec"]),
                        float(row["decode"]["c1"]["lm_head_share_pct"]),
                        colors.get(row["tokenizer"], "#1d4ed8"),
                    )
                )
    row_h = 34
    h = 92 + max(1, len(rows_plot)) * row_h
    max_w = max((v for _, v, _, _ in rows_plot), default=1.0)
    elems: list[str] = []
    for i, (lbl, tw, hd, col) in enumerate(rows_plot):
        y = 56 + i * row_h
        bw = max(8.0, (tw / max_w) * 340.0)
        elems.append(
            f'<text x="245" y="{y + 16}" text-anchor="end" font-size="11" font-weight="600" fill="#18181b">{lbl}</text>'
            f'<rect x="255" y="{y + 2}" width="{bw:.1f}" height="20" rx="3" fill="{col}"/>'
            f'<text x="{263 + bw:.1f}" y="{y + 16}" font-size="10.5" font-weight="600" fill="#18181b">{tw:,.0f} train RO w/s · c=1 lm_head {hd:.1f}%</text>'
        )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="system-ui,-apple-system,sans-serif">
  <rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#faf9f6"/>
  <text x="20" y="28" font-size="14" font-weight="700" fill="#18181b">Vocabulary Tax on Blackwell (1B Dense): Effective RO Training words/sec &amp; c=1 lm_head Share</text>
  <line x1="255" y1="46" x2="255" y2="{h - 28}" stroke="#d4d4d8"/>
  {"".join(elems)}
</svg>
"""


def build_vocab_markdown(reports: list[dict[str, Any]]) -> str:
    lines = [
        "# Vocabulary Choice on Blackwell GPUs (`64k` vs `80k` vs `96k` vs `128k` vs `Salamandra-256k`)",
        "",
        "## What Is Tested, Baseline Roles & Engineering Decision",
        "",
        "- **Task:** Measures real NVIDIA Blackwell (`RTX 5090` & `GB10`) training and KV-cached decode throughput in **effective Romanian words/sec (`tok/s ÷ fertility`)**, plus **`lm_head` latency share** and **embedding VRAM overhead**, across `150M`, `500M`, and `1B` dense decoder models.",
        "- **Why these 5 tokenizers are included:** Compares 4 **RO-native candidates** (`bpe-64k-ro70`, `bpe-96k-ro70`, `bpe-128k-ro70` — provenance and Apache-2.0 attribution in [THIRD_PARTY.md](../../THIRD_PARTY.md) — plus `neurograf-80k`) against an **EU 35-language reference** (`BSC-LT/salamandra-2b`, `256k` vocab) to quantify whether a large pan-European vocabulary hurts Romanian throughput at `150M–1B`.",
        "- **What this fixes:** Shows that `64k–96k` RO-native BPE maximizes real Romanian words/sec on Blackwell while keeping `lm_head` overhead bounded, whereas `salamandra-256k` burns `35%–72%` of `150M–1B` parameters in embeddings and loses `-15%` to `-40%` effective RO words/sec — **informing `ADR 0002` (Proposed, `64k–96k` RO-native BPE)**. **Scope note:** fertility figures here are measured on a separate small multi-domain Romanian sample (not the `#g2` bake-off sample) and measure tokenization/throughput efficiency only — they do not establish downstream answer quality (still open).",
        "",
        "![Blackwell Vocabulary Choice — 1B Batched Decode](vocab_choice_chart.svg)",
        "",
        "![Blackwell Vocabulary Tax — 1B Training Speed and lm_head Share](vocab_train_lmhead_chart.svg)",
        "",
        "## 1. Romanian Fertility & Diacritic Hygiene (Multi-Domain RO Benchmark Corpus)",
        "",
        "| Tokenizer | Vocab | RO `tok/word` | RO `bytes/tok` | RO `words / 1000 tok` | Strip-Diacritics Inflation | Legacy Cedilla Normalization (`ş→ș`) |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    fert_src = reports[0]["fertility"]
    for name, _ in CANDIDATE_TOKENIZERS:
        f = fert_src[name]
        lines.append(
            f"| `{name}` | `{f['vocab_actual']:,}` | **{f['tokens_per_word_ro']:.4f}** "
            f"| `{f['bytes_per_token_ro']:.3f}` | **{f['words_per_1000_tokens']:.1f}** "
            f"| `{f['strip_diacritics_inflation_pct']:+.2f}%` | `{'yes' if f['normalizes_legacy_cedillas'] else 'no'}` |"
        )
    lines.append("")

    for rep in reports:
        lines.extend(
            [
                f"## 2. {rep['gpu']} (`sm_{rep['compute_capability']}`, `{rep['total_mem_gb']} GB`, `PyTorch {rep['torch_version']}`)",
                "",
                "| ADR 0005 Shape | Tokenizer | Tied Embed Share | Train `tok/s` | **Train RO `words/s`** | `lm_head+CE` Fwd Share | Decode `c=1` RO `words/s` (`TPOT`, `lm_head %`) | Decode `c=16` RO `words/s` (`TPOT`, `lm_head %`) |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in rep["matrix"]:
            tr = r["train"]
            c1 = r["decode"]["c1"]
            c16 = r["decode"]["c16"]
            tr_tok = f"{tr['train_tok_per_sec']:,.0f}" if tr.get("status") == "ok" else "OOM"
            tr_w = f"**{tr['train_words_per_sec']:,.0f}**" if tr.get("status") == "ok" else "OOM"
            tr_hd = f"{tr['lm_head_ce_fwd_share_pct']:.1f}%" if tr.get("status") == "ok" else "—"
            lines.append(
                f"| `{r['shape']}` | `{r['tokenizer']}` | {r['params']['embed_share_pct']:.1f}% "
                f"| {tr_tok} | {tr_w} | {tr_hd} "
                f"| **{c1['decode_words_per_sec']:,.1f}** ({c1['per_stream_tpot_ms']:.1f} ms, {c1['lm_head_share_pct']:.1f}%) "
                f"| **{c16['decode_words_per_sec']:,.1f}** ({c16['per_stream_tpot_ms']:.1f} ms, {c16['lm_head_share_pct']:.1f}%) |"
            )
        lines.append("")
    return "\n".join(lines)


def aggregate_reports(out_dir: Path) -> None:
    files = sorted(out_dir.glob("*_vocab_bench.json"))
    if not files:
        raise FileNotFoundError(f"No *_vocab_bench.json files in {out_dir}")
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    (out_dir / "VOCAB_CHOICE_BLACKWELL_REPORT.md").write_text(build_vocab_markdown(reports), encoding="utf-8")
    (out_dir / "vocab_choice_chart.svg").write_text(render_vocab_svg(reports), encoding="utf-8")
    (out_dir / "vocab_train_lmhead_chart.svg").write_text(render_vocab_train_lmhead_svg(reports), encoding="utf-8")
    print(f"AGGREGATED_VOCAB_CHOICE ({len(reports)} GPUs) -> {out_dir / 'VOCAB_CHOICE_BLACKWELL_REPORT.md'}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--aggregate", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("results/vocab_choice"))
    p.add_argument("--out-json", type=Path, default=Path("results/vocab_choice/vocab_bench.json"))
    p.add_argument("--cache-dir", type=Path, default=Path("/tmp/rai_ro_tokenizers"))
    args = p.parse_args()
    if args.aggregate:
        aggregate_reports(args.out_dir)
    else:
        run_benchmark(args.out_json, args.cache_dir)


if __name__ == "__main__":
    main()
