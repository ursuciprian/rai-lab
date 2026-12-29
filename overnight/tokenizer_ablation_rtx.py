#!/usr/bin/env python3
"""Iso-Article Romanian Tokenizer Bake-Off + 3-Seed Top-2 Pretrain Ablation (Phase 2.2).

Fixes the prior 374k-vs-60k article confound: ALL FOUR tokenizers are trained
from scratch on the EXACT SAME `train_docs` subset (default 60,000 articles
decoded from `rowiki_bpe32k/train.bin`), encode the EXACT SAME `train_docs`
into `train.bin`, and evaluate on the EXACT SAME 4,000 held-out `val_docs`:
  1. bpe_32k_aug5      (ByteLevel BPE-32768, 5% diacritic-stripped aug)
  2. bpe_32k_noaug     (ByteLevel BPE-32768, 0% diacritic aug)
  3. bpe_64k_aug5      (ByteLevel BPE-64512, 5% diacritic aug — note: larger embedding table)
  4. unigram_32k_aug5  (SentencePiece-style Unigram-32768 + Metaspace, 5% aug)

Protocol:
  - Phase A: Run all 4 candidates with seed=42 (1,200 steps = 39.32M tokens, WSD, bf16 + compile).
  - Phase B: Select the top 2 candidates by seed=42 `val_nats_per_byte` and run 2 additional
    seeds (43, 44) -> 3 seeds total {42, 43, 44} for each of the top 2.
  - Report mean, min, max, spread = max - min, and whether |mean_1 - mean_2| > 2 * max_spread.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import tokenizers.decoders as decoders
import tokenizers.models as models
import tokenizers.pre_tokenizers as pre_tokenizers
import tokenizers.trainers as trainers
from tokenizers import Tokenizer

from train_rai100m import (
    ModelConfig,
    RAILanguageModel,
    compute_lr,
    evaluate_split,
    sample_mmap_batch,
)

STRIP_DIACRITICS = str.maketrans("ăâîșțĂÂÎȘȚ", "aaistAAIST")


def split_docs_from_bin(arr: np.memmap, tok: Tokenizer, eos_id: int, max_docs: int = 0) -> list[str]:
    docs: list[str] = []
    scan_limit = min(len(arr), max_docs * 1100) if max_docs > 0 else len(arr)
    view = np.asarray(arr[:scan_limit])
    eos_positions = np.flatnonzero(view == eos_id)
    start = 0
    for pos in eos_positions:
        end = int(pos)
        if end > start + 20:
            docs.append(tok.decode(view[start:end].tolist()))
            if max_docs > 0 and len(docs) >= max_docs:
                break
        start = end + 1
    return docs


def train_candidate_tokenizer(
    name: str,
    kind: str,
    vocab_size: int,
    aug_every: int,
    train_docs: list[str],
    out_path: Path,
) -> tuple[Tokenizer, int, float]:
    def doc_iter():
        for i, d in enumerate(train_docs):
            yield d
            if aug_every > 0 and i % aug_every == 0:
                yield d.translate(STRIP_DIACRITICS)

    t0 = time.perf_counter()
    if kind == "bpe":
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=["<|endoftext|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(doc_iter(), trainer=trainer)
    elif kind == "unigram":
        tok = Tokenizer(models.Unigram())
        tok.pre_tokenizer = pre_tokenizers.Metaspace()
        tok.decoder = decoders.Metaspace()
        trainer = trainers.UnigramTrainer(
            vocab_size=vocab_size,
            special_tokens=["<|endoftext|>", "<unk>"],
            unk_token="<unk>",
            shrinking_factor=0.75,
            max_piece_length=16,
        )
        tok.train_from_iterator(doc_iter(), trainer=trainer)
    else:
        raise ValueError(f"Unknown tokenizer kind: {kind}")

    elapsed = round(time.perf_counter() - t0, 2)
    tok.save(str(out_path))
    eos_id = tok.token_to_id("<|endoftext|>")
    assert eos_id is not None and tok.get_vocab_size() <= 65535
    return tok, int(eos_id), elapsed


def encode_docs_to_bin(docs: list[str], tok: Tokenizer, eos_id: int, out_bin: Path, strip: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    total_toks = 0
    total_bytes = 0
    total_words = 0
    with out_bin.open("wb") as fh:
        for i in range(0, len(docs), 512):
            batch = [d.translate(STRIP_DIACRITICS) if strip else d for d in docs[i : i + 512]]
            for s in batch:
                total_bytes += len(s.encode("utf-8"))
                total_words += len(s.split())
            flat: list[int] = []
            for enc in tok.encode_batch(batch):
                flat.extend(enc.ids)
                flat.append(eos_id)
            arr = np.asarray(flat, dtype=np.uint16)
            fh.write(arr.tobytes())
            total_toks += len(arr)
    return {
        "tokens": total_toks,
        "utf8_bytes": total_bytes,
        "words": total_words,
        "tokens_per_word": round(total_toks / max(1, total_words), 3),
        "bytes_per_token": round(total_bytes / max(1, total_toks), 4),
        "encode_sec": round(time.perf_counter() - t0, 2),
    }


def run_proxy_pretrain(
    label: str,
    vocab_size: int,
    train_bin: Path,
    val_bin: Path,
    val_plain_bin: Path,
    bpt_ro: float,
    bpt_plain: float,
    *,
    steps: int,
    batch_size: int,
    grad_accum: int,
    seq_len: int,
    lr: float,
    seed: int,
    compile_model: bool,
) -> dict[str, Any]:
    train_arr = np.memmap(train_bin, dtype=np.uint16, mode="r")
    val_arr = np.memmap(val_bin, dtype=np.uint16, mode="r")
    val_plain_arr = np.memmap(val_plain_bin, dtype=np.uint16, mode="r")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")

    cfg = ModelConfig(
        vocab_size=vocab_size,
        seq_len=seq_len,
        n_layer=8,
        n_embd=512,
        n_head=8,
        n_kv_head=4,
        ffn_hidden=1536,
        use_qk_norm=True,
        dropout=0.0,
    )
    base_model = RAILanguageModel(cfg).to(device)
    n_params = base_model.param_count()
    non_emb_params = n_params - vocab_size * cfg.n_embd
    model: torch.nn.Module = torch.compile(base_model) if compile_model else base_model
    opt = torch.optim.AdamW(base_model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)

    tokens_per_step = batch_size * grad_accum * seq_len
    warmup = max(20, steps // 20)
    rng = np.random.default_rng(seed)

    eval_seed = 10042
    t0 = time.perf_counter()
    v0 = evaluate_split(model, val_arr, batch_size, seq_len, 20, eval_seed, device)
    print(f"  [{label} seed={seed}] start | params={n_params:,} (body={non_emb_params:,}) | init val_npb={v0/bpt_ro:.4f}", flush=True)

    t_train = time.perf_counter()
    for step in range(1, steps + 1):
        lr_val = compute_lr(step, steps, lr, warmup, "wsd")
        for pg in opt.param_groups:
            pg["lr"] = lr_val
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            x, y = sample_mmap_batch(train_arr, batch_size, seq_len, rng, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = model(x, y)
            assert loss is not None
            (loss / grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        opt.step()

        if step % 600 == 0 or step == steps:
            torch.cuda.synchronize()
            dt = time.perf_counter() - t_train
            vr = evaluate_split(model, val_arr, batch_size, seq_len, 25, eval_seed, device)
            vp = evaluate_split(model, val_plain_arr, batch_size, seq_len, 25, eval_seed + 100, device)
            tok_s = (step * tokens_per_step) / max(dt, 1e-6)
            print(
                f"  [{label} seed={seed}] step {step:4d}/{steps} | val_npb {vr/bpt_ro:.5f} "
                f"| plain_npb {vp/bpt_plain:.5f} | gap {(vp/bpt_plain - vr/bpt_ro):+.5f} | {tok_s:,.0f} tok/s",
                flush=True,
            )

    torch.cuda.synchronize()
    train_sec = round(time.perf_counter() - t_train, 2)
    vr = evaluate_split(model, val_arr, batch_size, seq_len, 30, eval_seed, device)
    vp = evaluate_split(model, val_plain_arr, batch_size, seq_len, 30, eval_seed + 100, device)
    npb_ro = round(vr / bpt_ro, 5)
    npb_pl = round(vp / bpt_plain, 5)

    del model, base_model, opt
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "seed": seed,
        "params": n_params,
        "non_embedding_params": non_emb_params,
        "steps": steps,
        "tokens_seen": steps * tokens_per_step,
        "train_sec": train_sec,
        "tok_per_sec": round((steps * tokens_per_step) / max(train_sec, 1e-6), 1),
        "val_loss": vr,
        "val_plain_loss": vp,
        "val_nats_per_byte": npb_ro,
        "val_plain_nats_per_byte": npb_pl,
        "diacritic_gap_npb": round(npb_pl - npb_ro, 5),
        "total_sec": round(time.perf_counter() - t0, 2),
    }


def summarize_seeds(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    ro = [float(r["val_nats_per_byte"]) for r in seed_runs]
    pl = [float(r["val_plain_nats_per_byte"]) for r in seed_runs]
    return {
        "n_seeds": len(seed_runs),
        "seeds": [int(r["seed"]) for r in seed_runs],
        "params": seed_runs[0]["params"],
        "non_embedding_params": seed_runs[0]["non_embedding_params"],
        "val_npb_mean": round(sum(ro) / len(ro), 5),
        "val_npb_min": round(min(ro), 5),
        "val_npb_max": round(max(ro), 5),
        "val_npb_spread": round(max(ro) - min(ro), 5),
        "val_plain_npb_mean": round(sum(pl) / len(pl), 5),
        "val_plain_npb_spread": round(max(pl) - min(pl), 5),
        "runs": seed_runs,
    }


def render_svg(rows: list[dict[str, Any]]) -> str:
    w, h = 780, 300
    pl, pr, pt, pb = 170, 44, 48, 36
    pw = w - pl - pr
    vals = []
    for r in rows:
        vals.append(r["downstream_summary"]["val_npb_mean"])
        vals.append(r["downstream_summary"]["val_plain_npb_mean"])
    max_v = max(vals) * 1.08
    min_v = min(vals) * 0.90

    def sx(v: float) -> float:
        return pl + ((v - min_v) / max(1e-9, max_v - min_v)) * pw

    bars = []
    row_h = (h - pt - pb) / max(1, len(rows))
    for i, r in enumerate(rows):
        y = pt + i * row_h + 6
        ds = r["downstream_summary"]
        ro = ds["val_npb_mean"]
        plv = ds["val_plain_npb_mean"]
        ns = ds["n_seeds"]
        sp = f" ±{ds['val_npb_spread']:.4f}" if ns > 1 else " (1s)"
        b1 = max(6.0, sx(ro) - pl)
        b2 = max(6.0, sx(plv) - pl)
        bars.append(
            f'<text x="{pl - 10}" y="{y + 15}" text-anchor="end" font-size="12" font-weight="600" fill="#18181b">{r["name"]} ({ns}s)</text>'
            f'<text x="{pl - 10}" y="{y + 30}" text-anchor="end" font-size="10" fill="#52525b">{r["intrinsic"]["tokens_per_word"]:.3f} tok/w · +{r["intrinsic"]["diacritic_strip_delta_pct"]:.1f}%</text>'
            f'<rect x="{pl}" y="{y}" width="{b1:.1f}" height="15" rx="3" fill="#1d4ed8"/>'
            f'<text x="{pl + b1 + 6:.1f}" y="{y + 12}" font-size="11" fill="#1e3a8a">{ro:.4f}{sp}</text>'
            f'<rect x="{pl}" y="{y + 19}" width="{b2:.1f}" height="15" rx="3" fill="#d97706"/>'
            f'<text x="{pl + b2 + 6:.1f}" y="{y + 31}" font-size="11" fill="#92400e">{plv:.4f} plain</text>'
        )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" style="font-family:system-ui,sans-serif">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#faf9f6"/>
  <text x="20" y="26" font-size="13.5" font-weight="700" fill="#18181b">Iso-Article Romanian Tokenizer Ablation (60k docs for all 4, 3 seeds for top 2, lower npb is better)</text>
  {"".join(bars)}
  <text x="{w - 20}" y="{h - 10}" text-anchor="end" font-size="10.5" fill="#52525b">Blue = val w/ diacritics (mean; ±spread for 3s) · Amber = val stripped diacritics</text>
</svg>
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--train-docs", type=int, default=60000)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seeds", default="42,43,44")
    args = p.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    assert len(seeds) >= 3, "Phase 2.2 requires 3 seeds for the top 2 candidates"
    base_seed = seeds[0]
    repeat_seeds = seeds[1:3]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    base_manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    base_tok = Tokenizer.from_file(str(args.data_dir / "tokenizer.json"))
    base_eos = int(base_manifest["tokenizer"]["eos_id"])

    print("1) Decoding exact held-out val docs + iso-article train subset for ALL 4 candidates...", flush=True)
    t0 = time.perf_counter()
    train_arr_base = np.memmap(args.data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_arr_base = np.memmap(args.data_dir / "val.bin", dtype=np.uint16, mode="r")
    val_docs = split_docs_from_bin(val_arr_base, base_tok, base_eos, max_docs=0)
    train_docs = split_docs_from_bin(train_arr_base, base_tok, base_eos, max_docs=args.train_docs)
    print(f"   decoded {len(train_docs):,} train docs + {len(val_docs):,} val docs in {time.perf_counter()-t0:.1f}s", flush=True)

    # ALL FOUR candidates trained strictly from scratch on the exact same `train_docs`
    candidates = [
        {"name": "bpe_32k_aug5", "kind": "bpe", "vocab": 32768, "aug_every": 20},
        {"name": "bpe_32k_noaug", "kind": "bpe", "vocab": 32768, "aug_every": 0},
        {"name": "bpe_64k_aug5", "kind": "bpe", "vocab": 64512, "aug_every": 20},
        {"name": "unigram_32k_aug5", "kind": "unigram", "vocab": 32768, "aug_every": 20},
    ]

    prepared: dict[str, dict[str, Any]] = {}
    results_map: dict[str, dict[str, Any]] = {}

    for cand in candidates:
        name = cand["name"]
        cdir = args.out_dir / name
        cdir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Phase A (seed={base_seed}): {name} (iso-article {len(train_docs):,} docs) ===", flush=True)

        tok, eos_id, tok_sec = train_candidate_tokenizer(
            name, cand["kind"], cand["vocab"], cand["aug_every"], train_docs, cdir / "tokenizer.json"
        )
        train_bin = cdir / "train.bin"
        val_bin = cdir / "val.bin"
        val_plain_bin = cdir / "val_plain.bin"
        train_meta = encode_docs_to_bin(train_docs, tok, eos_id, train_bin, strip=False)
        val_meta = encode_docs_to_bin(val_docs, tok, eos_id, val_bin, strip=False)
        val_plain_meta = encode_docs_to_bin(val_docs, tok, eos_id, val_plain_bin, strip=True)
        delta_pct = round(
            ((val_plain_meta["tokens"] - val_meta["tokens"]) / max(1, val_meta["tokens"])) * 100.0, 2
        )

        intrinsic = {
            "vocab_size": tok.get_vocab_size(),
            "train_docs_used": len(train_docs),
            "train_tokens_encoded": train_meta["tokens"],
            "train_sec": tok_sec,
            "tokens_per_word": val_meta["tokens_per_word"],
            "bytes_per_token": val_meta["bytes_per_token"],
            "plain_tokens_per_word": val_plain_meta["tokens_per_word"],
            "plain_bytes_per_token": val_plain_meta["bytes_per_token"],
            "diacritic_strip_delta_pct": delta_pct,
        }
        print(f"  intrinsic: {json.dumps(intrinsic)}", flush=True)

        run0 = run_proxy_pretrain(
            name,
            tok.get_vocab_size(),
            train_bin,
            val_bin,
            val_plain_bin,
            float(val_meta["bytes_per_token"]),
            float(val_plain_meta["bytes_per_token"]),
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            seq_len=args.seq_len,
            lr=args.lr,
            seed=base_seed,
            compile_model=args.compile,
        )
        prepared[name] = {
            "cdir": cdir,
            "vocab_size": tok.get_vocab_size(),
            "train_bin": train_bin,
            "val_bin": val_bin,
            "val_plain_bin": val_plain_bin,
            "bpt_ro": float(val_meta["bytes_per_token"]),
            "bpt_plain": float(val_plain_meta["bytes_per_token"]),
        }
        results_map[name] = {
            "name": name,
            "intrinsic": intrinsic,
            "seed_runs": [run0],
        }

    # Phase B: Pick top 2 by seed=42 val_nats_per_byte and run 2 additional seeds (3 total)
    ranked_seed0 = sorted(
        results_map.values(),
        key=lambda r: float(r["seed_runs"][0]["val_nats_per_byte"]),
    )
    top2_names = [ranked_seed0[0]["name"], ranked_seed0[1]["name"]]
    print(f"\n=== Phase B: Running extra seeds {repeat_seeds} on top-2 candidates: {top2_names} ===", flush=True)

    for name in top2_names:
        info = prepared[name]
        for s in repeat_seeds:
            run_s = run_proxy_pretrain(
                name,
                info["vocab_size"],
                info["train_bin"],
                info["val_bin"],
                info["val_plain_bin"],
                info["bpt_ro"],
                info["bpt_plain"],
                steps=args.steps,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                seq_len=args.seq_len,
                lr=args.lr,
                seed=s,
                compile_model=args.compile,
            )
            results_map[name]["seed_runs"].append(run_s)

    # Clean up temporary large .bin shards across all 4 candidates
    for info in prepared.values():
        for tmp_bin in (info["train_bin"], info["val_bin"], info["val_plain_bin"]):
            if tmp_bin.is_file():
                tmp_bin.unlink()

    final_rows: list[dict[str, Any]] = []
    for cand in candidates:
        entry = results_map[cand["name"]]
        final_rows.append(
            {
                "name": entry["name"],
                "intrinsic": entry["intrinsic"],
                "downstream_summary": summarize_seeds(entry["seed_runs"]),
            }
        )

    top2_summaries = [
        next(r for r in final_rows if r["name"] == nm)["downstream_summary"] for nm in top2_names
    ]
    mean_diff = round(abs(top2_summaries[0]["val_npb_mean"] - top2_summaries[1]["val_npb_mean"]), 5)
    max_spread = round(max(top2_summaries[0]["val_npb_spread"], top2_summaries[1]["val_npb_spread"]), 5)
    gap_exceeds_2x = mean_diff > (2.0 * max_spread)

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "protocol": "iso_article_60k_all4_plus_3seed_top2",
        "val_docs": len(val_docs),
        "train_docs_for_all_candidates": len(train_docs),
        "steps_per_run": args.steps,
        "seeds_top2": seeds[:3],
        "top2_by_seed0": top2_names,
        "top2_comparison": {
            "candidate_a": top2_names[0],
            "candidate_b": top2_names[1],
            "mean_a": top2_summaries[0]["val_npb_mean"],
            "mean_b": top2_summaries[1]["val_npb_mean"],
            "abs_mean_diff": mean_diff,
            "max_seed_spread": max_spread,
            "threshold_2x_spread": round(2.0 * max_spread, 5),
            "gap_exceeds_2x_spread": gap_exceeds_2x,
            "note": (
                "bpe_64k_aug5 has 58.2M total params vs 42.0M for 32k vocabs (same 25.17M non-embedding body)."
                if "bpe_64k_aug5" in top2_names
                else "Both top-2 candidates have identical 41.95M parameter counts."
            ),
        },
        "candidates": final_rows,
    }
    (args.out_dir / "tokenizer_ablation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out_dir / "tokenizer_ablation_chart.svg").write_text(render_svg(final_rows), encoding="utf-8")
    print(
        "\nTOKENIZER_ISO_3SEED_DONE:",
        json.dumps(report["top2_comparison"]),
        flush=True,
    )


if __name__ == "__main__":
    main()
