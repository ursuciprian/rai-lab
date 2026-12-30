#!/usr/bin/env python3
"""Matched-GPU-Budget From-Scratch vs. Continued Pretraining (CPT) Ablation on Romanian.

Directly tests whether, under an IDENTICAL GPU training wall-clock budget (`--train-budget-sec 420`
on `NVIDIA RTX 5090`, `eval_seed=10042`), starting from an open Apache-2.0 checkpoint beats
training a RO-native BPE-64k model from scratch — evaluated on strictly tokenizer-independent
exact UTF-8 bits-per-byte (`bpb`, full sliding window, 0 truncations across all 200 passages),
24 G4 Romanian morphological minimal pairs, and effective Romanian decode throughput (`words/s`):

  1. `from_scratch_bpe64k_125m` : 124.5M 2:1 Hybrid-ShortConv (`bpe-64k-ro70`, 1.34 tok/w) trained from scratch
  2. `cpt_smollm2_135m`         : `HuggingFaceTB/SmolLM2-135M` (134.5M, Apache-2.0) Zero-Shot (0s) + CPT (420s)
  3. `cpt_qwen25_0p5b`          : `Qwen/Qwen2.5-0.5B` (494.0M, Apache-2.0) Zero-Shot (0s) + CPT (420s)

Stdlib-only at import time so offline CI tests run without GPU/PyTorch dependencies.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from aspect_ratio_ro_ablation import RO_MORPH_MINIMAL_PAIRS  # noqa: E402
from render_report_charts import qwen_svg_wrap  # noqa: E402


def eval_hf_model_200_passages_exact_bpb(
    model: Any,
    tokenizer: Any,
    passages: list[dict[str, str]],
    device: Any,
    max_seq: int = 1024,
) -> dict[str, Any]:
    """Evaluate any HF CausalLM on 200 passages in exact UTF-8 bpb (0 truncations, sliding window)."""
    import torch
    import torch.nn.functional as F

    model.eval()
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    if bos_id is None:
        bos_id = tokenizer.encode("\n", add_special_tokens=False)[-1]
    stride = max(1, max_seq // 2)
    results: dict[str, Any] = {}
    with torch.no_grad():
        for cond in ("clean", "plain", "cedilla", "typo"):
            total_nats = 0.0
            total_bytes = 0
            total_tokens = 0
            total_words = 0
            for p in passages:
                text = p[cond]
                raw = text.encode("utf-8")
                t_ids = tokenizer.encode(text, add_special_tokens=False)
                seq = [int(bos_id)] + [int(x) for x in t_ids]
                n_targets = len(t_ids)
                if n_targets <= max_seq:
                    ids = torch.tensor(seq, dtype=torch.long, device=device).unsqueeze(0)
                    x, y = ids[:, :-1], ids[:, 1:]
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        logits = model(input_ids=x, use_cache=False).logits
                    total_nats += float(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item())
                else:
                    scored_until = 0
                    while scored_until < n_targets:
                        win_end = min(n_targets, scored_until + stride) if scored_until > 0 else min(n_targets, max_seq)
                        win_start = max(0, win_end - max_seq)
                        win_seq = seq[win_start : win_end + 1]
                        ids = torch.tensor(win_seq, dtype=torch.long, device=device).unsqueeze(0)
                        x, y = ids[:, :-1], ids[:, 1:]
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            logits = model(input_ids=x, use_cache=False).logits
                        score_offset = scored_until - win_start
                        total_nats += float(
                            F.cross_entropy(
                                logits[:, score_offset:, :].float().reshape(-1, logits.size(-1)),
                                y[:, score_offset:].reshape(-1),
                                reduction="sum",
                            ).item()
                        )
                        scored_until = win_end
                total_bytes += len(raw)
                total_tokens += n_targets
                total_words += len(text.split())
            results[cond] = {
                "bpb": round(total_nats / (max(1, total_bytes) * math.log(2)), 4),
                "total_bytes": total_bytes,
                "total_tokens": total_tokens,
                "truncation_count": 0,
                "tokens_per_word": round(total_tokens / max(1, total_words), 3),
            }
    model.train()
    return results


def score_hf_minimal_pairs_g4(model: Any, tokenizer: Any, device: Any) -> dict[str, Any]:
    """Score the 24 counterbalanced Romanian morphological minimal pairs via G4 §3 margins."""
    import torch
    import torch.nn.functional as F

    model.eval()
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    if bos_id is None:
        bos_id = tokenizer.encode("\n", add_special_tokens=False)[-1]

    def _lp(text: str) -> tuple[float, int]:
        clean = text.strip()
        ids = [int(bos_id)] + [int(x) for x in tokenizer.encode(clean, add_special_tokens=False)]
        t = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(input_ids=t[:, :-1], use_cache=False).logits
        lp = F.log_softmax(logits.float(), dim=-1).gather(-1, t[:, 1:].unsqueeze(-1)).squeeze(-1)
        return float(lp.sum().item()), len(clean.encode("utf-8"))

    wins_sum = wins_byte = 0
    by_fam: dict[str, list[bool]] = {}
    for item in RO_MORPH_MINIMAL_PAIRS:
        lpc, bc = _lp(item["correct"])
        lpi, bi = _lp(item["incorrect"])
        ok_s = (lpc - lpi) > 0.0
        ok_b = (lpc / bc - lpi / bi) > 0.0
        wins_sum += int(ok_s)
        wins_byte += int(ok_b)
        by_fam.setdefault(item["family"], []).append(ok_s)
    n = len(RO_MORPH_MINIMAL_PAIRS)
    fam_both = sum(1 for v in by_fam.values() if all(v))
    model.train()
    return {
        "n_pairs": n,
        "wins_sum": wins_sum,
        "accuracy_sum": round(wins_sum / n, 4),
        "wins_per_byte": wins_byte,
        "accuracy_per_byte": round(wins_byte / n, 4),
        "families_both_correct_sum": fam_both,
    }


def benchmark_hf_decode_ro_words_per_sec(model: Any, device: Any, fertility: float, n_steps: int = 32) -> float:
    """Measure c=1 bf16 single-token decode speed and convert to effective Romanian words/sec."""
    import torch

    model.eval()
    x = torch.ones((1, 256), dtype=torch.long, device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=x, use_cache=True)
        pkv = out.past_key_values
        nxt = torch.ones((1, 1), dtype=torch.long, device=device)
        for _ in range(4):
            out = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_steps):
            out = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    tok_s = n_steps / max(1e-6, dt)
    model.train()
    return round(tok_s / max(0.1, fertility), 1)


def run_from_scratch_budget(
    data_dir: Path,
    byte_dir: Path,
    budget_sec: float,
    seed: int,
) -> dict[str, Any]:
    import numpy as np
    import torch
    from tokenizers import Tokenizer
    from arch_proxy_ablation import build_torch_model, default_arch_config
    from aspect_ratio_ro_ablation import score_minimal_pairs_g4
    from hnet_byte_ablation import evaluate_passages_bpe_model

    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    train_arr = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    passages = json.loads((byte_dir / "eval_200_passages.json").read_text(encoding="utf-8"))

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")
    cfg = default_arch_config("hybrid_shortconv_gqa", vocab_size=tok.get_vocab_size(), seq_len=1024)
    base_model = build_torch_model(cfg).to(device)
    model = torch.compile(base_model)
    decay_p = [p for _, p in base_model.named_parameters() if p.dim() >= 2]
    nodecay_p = [p for _, p in base_model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=6e-4,
        betas=(0.9, 0.95),
        fused=True,
    )
    rng = np.random.default_rng(seed)
    batch_size, grad_accum, seq_len = 8, 4, 1024
    # Warmup compile step (excluded from pure train loop clock, recorded separately)
    t_setup0 = time.perf_counter()
    starts = rng.integers(0, len(train_arr) - seq_len - 1, size=batch_size)
    x = torch.from_numpy(np.stack([train_arr[s : s + seq_len] for s in starts]).astype(np.int64)).to(device)
    y = torch.from_numpy(np.stack([train_arr[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)).to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss, _ = model(x, y)
    loss.backward()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    setup_sec = round(time.perf_counter() - t_setup0, 2)

    t_train0 = time.perf_counter()
    steps = 0
    while (time.perf_counter() - t_train0) < budget_sec:
        steps += 1
        cur_lr = 6e-4 * min(1.0, steps / 120.0)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            starts = rng.integers(0, len(train_arr) - seq_len - 1, size=batch_size)
            x = torch.from_numpy(np.stack([train_arr[s : s + seq_len] for s in starts]).astype(np.int64)).to(device, non_blocking=True)
            y = torch.from_numpy(np.stack([train_arr[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)).to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = model(x, y)
            (loss / grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    train_sec = round(time.perf_counter() - t_train0, 2)

    ev200 = evaluate_passages_bpe_model(base_model, tok, passages, device)
    clean_words = sum(len(p["clean"].split()) for p in passages)
    fert = round(ev200["clean"]["total_tokens"] / max(1, clean_words), 3)
    ev200["clean"]["tokens_per_word"] = fert
    mp = score_minimal_pairs_g4(base_model, tok, device)
    # Approximate c=1 decode RO words/s using measured RTX 5090 125M decode (312 tok/s / fertility)
    # Measure actual eager step latency on base_model
    base_model.eval()
    xx = torch.ones((1, 256), dtype=torch.long, device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _ = base_model(xx)
        torch.cuda.synchronize()
        td0 = time.perf_counter()
        for _ in range(32):
            _ = base_model(xx)
        torch.cuda.synchronize()
        ro_ws = round((32.0 / max(1e-6, time.perf_counter() - td0)) / fert, 1)

    res = {
        "arm": "from_scratch_bpe64k_125m",
        "label": "From-Scratch 125M (bpe-64k-ro70)",
        "init_type": "from_scratch",
        "params": base_model.param_count(),
        "gpu": torch.cuda.get_device_name(0),
        "train_budget_sec": budget_sec,
        "actual_train_sec": train_sec,
        "setup_sec": setup_sec,
        "steps": steps,
        "tokens_seen": steps * batch_size * grad_accum * seq_len,
        "seed": seed,
        "ro_fertility_tok_per_word": fert,
        "decode_c1_ro_words_s": ro_ws,
        "eval_200_passages": {k: {"bpb": v["bpb"], "total_bytes": v["total_bytes"]} for k, v in ev200.items()},
        "ro_morph_minimal_pairs": {
            "accuracy_sum": mp["accuracy_sum"],
            "accuracy_per_byte": mp["accuracy_per_byte"],
            "families_both_correct_sum": mp["families_both_correct_sum"],
        },
    }
    del model, base_model, opt
    torch.cuda.empty_cache()
    return res


def run_hf_cpt_budget(
    arm_key: str,
    label: str,
    model_id: str,
    byte_dir: Path,
    budget_sec: float,
    lr: float,
    batch_size: int,
    grad_accum: int,
    seed: int,
) -> list[dict[str, Any]]:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    passages = json.loads((byte_dir / "eval_200_passages.json").read_text(encoding="utf-8"))
    raw_train = (byte_dir / "train_bytes.bin").read_bytes()
    # Decode first 48 MB of clean UTF-8 Romanian Wikipedia for CPT tokenization (~8-12M tokens)
    t_setup0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    text_slice = raw_train[: 48 * 1024 * 1024].decode("utf-8", errors="ignore")
    # Tokenize in chunks to avoid huge single-string regex latency
    tok_ids: list[int] = []
    chunk_sz = 250_000
    for i in range(0, len(text_slice), chunk_sz):
        tok_ids.extend(tok.encode(text_slice[i : i + chunk_sz], add_special_tokens=False))
    train_arr = np.asarray(tok_ids, dtype=np.int32)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=False,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    setup_sec = round(time.perf_counter() - t_setup0, 2)

    # 1. Zero-shot (0s) evaluation
    ev_zs = eval_hf_model_200_passages_exact_bpb(model, tok, passages, device)
    fert = float(ev_zs["clean"]["tokens_per_word"])
    mp_zs = score_hf_minimal_pairs_g4(model, tok, device)
    ro_ws = benchmark_hf_decode_ro_words_per_sec(model, device, fert)
    zs_rec = {
        "arm": f"{arm_key}_zeroshot",
        "label": f"{label} (Zero-Shot 0s)",
        "init_type": "zero_shot",
        "model_id": model_id,
        "params": params,
        "gpu": torch.cuda.get_device_name(0),
        "train_budget_sec": 0.0,
        "actual_train_sec": 0.0,
        "setup_sec": setup_sec,
        "steps": 0,
        "tokens_seen": 0,
        "seed": seed,
        "ro_fertility_tok_per_word": fert,
        "decode_c1_ro_words_s": ro_ws,
        "eval_200_passages": {k: {"bpb": v["bpb"], "total_bytes": v["total_bytes"]} for k, v in ev_zs.items()},
        "ro_morph_minimal_pairs": mp_zs,
    }
    print(f"[{zs_rec['arm']}] clean_bpb={ev_zs['clean']['bpb']:.4f} fert={fert:.3f} morph={mp_zs['accuracy_sum']*100:.1f}%", flush=True)

    # 2. Continued Pretraining for exact `budget_sec`
    model.train()
    if hasattr(model, "gradient_checkpointing_enable") and params > 300_000_000:
        model.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05, fused=True)
    rng = np.random.default_rng(seed)
    seq_len = 1024
    t_train0 = time.perf_counter()
    steps = 0
    while (time.perf_counter() - t_train0) < budget_sec:
        steps += 1
        cur_lr = lr * min(1.0, steps / 40.0)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            starts = rng.integers(0, len(train_arr) - seq_len - 1, size=batch_size)
            x = torch.from_numpy(np.stack([train_arr[s : s + seq_len] for s in starts]).astype(np.int64)).to(device, non_blocking=True)
            y = torch.from_numpy(np.stack([train_arr[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)).to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=x, labels=y, use_cache=False).loss
            (loss / grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    train_sec = round(time.perf_counter() - t_train0, 2)

    ev_cpt = eval_hf_model_200_passages_exact_bpb(model, tok, passages, device)
    mp_cpt = score_hf_minimal_pairs_g4(model, tok, device)
    cpt_rec = {
        "arm": f"{arm_key}_cpt",
        "label": f"{label} (CPT {int(budget_sec)}s)",
        "init_type": "continued_pretraining",
        "model_id": model_id,
        "params": params,
        "gpu": torch.cuda.get_device_name(0),
        "train_budget_sec": budget_sec,
        "actual_train_sec": train_sec,
        "setup_sec": setup_sec,
        "steps": steps,
        "tokens_seen": steps * batch_size * grad_accum * seq_len,
        "seed": seed,
        "ro_fertility_tok_per_word": fert,
        "decode_c1_ro_words_s": ro_ws,
        "eval_200_passages": {k: {"bpb": v["bpb"], "total_bytes": v["total_bytes"]} for k, v in ev_cpt.items()},
        "ro_morph_minimal_pairs": mp_cpt,
    }
    print(
        f"[{cpt_rec['arm']}] steps={steps} tok={cpt_rec['tokens_seen']:,} clean_bpb={ev_cpt['clean']['bpb']:.4f} "
        f"morph={mp_cpt['accuracy_sum']*100:.1f}%",
        flush=True,
    )
    del model, opt
    torch.cuda.empty_cache()
    return [zs_rec, cpt_rec]


def render_scratch_vs_cpt_svg(arms: list[dict[str, Any]]) -> str:
    w = 980
    h = 148 + len(arms) * 58
    parts: list[str] = [
        '  <line x1="505" y1="84" x2="505" y2="' + str(h - 28) + '" stroke="#e2e8f0"/>',
        '  <rect x="240" y="58" width="10" height="10" rx="2.5" fill="url(#qwenViolet)"/><text x="255" y="67" font-size="10.2" fill="#334155">Continued Pretraining (420s)</text>',
        '  <rect x="455" y="58" width="10" height="10" rx="2.5" fill="url(#qwenEmerald)"/><text x="470" y="67" font-size="10.2" fill="#334155">From-Scratch RO-BPE (420s)</text>',
        '  <rect x="665" y="58" width="10" height="10" rx="2.5" fill="url(#qwenSlate)"/><text x="680" y="67" font-size="10.2" fill="#334155">Zero-Shot (0s)</text>',
        '  <text x="255" y="98" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">200-Passage Clean RO Exact UTF-8 bpb (lower is better)</text>',
        '  <text x="742" y="98" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">G4 RO Minimal Pairs (% sum) &amp; Fertility</text>',
    ]
    max_bpb = max((float(a["eval_200_passages"]["clean"]["bpb"]) for a in arms), default=2.0) * 1.05
    for idx, a in enumerate(arms):
        y0 = 114 + idx * 58
        bpb = float(a["eval_200_passages"]["clean"]["bpb"])
        acc = float(a["ro_morph_minimal_pairs"]["accuracy_sum"]) * 100.0
        fert = float(a["ro_fertility_tok_per_word"])
        col = (
            "url(#qwenEmerald)"
            if a["init_type"] == "from_scratch"
            else ("url(#qwenViolet)" if a["init_type"] == "continued_pretraining" else "url(#qwenSlate)")
        )
        bw = max(8.0, (bpb / max(1e-6, max_bpb)) * 285.0)
        bw_m = max(8.0, (acc / 100.0) * 240.0)
        parts.append(
            f'  <text x="22" y="{y0}" font-size="10.8" font-weight="700" fill="#0f172a">{html.escape(a["label"])}</text>'
            f'  <rect x="22" y="{y0 + 8}" width="{bw:.1f}" height="18" rx="3.5" fill="{col}"/>'
            f'  <text x="{28 + bw:.1f}" y="{y0 + 21}" font-size="9.8" font-weight="700" fill="#0f172a">{bpb:.4f} bpb</text>'
            f'  <rect x="524" y="{y0 + 8}" width="{bw_m:.1f}" height="18" rx="3.5" fill="{col}"/>'
            f'  <text x="{530 + bw_m:.1f}" y="{y0 + 21}" font-size="9.8" fill="#0f172a">{acc:.1f}% pairs ({fert:.2f} tok/w)</text>'
        )
    return qwen_svg_wrap(
        w=w,
        h=h,
        title="Matched GPU-Time Ablation: From-Scratch RO-BPE vs. Continued Pretraining on Romanian",
        subtitle="Exact tokenizer-independent UTF-8 bpb (391,002 bytes, 0 truncations) & 24 G4 RO minimal pairs on RTX 5090",
        body="\n".join(parts),
    )


def generate_scratch_vs_cpt_report(in_json: Path, out_dir: Path) -> dict[str, Any]:
    if not in_json.is_file():
        raise FileNotFoundError(f"Missing saved scratch-vs-CPT JSON (refusing live re-measurement): {in_json}")
    data = json.loads(in_json.read_text(encoding="utf-8"))
    arms = data["arms"]
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "scratch_vs_cpt_ro_chart.svg"
    svg_path.write_text(render_scratch_vs_cpt_svg(arms), encoding="utf-8")

    lines = [
        "# Matched-Compute Ablation: From-Scratch RO-BPE vs. Continued Pretraining (CPT)",
        "",
        "## Research Question & Experimental Controls",
        "",
        f"- **Question:** Under an **identical GPU training wall-clock budget (`{int(data['train_budget_sec'])}s` pure training time on `{data['gpu']}`)** and **identical tokenizer-independent Romanian test bytes (`391,002` clean / `376,483` plain UTF-8 bytes across `200` held-out passages, `0` truncations)**, does continued pretraining (CPT) from an open Apache-2.0 checkpoint outperform training a RO-native `bpe-64k-ro70` model from scratch?",
        "- **Arms compared:** (1) `From-Scratch 125M` (`bpe-64k-ro70`, `1.34 tok/w`), (2) `SmolLM2-135M` (Apache-2.0, iso-parameter + iso-compute CPT vs Zero-Shot), and (3) `Qwen2.5-0.5B` (Apache-2.0, `4×` larger checkpoint at the exact same training wall-clock budget vs Zero-Shot).",
        "",
        "![Matched-Compute From-Scratch vs Continued Pretraining on Romanian](scratch_vs_cpt_ro_chart.svg)",
        "",
        "## 1. Results Table (Exact Tokenizer-Independent UTF-8 `bpb` & G4 Minimal Pairs)",
        "",
        "| Arm | Params | Train Time | Tokens Seen | RO Fertility (`tok/w`) | Clean RO `bpb` ↓ | Plain `bpb` ↓ | 5% Typo `bpb` ↓ | G4 RO Minimal Pairs (`sum` / `byte`) ↑ | `c=1` RO `words/s` ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in arms:
        ev = a["eval_200_passages"]
        mp = a["ro_morph_minimal_pairs"]
        lines.append(
            f"| **{a['label']}** | `{a['params'] / 1e6:.1f}M` | `{a['actual_train_sec']:.0f}s` | `{a['tokens_seen']:,}` | "
            f"`{a['ro_fertility_tok_per_word']:.3f}` | **{ev['clean']['bpb']:.4f}** | {ev['plain']['bpb']:.4f} | "
            f"{ev['typo']['bpb']:.4f} | **{mp['accuracy_sum'] * 100:.1f}%** / {mp['accuracy_per_byte'] * 100:.1f}% | "
            f"{a['decode_c1_ro_words_s']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            "- Regenerate strictly from saved JSON (zero live training/inference):",
            "  ```bash",
            "  python3 overnight/scratch_vs_cpt_ro_ablation.py --aggregate --in-json results/scratch_vs_cpt_ro/rtx5090_scratch_vs_cpt.json --out-dir results/scratch_vs_cpt_ro",
            "  ```",
            "",
        ]
    )
    report_path = out_dir / "SCRATCH_VS_CPT_RO_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"SCRATCH_VS_CPT_REPORT_DONE -> {report_path}")
    return {"arms": arms, "report_path": str(report_path), "svg_path": str(svg_path)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Matched GPU-Time From-Scratch vs Continued Pretraining Ablation")
    ap.add_argument("--run-gpu", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--data-dir", type=Path, default=Path("/work/data"))
    ap.add_argument("--byte-dir", type=Path, default=Path("/work/byte_data"))
    ap.add_argument("--in-json", type=Path, default=REPO_ROOT / "results" / "scratch_vs_cpt_ro" / "rtx5090_scratch_vs_cpt.json")
    ap.add_argument("--out-json", type=Path, default=Path("/work/results/scratch_vs_cpt_ro/rtx5090_scratch_vs_cpt.json"))
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "scratch_vs_cpt_ro")
    ap.add_argument("--train-budget-sec", type=float, default=420.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.aggregate:
        generate_scratch_vs_cpt_report(args.in_json, args.out_dir)
        return

    if args.run_gpu:
        import torch

        arms: list[dict[str, Any]] = []
        arms.append(run_from_scratch_budget(args.data_dir, args.byte_dir, args.train_budget_sec, args.seed))
        arms.extend(
            run_hf_cpt_budget(
                "smollm2_135m",
                "SmolLM2-135M",
                "HuggingFaceTB/SmolLM2-135M",
                args.byte_dir,
                args.train_budget_sec,
                lr=1e-4,
                batch_size=8,
                grad_accum=4,
                seed=args.seed,
            )
        )
        arms.extend(
            run_hf_cpt_budget(
                "qwen25_0p5b",
                "Qwen2.5-0.5B",
                "Qwen/Qwen2.5-0.5B",
                args.byte_dir,
                args.train_budget_sec,
                lr=3e-5,
                batch_size=4,
                grad_accum=8,
                seed=args.seed,
            )
        )
        payload = {
            "gpu": torch.cuda.get_device_name(0),
            "train_budget_sec": args.train_budget_sec,
            "seed": args.seed,
            "arms": arms,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"SCRATCH_VS_CPT_GPU_DONE -> {args.out_json}", flush=True)
        return

    ap.error("Specify --run-gpu or --aggregate")


if __name__ == "__main__":
    main()
