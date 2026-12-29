#!/usr/bin/env python3
"""Controlled WSD Cooldown (Annealing) Dosage Ablation on RO-native `bpe-64k-ro70` Tokenizer.

Branches from a single shared WSD stable-phase checkpoint (`stable_base.safetensors`) and
sweeps ONLY the Romanian Core Identity Pack dosage (`0%`, `5%`, `15%`, `30%`) while holding
plain-RO augmentation fixed (`20%`), LR decay schedule (`peak_lr -> 1e-5`), token budget
(`1,000` opt steps = `32.8M` tokens), and fixed validation seed (`eval_seed=10042`) constant.

Evaluates BEFORE and AFTER on 3 axes:
  1. General held-out Romanian LM (`val_bpb` & `val_plain_bpb`, checking catastrophic forgetting)
  2. Target Romanian Core Identity probes (16 probes x diacritics/plain = 32 completions)
  3. Strictly disjoint held-out Romanian facts (from `verified_heldout_probes.json`, x2 = ~122 completions)

Stdlib-only math, aggregation, Markdown, and SVG helpers allow unit tests to run anywhere.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

LN2 = math.log(2.0)


def nats_to_bpb(nats_per_byte: float) -> float:
    return round(nats_per_byte / LN2, 5)


def compute_mix_weights(identity_pct: float, plain_pct: float) -> dict[str, float]:
    if identity_pct < 0 or plain_pct < 0 or (identity_pct + plain_pct) > 100.0:
        raise ValueError(f"Invalid mix percentages: identity={identity_pct}, plain={plain_pct}")
    general_pct = round(100.0 - identity_pct - plain_pct, 4)
    return {
        "general_pct": general_pct,
        "plain_pct": round(plain_pct, 4),
        "identity_pct": round(identity_pct, 4),
    }


def build_dosage_markdown(arms: list[dict[str, Any]], base_summary: dict[str, Any] | None = None) -> str:
    arms_sorted = sorted(arms, key=lambda a: float(a["mix"]["identity_pct"]))
    lines = [
        "# Controlled WSD Cooldown (Annealing) Dosage Ablation (`bpe-64k-ro70`)",
        "",
        "## What Is Tested, Experimental Controls & Engineering Decision",
        "",
        "- **Task:** Sweeps the Romanian Core Identity Pack mixing dosage (`0%`, `5%`, `15%`, `30%`) during the final Warmup-Stable-Decay (WSD) cooldown phase to find the sweet spot between gaining Romanian factual recall and avoiding catastrophic forgetting on general Romanian language modeling.",
        "- **Controls:** All 4 arms start from the **exact same WSD stable-phase checkpoint** (`124.7M` params, `12L/768d/12Q/4KV` GQA + QK-Norm + SwiGLU + tied `64,000` embeddings using RO-native Apache-2.0 `bpe-64k-ro70`, trained `118.0M` tokens on `rowiki-20251229`), running identical `1,000`-step cooldowns (`32.8M` tokens, linear LR decay `6e-4 → 1e-5`, fixed `20%` diacritic-stripped general RO, fixed `eval_seed=10042`).",
        "- **What this fixes:** Prevents over-annealing on curated Romanian identity packs during cooldown by measuring general `val_bpb`, plain-ASCII `val_plain_bpb`, target identity recall (`16` probes × `2`), and strictly disjoint held-out factual recall (`61` probes × `2`) side by side.",
        "",
        "![WSD Cooldown Dosage Ablation](anneal_dosage_chart.svg)",
        "",
        "## Cross-Dosage Results (`Before` = Shared WSD Stable Base → `After` = Post-Cooldown)",
        "",
        "| Identity Dosage (`Gen/Plain/Id`) | `val_bpb` (RO) `Before → After` (Δ) | `val_plain_bpb` `Before → After` (Δ) | Core Identity Recall (`16` probes) | Strictly Disjoint Held-Out Facts | GPU / Runtime |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for a in arms_sorted:
        m = a["mix"]
        bef, aft = a["before"], a["after"]
        bpb_b, bpb_a = bef["val_bpb"], aft["val_bpb"]
        pl_b, pl_a = bef["val_plain_bpb"], aft["val_plain_bpb"]
        id_b = f"{bef['identity_passed']}/{bef['identity_total']}"
        id_a = f"{aft['identity_passed']}/{aft['identity_total']}"
        ho_b = f"{bef['heldout_passed']}/{bef['heldout_total']}"
        ho_a = f"{aft['heldout_passed']}/{aft['heldout_total']}"
        lines.append(
            f"| **`{int(m['identity_pct'])}%`** (`{int(m['general_pct'])}/{int(m['plain_pct'])}/{int(m['identity_pct'])}`) "
            f"| `{bpb_b:.4f}` → **`{bpb_a:.4f}`** (`{bpb_a - bpb_b:+.4f}`) "
            f"| `{pl_b:.4f}` → **`{pl_a:.4f}`** (`{pl_a - pl_b:+.4f}`) "
            f"| `{id_b}` → **`{id_a}`** (`{aft['identity_passed'] - bef['identity_passed']:+d}`) "
            f"| `{ho_b}` → **`{ho_a}`** (`{aft['heldout_passed'] - bef['heldout_passed']:+d}`) "
            f"| `{a.get('gpu', 'gpu')}` ({a.get('elapsed_sec', 0):.0f}s) |"
        )
    if base_summary:
        lines.extend(
            [
                "",
                f"- **Shared WSD Stable Base:** `{base_summary.get('params', 0):,}` params, `{base_summary.get('tokens_seen', 0)/1e6:.1f}M` stable tokens, best `val_npb={base_summary.get('best_val_nats_per_byte')}` (`{nats_to_bpb(float(base_summary.get('best_val_nats_per_byte', 0))):.4f}` bpb) on `{base_summary.get('gpu', 'RTX 5090')}`.",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def render_dosage_svg(arms: list[dict[str, Any]]) -> str:
    arms_sorted = sorted(arms, key=lambda a: float(a["mix"]["identity_pct"]))
    w, h = 820, 320
    pl, pr, pt, pb = 72, 72, 52, 54
    pw, ph = w - pl - pr, h - pt - pb
    xs = [float(a["mix"]["identity_pct"]) for a in arms_sorted]
    bpbs = [float(a["after"]["val_bpb"]) for a in arms_sorted]
    id_pcts = [100.0 * a["after"]["identity_passed"] / max(1, a["after"]["identity_total"]) for a in arms_sorted]
    ho_pcts = [100.0 * a["after"]["heldout_passed"] / max(1, a["after"]["heldout_total"]) for a in arms_sorted]

    xmin, xmax = 0.0, max(30.0, max(xs) if xs else 30.0)
    bmin, bmax = min(bpbs) - 0.02, max(bpbs) + 0.02
    if bmax <= bmin:
        bmax = bmin + 0.1

    def sx(v: float) -> float:
        return pl + ((v - xmin) / max(1e-9, xmax - xmin)) * pw

    def sy_pct(v: float) -> float:
        return pt + (1.0 - v / 100.0) * ph

    def sy_bpb(v: float) -> float:
        return pt + (1.0 - (v - bmin) / max(1e-9, bmax - bmin)) * ph

    p_id = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy_pct(y):.1f}" for i, (x, y) in enumerate(zip(xs, id_pcts)))
    p_ho = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy_pct(y):.1f}" for i, (x, y) in enumerate(zip(xs, ho_pcts)))
    p_bpb = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy_bpb(y):.1f}" for i, (x, y) in enumerate(zip(xs, bpbs)))

    dots = []
    for x, ip, hp, bp in zip(xs, id_pcts, ho_pcts, bpbs):
        dots.append(f'<circle cx="{sx(x):.1f}" cy="{sy_pct(ip):.1f}" r="4.5" fill="#1d4ed8"/>')
        dots.append(f'<circle cx="{sx(x):.1f}" cy="{sy_pct(hp):.1f}" r="4.5" fill="#059669"/>')
        dots.append(f'<circle cx="{sx(x):.1f}" cy="{sy_bpb(bp):.1f}" r="4.5" fill="#dc2626"/>')
        dots.append(f'<text x="{sx(x):.1f}" y="{h - pb + 18}" text-anchor="middle" font-size="11" fill="#3f3f46">{int(x)}%</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" style="font-family:system-ui,sans-serif">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#faf9f6"/>
  <text x="20" y="28" font-size="14" font-weight="700" fill="#18181b">RO bpe-64k-ro70 WSD Cooldown Dosage Sweep (0% / 5% / 15% / 30% Identity Mix)</text>
  <line x1="{pl}" y1="{h - pb}" x2="{w - pr}" y2="{h - pb}" stroke="#a1a1aa"/>
  <line x1="{pl}" y1="{pt}" x2="{pl}" y2="{h - pb}" stroke="#a1a1aa"/>
  <path d="{p_id}" fill="none" stroke="#1d4ed8" stroke-width="2.4"/>
  <path d="{p_ho}" fill="none" stroke="#059669" stroke-width="2.4" stroke-dasharray="6,4"/>
  <path d="{p_bpb}" fill="none" stroke="#dc2626" stroke-width="2.2"/>
  {"".join(dots)}
  <text x="{w/2:.0f}" y="{h - 12}" text-anchor="middle" font-size="10.5" fill="#52525b">Blue=Target Identity Recall (%) · Green dashed=Disjoint Held-Out Recall (%) · Red=General RO val_bpb (lower is better)</text>
</svg>
"""


def run_dosage_arm(
    data_dir: Path,
    base_ckpt: Path,
    out_dir: Path,
    identity_pct: float,
    plain_pct: float,
    steps: int,
    peak_lr: float,
    batch_size: int,
    grad_accum: int,
    seq_len: int,
    seed: int,
    eval_seed: int,
    compile_model: bool,
) -> dict[str, Any]:
    import numpy as np
    import torch
    from tokenizers import Tokenizer

    from anneal_rai100m import FACT_PROBES, STRIP_DIACRITICS, greedy_complete, load_rai_checkpoint, norm_match
    from train_rai100m import ModelConfig, RAILanguageModel, evaluate_split, sample_mmap_batch, save_safetensors_checkpoint

    mix = compute_mix_weights(identity_pct, plain_pct)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    bpt_ro = float(manifest["val"]["bytes_per_token"])
    bpt_plain = float(manifest["val_plain"]["bytes_per_token"])
    eos_id = int(manifest["eos_id"])

    train_arr = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_arr = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    val_plain_arr = np.memmap(data_dir / "val_plain.bin", dtype=np.uint16, mode="r")
    id_arr = np.memmap(data_dir / "identity_core.bin", dtype=np.uint16, mode="r")
    heldout_probes = json.loads((data_dir / "verified_heldout_probes.json").read_text(encoding="utf-8"))

    # Pre-build a 12M-token plain-RO buffer strictly from train.bin (0 val overlap)
    rng_buf = np.random.default_rng(seed + 777)
    plain_tokens: list[int] = []
    chunk_tok = 4096
    while len(plain_tokens) < 4_000_000:
        pos = int(rng_buf.integers(0, max(1, len(train_arr) - chunk_tok - 1)))
        txt = tok.decode(train_arr[pos : pos + chunk_tok].tolist())
        plain_tokens.extend(tok.encode(txt.translate(STRIP_DIACRITICS)).ids)
        plain_tokens.append(eos_id)
    plain_arr = np.asarray(plain_tokens, dtype=np.uint16)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)

    cfg = ModelConfig(
        vocab_size=tok.get_vocab_size(),
        seq_len=seq_len,
        n_layer=12,
        n_embd=768,
        n_head=12,
        n_kv_head=4,
        ffn_hidden=2048,
        use_qk_norm=True,
        dropout=0.0,
    )
    base_model = RAILanguageModel(cfg).to(device)
    load_rai_checkpoint(base_model, base_ckpt, device)

    def _eval_all(m: RAILanguageModel) -> dict[str, Any]:
        val_ro = evaluate_split(m, val_arr, batch_size, seq_len, 25, eval_seed, device)
        val_pl = evaluate_split(m, val_plain_arr, batch_size, seq_len, 25, eval_seed + 100, device)
        npb_ro = round(val_ro / bpt_ro, 5)
        npb_pl = round(val_pl / bpt_plain, 5)

        m.eval()
        id_pass = 0
        id_tot = 0
        for pr in FACT_PROBES:
            for variant in ("ro", "plain"):
                prompt = pr["prompt"] if variant == "ro" else pr["prompt"].translate(STRIP_DIACRITICS)
                comp = greedy_complete(m, tok, prompt, device, max_new=24)
                comp_n = norm_match(comp)
                ok = any(norm_match(exp) in comp_n for exp in pr["expected_any"])
                id_pass += int(ok)
                id_tot += 1

        ho_pass = 0
        ho_tot = 0
        for pr in heldout_probes:
            for variant in ("ro", "plain"):
                prompt = pr["prompt"] if variant == "ro" else pr["prompt"].translate(STRIP_DIACRITICS)
                comp = greedy_complete(m, tok, prompt, device, max_new=24)
                comp_n = norm_match(comp)
                ok = any(norm_match(exp) in comp_n for exp in pr["expected_any"])
                ho_pass += int(ok)
                ho_tot += 1
        m.train()
        return {
            "val_nats_per_byte": npb_ro,
            "val_plain_nats_per_byte": npb_pl,
            "val_bpb": nats_to_bpb(npb_ro),
            "val_plain_bpb": nats_to_bpb(npb_pl),
            "identity_passed": id_pass,
            "identity_total": id_tot,
            "heldout_passed": ho_pass,
            "heldout_total": ho_tot,
        }

    t0 = time.perf_counter()
    before_metrics = _eval_all(base_model)
    print(f"[arm id={identity_pct:.0f}% BEFORE] {before_metrics}", flush=True)

    model = torch.compile(base_model) if compile_model else base_model
    opt = torch.optim.AdamW(base_model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    rng = np.random.default_rng(seed)

    p_id = mix["identity_pct"] / 100.0
    p_pl = mix["plain_pct"] / 100.0

    for step in range(1, steps + 1):
        # Linear WSD cooldown decay: peak_lr -> 1e-5
        lr_val = max(1e-5, peak_lr * (1.0 - step / max(1, steps)))
        for pg in opt.param_groups:
            pg["lr"] = lr_val

        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            u = float(rng.random())
            if u < p_id:
                src = id_arr
            elif u < p_id + p_pl:
                src = plain_arr
            else:
                src = train_arr
            x, y = sample_mmap_batch(src, batch_size, seq_len, rng, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = model(x, y)
            assert loss is not None
            (loss / grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        opt.step()

        if step % 250 == 0 or step == steps:
            vr = evaluate_split(base_model, val_arr, batch_size, seq_len, 25, eval_seed, device)
            print(
                f"  [arm id={identity_pct:.0f}% step {step}/{steps}] lr={lr_val:.2e} "
                f"val_bpb={nats_to_bpb(vr / bpt_ro):.4f} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    after_metrics = _eval_all(base_model)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_sha = save_safetensors_checkpoint(base_model, out_dir / "annealed_model.safetensors")
    report = {
        "tokenizer": "bpe-64k-ro70",
        "gpu": gpu_name,
        "steps": steps,
        "cooldown_tokens": steps * batch_size * grad_accum * seq_len,
        "peak_lr": peak_lr,
        "seed": seed,
        "eval_seed": eval_seed,
        "mix": mix,
        "before": before_metrics,
        "after": after_metrics,
        "checkpoint_sha256": ckpt_sha,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "dosage_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"ARM_DONE [id={identity_pct:.0f}%]: {after_metrics} ({report['elapsed_sec']}s)", flush=True)
    return report


def aggregate_dosage(out_dir: Path) -> None:
    arm_files = sorted(out_dir.glob("arm_*/dosage_report.json"))
    if not arm_files:
        arm_files = sorted(out_dir.glob("*_dosage_report.json"))
    if not arm_files:
        raise FileNotFoundError(f"No dosage_report.json files found in {out_dir}")
    arms = [json.loads(p.read_text(encoding="utf-8")) for p in arm_files]
    base_p = out_dir / "stable_base_summary.json"
    base_summary = json.loads(base_p.read_text(encoding="utf-8")) if base_p.is_file() else None
    (out_dir / "ANNEAL_DOSAGE_REPORT.md").write_text(build_dosage_markdown(arms, base_summary), encoding="utf-8")
    (out_dir / "anneal_dosage_chart.svg").write_text(render_dosage_svg(arms), encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps({"base": base_summary, "arms": arms}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"AGGREGATED_ANNEAL_DOSAGE ({len(arms)} arms) -> {out_dir / 'ANNEAL_DOSAGE_REPORT.md'}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--aggregate", action="store_true")
    p.add_argument("--data-dir", type=Path, default=Path("/work/data"))
    p.add_argument("--base-ckpt", type=Path, default=Path("/work/results/stable_base/best_model.safetensors"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--identity-pct", type=float, default=15.0)
    p.add_argument("--plain-pct", type=float, default=20.0)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--peak-lr", type=float, default=6e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-seed", type=int, default=10042)
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()
    if args.aggregate:
        aggregate_dosage(args.out_dir)
    else:
        run_dosage_arm(
            args.data_dir,
            args.base_ckpt,
            args.out_dir,
            args.identity_pct,
            args.plain_pct,
            args.steps,
            args.peak_lr,
            args.batch_size,
            args.grad_accum,
            args.seq_len,
            args.seed,
            args.eval_seed,
            args.compile,
        )


if __name__ == "__main__":
    main()
