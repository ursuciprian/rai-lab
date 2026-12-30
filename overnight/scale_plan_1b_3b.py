#!/usr/bin/env python3
"""RAI 1B & 3B SOTA Scaling, FSDP2 Memory, KV-Cache, Muon vs AdamW & Cluster Sizing Calculator.

Computes exact parameter counts, FSDP2 bf16 training VRAM (weights + grads + Muon/AdamW states),
long-context (8k / 32k) serving KV-cache savings (Dense-GQA vs 2:1 Hybrid-ShortConv vs 3:1 Hybrid-SWA W=128),
and conservative wall-clock & EUR budgets across 8x H100 and 8x B200 clusters.
"""

from __future__ import annotations

import argparse
import html
import json
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from render_report_charts import _grid_x, qwen_svg_wrap  # noqa: E402


@dataclass(frozen=True)
class ScaleSpec:
    name: str
    arch: str  # "dense_gqa" | "hybrid_shortconv_gqa" | "hybrid_swa_gqa"
    n_layer: int
    d_model: int
    n_head: int
    n_kv_head: int
    ffn_hidden: int
    vocab_size: int = 64000
    tie_embeddings: bool = False
    conv_kernel: int = 4
    swa_window: int = 128
    train_tokens_b: float = 50.0


def layer_pattern(arch: str, n_layer: int) -> list[str]:
    if arch == "dense_gqa":
        return ["full_gqa"] * n_layer
    if arch == "hybrid_shortconv_gqa":
        return ["full_gqa" if (i + 1) % 3 == 0 else "shortconv" for i in range(n_layer)]
    if arch == "hybrid_swa_gqa":
        return ["full_gqa" if (i + 1) % 4 == 0 else "swa_gqa" for i in range(n_layer)]
    raise ValueError(arch)


def exact_params(spec: ScaleSpec) -> int:
    head_dim = spec.d_model // spec.n_head
    embed = spec.vocab_size * spec.d_model * (1 if spec.tie_embeddings else 2) + spec.d_model
    total = embed
    for lt in layer_pattern(spec.arch, spec.n_layer):
        total += 2 * spec.d_model + 3 * spec.d_model * spec.ffn_hidden
        if lt in ("full_gqa", "swa_gqa"):
            qkv = (spec.n_head + 2 * spec.n_kv_head) * head_dim
            total += spec.d_model * qkv + spec.d_model * spec.d_model + 2 * head_dim
        else:
            total += spec.d_model * (2 * spec.d_model) + spec.d_model * spec.conv_kernel + spec.d_model * spec.d_model
    return total


def kv_cache_gb(spec: ScaleSpec, ctx_len: int, batch_size: int = 32, bytes_per_elem: int = 2) -> float:
    head_dim = spec.d_model // spec.n_head
    tot_b = 0
    for lt in layer_pattern(spec.arch, spec.n_layer):
        if lt == "full_gqa":
            tot_b += 2 * batch_size * spec.n_kv_head * ctx_len * head_dim * bytes_per_elem
        elif lt == "swa_gqa":
            tot_b += 2 * batch_size * spec.n_kv_head * min(ctx_len, spec.swa_window) * head_dim * bytes_per_elem
        else:
            tot_b += batch_size * spec.d_model * (spec.conv_kernel - 1) * bytes_per_elem
    return round(tot_b / (1024**3), 3)


def fsdp2_vram_per_gpu_gb(params: int, n_gpus: int, use_muon: bool = True) -> float:
    """Estimate FSDP2 per-GPU static training state (bf16 weights + fp32 master + grads + optimizer).

    Muon stores 1 momentum buffer (4B/param) for ~75% 2D hidden params instead of 2 AdamW states (8B/param),
    saving ~3B/param in optimizer memory.
    """
    bytes_per_param = 13.0 if use_muon else 16.0  # 2(bf16) + 2(grad) + 4(master) + (5 Muon avg vs 8 AdamW)
    return round((params * bytes_per_param) / max(1, n_gpus) / (1024**3), 2)


def train_hours_and_cost(params: int, tokens_b: float, n_gpus: int, peak_tflops: float, mfu: float, eur_per_gpu_hr: float) -> tuple[float, float]:
    flops = 6.0 * params * (tokens_b * 1e9)
    achieved_flops_s = n_gpus * (peak_tflops * 1e12) * mfu
    hours = flops / achieved_flops_s / 3600.0
    cost_eur = hours * n_gpus * eur_per_gpu_hr
    return round(hours, 1), round(cost_eur, 0)


def build_scale_matrix() -> list[dict[str, Any]]:
    specs = [
        ScaleSpec("RAI-1B Dense-GQA", "dense_gqa", 24, 2048, 16, 4, 5504, train_tokens_b=50.0),
        ScaleSpec("RAI-1B Hybrid-ShortConv (2:1)", "hybrid_shortconv_gqa", 24, 2048, 16, 4, 5504, train_tokens_b=50.0),
        ScaleSpec("RAI-1B Hybrid-SWA (3:1, W=128)", "hybrid_swa_gqa", 24, 2048, 16, 4, 5504, train_tokens_b=50.0),
        ScaleSpec("RAI-3B Dense-GQA", "dense_gqa", 32, 2560, 20, 4, 6912, train_tokens_b=100.0),
        ScaleSpec("RAI-3B Hybrid-ShortConv (2:1)", "hybrid_shortconv_gqa", 32, 2560, 20, 4, 6912, train_tokens_b=100.0),
        ScaleSpec("RAI-3B Hybrid-SWA (3:1, W=128)", "hybrid_swa_gqa", 32, 2560, 20, 4, 6912, train_tokens_b=100.0),
    ]
    rows: list[dict[str, Any]] = []
    for sp in specs:
        p = exact_params(sp)
        # Conservative MFU: 38% at 1B, 42% at 3B on H100 (989 TFLOPS bf16) & B200 (2250 TFLOPS bf16)
        mfu = 0.38 if sp.n_layer == 24 else 0.42
        h_h100, c_h100 = train_hours_and_cost(p, sp.train_tokens_b, 8, 989.0, mfu, 2.80)
        h_b200, c_b200 = train_hours_and_cost(p, sp.train_tokens_b, 8, 2250.0, mfu, 5.00)
        rows.append(
            {
                **asdict(sp),
                "params": p,
                "params_b": round(p / 1e9, 3),
                "kv_32k_c32_gb": kv_cache_gb(sp, 32768, 32),
                "kv_8k_c32_gb": kv_cache_gb(sp, 8192, 32),
                "fsdp2_8gpu_adamw_gb": fsdp2_vram_per_gpu_gb(p, 8, use_muon=False),
                "fsdp2_8gpu_muon_gb": fsdp2_vram_per_gpu_gb(p, 8, use_muon=True),
                "h100_8x_hours": h_h100,
                "h100_8x_eur": c_h100,
                "b200_8x_hours": h_b200,
                "b200_8x_eur": c_b200,
            }
        )
    return rows


def render_scale_plan_svg(rows: list[dict[str, Any]]) -> str:
    w, h = 970, 128 + len(rows) * 44
    pl, pw = 250.0, 460.0
    y_top, y_bot = 76.0, float(h - 36)
    max_kv = max((float(r["kv_32k_c32_gb"]) for r in rows), default=10.0)
    parts = [
        '  <rect x="240" y="58" width="10" height="10" rx="2.5" fill="url(#qwenSlate)"/><text x="255" y="67" font-size="10.5" fill="#334155">Dense-GQA Baseline</text>'
        '<rect x="400" y="58" width="10" height="10" rx="2.5" fill="url(#qwenViolet)"/><text x="415" y="67" font-size="10.5" fill="#334155">Hybrid-ShortConv (2:1, -66.6% KV)</text>'
        '<rect x="635" y="58" width="10" height="10" rx="2.5" fill="url(#qwenEmerald)"/><text x="650" y="67" font-size="10.5" fill="#334155">Hybrid-SWA (3:1, W=128, -74.7% KV)</text>',
        _grid_x(pl, pw, y_top + 4, y_bot, [(0.0, "0 GB"), (0.5, f"{max_kv / 2:.0f} GB"), (1.0, f"{max_kv:.0f} GB")]),
    ]
    fill_map = {
        "dense_gqa": "url(#qwenSlate)",
        "hybrid_shortconv_gqa": "url(#qwenViolet)",
        "hybrid_swa_gqa": "url(#qwenEmerald)",
    }
    for i, r in enumerate(rows):
        y = y_top + 10 + i * 44
        kv = float(r["kv_32k_c32_gb"])
        bw = max(6.0, (kv / max(1e-6, max_kv)) * pw)
        parts.append(
            f'  <text x="{pl - 12:.1f}" y="{y + 15:.1f}" text-anchor="end" font-size="11" font-weight="600" fill="#0f172a">{html.escape(r["name"])}</text>'
            f'<rect x="{pl:.1f}" y="{y + 2:.1f}" width="{bw:.1f}" height="20" rx="4" fill="{fill_map[r["arch"]]}"/>'
            f'<text x="{pl + bw + 8:.1f}" y="{y + 16:.1f}" font-size="10.5" font-weight="700" fill="#0f172a">{kv:.1f} GB KV · {r["params_b"]:.2f}B · {r["b200_8x_hours"]:.0f}h (8×B200)</text>'
        )
    return qwen_svg_wrap(
        w,
        h,
        "RAI-1B & RAI-3B Reference Scaling: 32k Context (c=32) Serving KV-Cache & 8×B200 Pretraining Time",
        "bpe-64k-ro70 (ADR 0002) · Analytical TorchTitan FSDP2 sizing (50B tok @ 1B, 100B tok @ 3B, conservative 38%-42% MFU)",
        "\n".join(parts),
    )


def render_muon_vs_adamw_svg(adamw_data: dict[str, Any], muon_data: dict[str, Any]) -> str:
    """Qwen-style convergence curve comparing Fused AdamW vs Hybrid Muon+AdamW on 125M Hybrid-ShortConv."""
    w, h = 960, 360
    pl, pr, pt, pb = 74.0, 265.0, 74.0, 50.0
    pw, ph = w - pl - pr, h - pt - pb

    def _pts(d: dict[str, Any]) -> list[tuple[int, float]]:
        return [(int(r["step"]), float(r["val_bpb"])) for r in d.get("history", []) if int(r["step"]) >= 600]

    a_pts = _pts(adamw_data)
    m_pts = _pts(muon_data)
    all_y = [y for _, y in a_pts + m_pts] or [1.0, 1.3]
    ymin, ymax = min(all_y) - 0.025, max(all_y) + 0.025
    xmin, xmax = 600.0, 3600.0

    def sx(step: float) -> float:
        return pl + ((step - xmin) / max(1.0, xmax - xmin)) * pw

    def sy(val: float) -> float:
        return pt + (1.0 - (val - ymin) / max(1e-6, ymax - ymin)) * ph

    elems: list[str] = []
    for k in range(5):
        frac = k / 4.0
        yy = pt + frac * ph
        vv = ymax - frac * (ymax - ymin)
        elems.append(
            f'  <line x1="{pl:.1f}" y1="{yy:.1f}" x2="{w - pr:.1f}" y2="{yy:.1f}" stroke="#eef0f6" stroke-dasharray="3,3"/>\n'
            f'  <text x="{pl - 10:.1f}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{vv:.3f}</text>'
        )
    elems.append(f'  <line x1="{pl:.1f}" y1="{h - pb:.1f}" x2="{w - pr:.1f}" y2="{h - pb:.1f}" stroke="#cbd5e1"/>')
    for st in (600, 1200, 1800, 2400, 3000, 3600):
        xx = sx(float(st))
        elems.append(
            f'  <line x1="{xx:.1f}" y1="{pt:.1f}" x2="{xx:.1f}" y2="{h - pb:.1f}" stroke="#f1f5f9" stroke-dasharray="3,3"/>\n'
            f'  <text x="{xx:.1f}" y="{h - pb + 16:.1f}" text-anchor="middle" font-size="10" fill="#64748b">{st}</text>'
        )

    series = [
        ("Fused AdamW (baseline)", a_pts, "#64748b", float(adamw_data["final_val_bpb"]), float(adamw_data["avg_tok_per_sec"])),
        ("Hybrid Muon + AdamW", m_pts, "#615ced", float(muon_data["final_val_bpb"]), float(muon_data["avg_tok_per_sec"])),
    ]
    leg_y = pt + 28.0
    for lbl, pts, col, fbpb, tps in series:
        if pts:
            d_path = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
            elems.append(f'  <path d="{d_path}" fill="none" stroke="{col}" stroke-width="2.6"/>')
            for x, y in pts:
                elems.append(f'  <circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.4" fill="{col}"/>')
        elems.append(
            f'  <rect x="{w - pr + 14:.1f}" y="{leg_y - 9:.1f}" width="11" height="11" rx="2.5" fill="{col}"/>\n'
            f'  <text x="{w - pr + 30:.1f}" y="{leg_y:.1f}" font-size="11" font-weight="700" fill="#0f172a">{html.escape(lbl)}</text>\n'
            f'  <text x="{w - pr + 30:.1f}" y="{leg_y + 14:.1f}" font-size="10" fill="#64748b">final {fbpb:.4f} bpb · {tps / 1000:.1f}k tok/s</text>'
        )
        leg_y += 46.0

    delta = float(muon_data["final_val_bpb"]) - float(adamw_data["final_val_bpb"])
    elems.append(
        f'  <text x="{pl + pw / 2:.1f}" y="{h - 14:.1f}" text-anchor="middle" font-size="10.5" fill="#64748b">'
        f"Training Step (118.0M tokens, seed=42, eval_seed=10042 · Muon Δ={delta:+.4f} bpb)"
        f"</text>"
    )
    return qwen_svg_wrap(
        w,
        h,
        "Matched-Compute Optimizer Proxy: Hybrid Muon vs Fused AdamW (125M Hybrid-ShortConv)",
        "Same architecture, bpe-64k-ro70 shards, seed=42, 3,600 steps on RTX 5090 (lower val_bpb is better)",
        "\n".join(elems),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate RAI-1B & RAI-3B TorchTitan FSDP2 scaling plan")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "scale_plan_1b_3b")
    args = ap.parse_args()
    rows = build_scale_matrix()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "scale_plan_1b_3b.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "scale_plan_1b_3b_chart.svg").write_text(render_scale_plan_svg(rows), encoding="utf-8")

    lines = [
        "# RAI-1B & RAI-3B Reference Stack Pretraining & Serving Scaling Plan",
        "",
        "## What Is Tested, Sizing Baselines & Engineering Decision",
        "",
        "- **Task:** Projects exact parameter counts, `32k` (`c=32`) serving KV-cache VRAM, `8×` FSDP2 static optimizer memory (`Muon` vs `AdamW`), and conservative `8× H100` / `8× B200` wall-clock & EUR budgets for `RAI-1B` (`50B` tok) and `RAI-3B` (`100B` tok), paired with a live matched-compute `Muon vs Fused AdamW` `125M` proxy check on `RTX 5090`.",
        "- **Why these 3 architectures are sized side by side:** Contrasts `Dense-GQA` (baseline) against the two `ADR 0001` (Proposed) hybrid candidates (`2:1 Hybrid-ShortConv` and `3:1 Hybrid-SWA W=128`) on `bpe-64k-ro70` (`ADR 0002`, Proposed; tokenizer provenance and Apache-2.0 attribution in [THIRD_PARTY.md](../../THIRD_PARTY.md)) using `infra/torchtitan_rai_1b_3b.toml` (`38%` MFU at `1B`, `42%` at `3B` — analytical projection, not measured `1B/3B` runs).",
        "- **What this fixes:** Shows `Dense-GQA` overflows a `32 GB` GPU on KV-cache alone at `3B` (`64.0 GB` at `32k c=32`), whereas `2:1 Hybrid-ShortConv` (`20.0 GB`, `-68.8%`) and `3:1 Hybrid-SWA W=128` (`16.2 GB`, `-74.7%`) fit comfortably on a single `32 GB–80 GB` GPU while `HybridMuonAdamW` trims static FSDP2 optimizer memory by `~19%`.",
        "",
        "![RAI-1B & RAI-3B KV-Cache and 8xB200 Scaling](scale_plan_1b_3b_chart.svg)",
        "",
        "## 1. Analytical `1B` & `3B` Memory, KV-Cache & Cluster Sizing",
        "",
        "| Model Variant | Exact Params | Train Tokens | `32k c=32` KV (`bf16`) | FSDP2 State/GPU (`8×`, Muon vs AdamW) | `8× H100` Hours (`€2.80/h`) | `8× B200` Hours (`€5.00/h`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| **{r['name']}** | `{r['params_b']:.3f}B` | `{r['train_tokens_b']:.0f}B` | "
            f"**{r['kv_32k_c32_gb']:.1f} GB** (`8k`: {r['kv_8k_c32_gb']:.1f} GB) | "
            f"{r['fsdp2_8gpu_muon_gb']:.2f} vs {r['fsdp2_8gpu_adamw_gb']:.2f} GB | "
            f"{r['h100_8x_hours']:.1f}h (€{r['h100_8x_eur']:,.0f}) | "
            f"{r['b200_8x_hours']:.1f}h (€{r['b200_8x_eur']:,.0f}) |"
        )

    muon_files = sorted(args.out_dir.glob("hybrid_shortconv_gqa_muon_s*_summary.json"))
    arch_dir = REPO_ROOT / "results" / "arch_proxy_bpe64k_ro70"
    adamw_candidates = [
        arch_dir / "hybrid_shortconv_gqa_summary.json",
        arch_dir / "hybrid_shortconv_gqa_s43_summary.json",
        arch_dir / "hybrid_shortconv_gqa_s44_summary.json",
    ]
    adamw_files = [p for p in adamw_candidates if p.is_file()]
    if muon_files and adamw_files:
        muon_runs = [json.loads(p.read_text(encoding="utf-8")) for p in muon_files]
        adamw_runs = [json.loads(p.read_text(encoding="utf-8")) for p in adamw_files]
        muon_d = muon_runs[0]
        adamw_d = adamw_runs[0]
        (args.out_dir / "muon_vs_adamw_chart.svg").write_text(
            render_muon_vs_adamw_svg(adamw_d, muon_d), encoding="utf-8"
        )
        m_vals = [float(r["final_val_bpb"]) for r in muon_runs]
        a_vals = [float(r["final_val_bpb"]) for r in adamw_runs]
        m_mean = round(statistics.mean(m_vals), 4)
        a_mean = round(statistics.mean(a_vals), 4)
        m_std = round(statistics.stdev(m_vals), 4) if len(m_vals) > 1 else 0.0
        a_std = round(statistics.stdev(a_vals), 4) if len(a_vals) > 1 else 0.0
        m_pl = round(statistics.mean(float(r["final_plain_bpb"]) for r in muon_runs), 4)
        a_pl = round(statistics.mean(float(r["final_plain_bpb"]) for r in adamw_runs), 4)
        m_tps = round(statistics.mean(float(r["avg_tok_per_sec"]) for r in muon_runs), 0)
        a_tps = round(statistics.mean(float(r["avg_tok_per_sec"]) for r in adamw_runs), 0)
        m_sec = round(statistics.mean(float(r["elapsed_sec"]) for r in muon_runs), 0)
        a_sec = round(statistics.mean(float(r["elapsed_sec"]) for r in adamw_runs), 0)
        d_val = m_mean - a_mean
        d_pl = m_pl - a_pl
        m_per_s = ", ".join(f"{v:.4f}" for v in m_vals)
        a_per_s = ", ".join(f"{v:.4f}" for v in a_vals)
        lines.extend(
            [
                "",
                f"## 2. Empirical `125M` Optimizer Proxy (`Hybrid Muon + AdamW` vs `Fused AdamW`, `n={len(muon_runs)}` seeds `42, 43, 44`)",
                "",
                "![Matched-Compute Muon vs Fused AdamW Proxy](muon_vs_adamw_chart.svg)",
                "",
                "| Optimizer | Seeds | Val `bpb` (`mean ± std`) ↓ | Δ vs AdamW | Per-Seed `val_bpb` | Plain `bpb` ↓ | RTX 5090 `tok/s` | Wall Time |",
                "|---|---:|---:|---:|---|---:|---:|---:|",
                f"| `Fused AdamW` (`lr=6e-4`) | `{len(adamw_runs)}` | **{a_mean:.4f} ± {a_std:.4f}** | baseline | `{a_per_s}` | {a_pl:.4f} | {a_tps:,.0f} | {a_sec:.0f}s |",
                f"| `Hybrid Muon + AdamW` (`muon_lr=0.02`, `adamw_lr=6e-4`) | `{len(muon_runs)}` | **{m_mean:.4f} ± {m_std:.4f}** | **`{d_val:+.4f}`** | `{m_per_s}` | {m_pl:.4f} (`{d_pl:+.4f}`) | {m_tps:,.0f} | {m_sec:.0f}s |",
                "",
                f"- **Empirical Takeaway (`n={len(muon_runs)}` seeds `42, 43, 44`, `eval_seed=10042`):** Across all 3 seeds, untuned `muon_lr=0.02` (constant schedule, no spectral-norm LR sweep) lags `Fused AdamW` by **`{d_val:+.4f} bpb`** (`{m_mean:.4f} ± {m_std:.4f}` vs `{a_mean:.4f} ± {a_std:.4f}`) and runs **`{((m_tps / a_tps) - 1.0) * 100.0:.1f}%` slower** (`{m_tps / 1000.0:.1f}k` vs `{a_tps / 1000.0:.1f}k tok/s`) due to 5-step Newton-Schulz overhead on `768d` matrices. **Decision:** Keep **`Fused AdamW` as the default `RAI-1B` optimizer** and gate `HybridMuonAdamW` behind a dedicated `muon_lr` sweep (`0.003–0.015` + aspect-ratio scaling) before adopting it at `3B`.",
            ]
        )

    lines.extend(
        [
            "",
            "## 3. Key Implications for Pretraining & Serving",
            "",
            "- **32k Context Serving Unlock:** At `3B` scale (`c=32`, `32k` context = `~24k` Romanian words per stream on `bpe-64k-ro70`), `Dense-GQA` demands **`64.0 GB`** of KV-cache alone—overflowing a `32 GB RTX 5090` and saturating an `80 GB H100`—whereas `2:1 Hybrid-ShortConv` (`20.0 GB`, `-68.8%`) and `3:1 Hybrid-SWA W=128` (`16.2 GB`, `-74.7%`) fit comfortably on a single `32 GB`–`80 GB` GPU.",
            "- **Muon Optimizer Memory Win:** Switching 2D hidden projection matrices from AdamW (`2` moments) to `HybridMuonAdamW` (`1` momentum buffer + 5-step Newton-Schulz orthogonalization, `overnight/muon_optimizer.py`) trims static FSDP2 optimizer memory by `~19%` (`3.96` vs `4.87 GB/GPU` on `8×` FSDP2 at `3B`).",
            "",
        ]
    )
    (args.out_dir / "SCALE_PLAN_1B_3B.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"SCALE_PLAN_DONE -> {args.out_dir / 'SCALE_PLAN_1B_3B.md'}")


if __name__ == "__main__":
    main()
