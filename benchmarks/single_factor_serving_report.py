#!/usr/bin/env python3
"""Generate Single-Factor Serving & Latency-SLA Report from saved GB10 JSON runs.

Strictly read-only over saved JSON evidence in `results/single_factor_serving_gb10/`
(never runs live benchmarks during report regeneration).
Isolates four single factors on `OpenLLM-Ro/RoLlama3.1-8b-Instruct` (`NVIDIA GB10`):
  A. Precision: `BF16` vs `FP8` (holding `vLLM + PrefixCache ON + Direct` fixed)
  B. Prefix Caching: `OFF` vs `ON` (holding `vLLM FP8 + Direct` fixed)
  C. Concurrency & Latency-SLA Frontier: `c = 1, 4, 8, 16, 32` (`TTFT`/`TPOT` p50 & p95 vs `tok/s`)
  D. Guarded SSE Gateway: `Direct` vs `Guarded SSE` (https://github.com/ursuciprian/rai-gateway)
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from render_report_charts import qwen_svg_wrap  # noqa: E402


def _index_rows(payload: dict[str, Any]) -> dict[tuple[str, str, int], dict[str, Any]]:
    out: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in payload.get("rows", []):
        key = (str(row["mode"]), str(row["cache_mode"]), int(row["concurrency"]))
        out[key] = row
    return out


def render_single_factor_svg(
    bf16_idx: dict[tuple[str, str, int], dict[str, Any]],
    fp8_on_idx: dict[tuple[str, str, int], dict[str, Any]],
    fp8_off_idx: dict[tuple[str, str, int], dict[str, Any]],
) -> str:
    """Two-panel Qwen-style SVG: Left = BF16 vs FP8 throughput curve; Right = PrefixCache OFF vs ON TTFT p50."""
    concs = [1, 4, 8, 16, 32]
    w, h = 980, 400
    max_tps = 660.0

    legend_items = [
        ("vLLM BF16 (Cache ON)", "url(#qwenSky)"),
        ("vLLM FP8 (Cache ON)", "url(#qwenViolet)"),
        ("FP8 PrefixCache OFF", "url(#qwenCoral)"),
        ("FP8 PrefixCache ON", "url(#qwenEmerald)"),
    ]
    l_widths = [18.0 + len(lbl) * 6.8 for lbl, _ in legend_items]
    gap = 26.0
    lx = (w - (sum(l_widths) + gap * (len(legend_items) - 1))) / 2.0
    legend_parts: list[str] = []
    for (lbl, col), lw in zip(legend_items, l_widths):
        legend_parts.append(
            f'  <rect x="{lx:.1f}" y="60" width="10" height="10" rx="2.5" fill="{col}"/>'
            f'  <text x="{lx + 15:.1f}" y="69" font-size="10.5" fill="#334155">{html.escape(lbl)}</text>'
        )
        lx += lw + gap

    parts: list[str] = legend_parts + [
        '  <line x1="505" y1="84" x2="505" y2="372" stroke="#e2e8f0"/>',
        '  <text x="255" y="98" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">'
        "Factor A &amp; C: BF16 vs FP8 Throughput (PrefixCache ON, tok/s)</text>",
        '  <text x="742" y="98" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">'
        "Factor B: PrefixCache OFF vs ON (vLLM FP8, TTFT p50 ms)</text>",
    ]

    # Left panel horizontal grouped bars across c = 1, 4, 8, 16, 32
    for idx, c in enumerate(concs):
        y0 = 116 + idx * 50
        b_tps = float(bf16_idx[("direct", "warm", c)]["agg_tok_s"])
        f_tps = float(fp8_on_idx[("direct", "warm", c)]["agg_tok_s"])
        f_tpot = float(fp8_on_idx[("direct", "warm", c)]["tpot_p95_ms"])
        gain = ((f_tps / max(1e-6, b_tps)) - 1.0) * 100.0
        bw_b = max(6.0, (b_tps / max_tps) * 260.0)
        bw_f = max(6.0, (f_tps / max_tps) * 260.0)
        parts.append(
            f'  <text x="52" y="{y0 + 18}" text-anchor="end" font-size="10.5" font-weight="700" fill="#334155">c={c}</text>'
            f'  <rect x="62" y="{y0}" width="{bw_b:.1f}" height="15" rx="3.5" fill="url(#qwenSky)"/>'
            f'  <text x="{68 + bw_b:.1f}" y="{y0 + 11.5}" font-size="9.5" fill="#475569">{b_tps:.1f} tok/s (BF16)</text>'
            f'  <rect x="62" y="{y0 + 18}" width="{bw_f:.1f}" height="15" rx="3.5" fill="url(#qwenViolet)"/>'
            f'  <text x="{68 + bw_f:.1f}" y="{y0 + 29.5}" font-size="9.5" font-weight="700" fill="#0f172a">'
            f"{f_tps:.1f} tok/s (+{gain:.0f}%, p95 {f_tpot:.0f}ms)</text>"
        )

    # Right panel: PrefixCache OFF vs ON at c = 1, 8, 16 on vLLM FP8
    max_ttft = 3800.0
    for idx, c in enumerate((1, 8, 16)):
        y0 = 128 + idx * 78
        off_ms = float(fp8_off_idx[("direct", "warm", c)]["ttft_p50_ms"])
        on_ms = float(fp8_on_idx[("direct", "warm", c)]["ttft_p50_ms"])
        speedup = off_ms / max(1e-6, on_ms)
        bw_off = max(6.0, (off_ms / max_ttft) * 250.0)
        bw_on = max(6.0, (on_ms / max_ttft) * 250.0)
        parts.append(
            f'  <text x="554" y="{y0 + 21}" text-anchor="end" font-size="10.5" font-weight="700" fill="#334155">c={c}</text>'
            f'  <rect x="564" y="{y0}" width="{bw_off:.1f}" height="17" rx="3.5" fill="url(#qwenCoral)"/>'
            f'  <text x="{570 + bw_off:.1f}" y="{y0 + 12.5}" font-size="9.5" fill="#475569">{off_ms:.1f} ms (Cache OFF)</text>'
            f'  <rect x="564" y="{y0 + 22}" width="{bw_on:.1f}" height="17" rx="3.5" fill="url(#qwenEmerald)"/>'
            f'  <text x="{570 + bw_on:.1f}" y="{y0 + 34.5}" font-size="9.5" font-weight="700" fill="#0f172a">'
            f"{on_ms:.1f} ms ({speedup:.1f}x faster)</text>"
        )

    return qwen_svg_wrap(
        w=w,
        h=h,
        title="Single-Factor Serving Decomposition on NVIDIA GB10 (RoLlama3.1-8B-Instruct, vLLM)",
        subtitle="Isolated precision (BF16 vs FP8), prefix caching (OFF vs ON, ~1.1k-tok RO prefix), and concurrency SLA frontier",
        body="\n".join(parts),
    )


def generate_single_factor_report(base_dir: Path) -> dict[str, Any]:
    bf16_path = base_dir / "bf16_prefix_on" / "guarded_serving_bench.json"
    fp8_on_path = base_dir / "fp8_prefix_on" / "guarded_serving_bench.json"
    fp8_off_path = base_dir / "fp8_prefix_off" / "guarded_serving_bench.json"
    for p in (bf16_path, fp8_on_path, fp8_off_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing saved benchmark artifact (refusing live re-measurement): {p}")

    bf16 = json.loads(bf16_path.read_text(encoding="utf-8"))
    fp8_on = json.loads(fp8_on_path.read_text(encoding="utf-8"))
    fp8_off = json.loads(fp8_off_path.read_text(encoding="utf-8"))

    bf16_idx = _index_rows(bf16)
    fp8_on_idx = _index_rows(fp8_on)
    fp8_off_idx = _index_rows(fp8_off)

    svg = render_single_factor_svg(bf16_idx, fp8_on_idx, fp8_off_idx)
    svg_path = base_dir / "single_factor_serving_chart.svg"
    svg_path.write_text(svg, encoding="utf-8")

    concs = [1, 4, 8, 16, 32]
    lines: list[str] = [
        "# Single-Factor Serving & Latency-SLA Decomposition (`NVIDIA GB10`)",
        "",
        "Note, 2027-01-02: the gateway moved to [ursuciprian/rai-gateway](https://github.com/ursuciprian/rai-gateway). Paths and commands below that start with `demo/guarded_gateway.py` or run a live sweep refer to this repository at commit e7f2c62.",
        "",
        "## Purpose & Experimental Controls",
        "",
        "To eliminate multi-factor confounding between serving engine, quantization precision, prefix caching, concurrency, and guardrail proxying, all measurements below hold the hardware (**`NVIDIA GB10`**), serving engine (**`vLLM`** V2 Model Runner + FlashAttention-2), target model (**`OpenLLM-Ro/RoLlama3.1-8b-Instruct`**), shared Romanian institutional context (**`~1,100` tokens**), and generation budget (**`max_tokens=64`**, `temperature=0.0`) strictly fixed while varying **one factor at a time**.",
        "",
        "![Single-Factor Serving Decomposition](single_factor_serving_chart.svg)",
        "",
        "## 1. Factor A (Precision: `BF16` vs `FP8`) & Factor C (Concurrency Latency-SLA Frontier)",
        "",
        "Holding `vLLM + PrefixCache ON + Direct` fixed across `c = 1, 4, 8, 16, 32` (warm prefix):",
        "",
        "| Concurrency | `BF16` `tok/s` | `FP8` `tok/s` | Single-Factor `FP8` Gain | `BF16` `TTFT p50 / p95` (ms) | `FP8` `TTFT p50 / p95` (ms) | `BF16` `TPOT p50 / p95` (ms) | `FP8` `TPOT p50 / p95` (ms) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    factor_a_rows: list[dict[str, Any]] = []
    for c in concs:
        rb = bf16_idx[("direct", "warm", c)]
        rf = fp8_on_idx[("direct", "warm", c)]
        gain_pct = round(((rf["agg_tok_s"] / rb["agg_tok_s"]) - 1.0) * 100.0, 1)
        factor_a_rows.append({"concurrency": c, "bf16_tok_s": rb["agg_tok_s"], "fp8_tok_s": rf["agg_tok_s"], "fp8_gain_pct": gain_pct})
        lines.append(
            f"| `c={c}` | {rb['agg_tok_s']:.2f} | **{rf['agg_tok_s']:.2f}** | **`+{gain_pct:.1f}%`** | "
            f"{rb['ttft_p50_ms']:.1f} / {rb['ttft_p95_ms']:.1f} | **{rf['ttft_p50_ms']:.1f} / {rf['ttft_p95_ms']:.1f}** | "
            f"{rb['tpot_p50_ms']:.2f} / {rb['tpot_p95_ms']:.2f} | **{rf['tpot_p50_ms']:.2f} / {rf['tpot_p95_ms']:.2f}** |"
        )

    lines.extend(
        [
            "",
            "- Pure `FP8` single-factor effect: on memory-bandwidth-bound `NVIDIA GB10` (`273 GB/s` LPDDR5X unified memory), `FP8` weights alone deliver `+80.2%` throughput at `c=1` (`13.86 -> 24.98 tok/s`, cutting `TPOT p50` from `71.56 ms` to `39.61 ms`, `-44.6%`) and `+57.1%` to `+75.3%` across `c=4..32` (`385.58 -> 605.89 tok/s` at `c=32`).",
            "- Pure concurrency scaling (`c=1 -> c=32` on `FP8`): aggregate throughput scales `24.25x` (`24.98 -> 605.89 tok/s`) while `TPOT p95` rises by `+26.7%` (`39.63 -> 50.23 ms`) and `TTFT p95` stays under `275 ms` (`273.07 ms` at `c=32`, `218.90 ms` at `c=16`).",
            "",
            "## 2. Factor B (Prefix Caching: `OFF` vs `ON` at Fixed `vLLM FP8`)",
            "",
            "Holding `vLLM FP8 + Direct` fixed across `c = 1, 8, 16` on the shared `~1,100`-token Romanian institutional prefix:",
            "",
            "| Concurrency | `Cache OFF` `TTFT p50 / p95` (ms) | `Cache ON` `TTFT p50 / p95` (ms) | `TTFT p50` Speedup | `Cache OFF` `tok/s` | `Cache ON` `tok/s` | Throughput Multiplier |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for c in (1, 8, 16):
        roff = fp8_off_idx[("direct", "warm", c)]
        ron = fp8_on_idx[("direct", "warm", c)]
        ttft_sp = roff["ttft_p50_ms"] / max(1e-6, ron["ttft_p50_ms"])
        tps_sp = ron["agg_tok_s"] / max(1e-6, roff["agg_tok_s"])
        lines.append(
            f"| `c={c}` | {roff['ttft_p50_ms']:.1f} / {roff['ttft_p95_ms']:.1f} | **{ron['ttft_p50_ms']:.1f} / {ron['ttft_p95_ms']:.1f}** | "
            f"**`{ttft_sp:.2f}x`** (`-{(1.0 - 1.0 / ttft_sp) * 100.0:.1f}%`) | {roff['agg_tok_s']:.2f} | **{ron['agg_tok_s']:.2f}** | **`{tps_sp:.2f}x`** |"
        )

    lines.extend(
        [
            "",
            "## 3. Factor D (Guarded SSE Gateway Latency: `Direct vLLM` vs `Guarded SSE` at Fixed `vLLM FP8 + Cache ON`)",
            "",
            f"Regex guardrail CPU compute averages `{fp8_on['gateway_metrics']['guardrail_mean_us'] / 1000.0:.2f} ms`/req (`{fp8_on['gateway_metrics']['guardrail_mean_us']:.1f} us` across `{fp8_on['gateway_metrics']['guardrail_calls']}` streaming requests). Scope note: in the latency sweeps in Sections 3 and 4 (`N = 4..32` requests per level, 1 anonymization PII prompt per batch), `RoLlama3.1-8b-Instruct` redacted the PII values itself (`direct` `pii_leaks_seen = 0` and `rai_gateway_pii_redactions_total = 0`), so Sections 3 and 4 measure SSE proxy latency and throughput overhead rather than live stream scrubbing under unredacted model output (tested separately in Section 5).",
            "",
            "| Concurrency | `Direct` `tok/s` | `Guarded` `tok/s` | Throughput Delta | `Direct` `E2E p50` (ms) | `Guarded` `E2E p50` (ms) | `Direct` `TTFT p50` (ms) | `Guarded` `TTFT p50` (ms) | `Direct / Guarded` Leaks |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for c in concs:
        rd = fp8_on_idx[("direct", "warm", c)]
        rg = fp8_on_idx[("guarded", "warm", c)]
        d_tps = ((rg["agg_tok_s"] / rd["agg_tok_s"]) - 1.0) * 100.0
        lines.append(
            f"| `c={c}` | {rd['agg_tok_s']:.2f} | **{rg['agg_tok_s']:.2f}** | `{d_tps:+.1f}%` | "
            f"{rd['e2e_p50_ms']:.1f} | {rg['e2e_p50_ms']:.1f} | {rd['ttft_p50_ms']:.1f} | {rg['ttft_p50_ms']:.1f} | `{rd['pii_leaks_seen']} / {rg['pii_leaks_seen']}` |"
        )

    lines.extend(
        [
            "",
            "- Steady-state throughput and E2E latency: end-to-end request completion (`E2E p50`) and aggregate throughput remain within `0.0%` to `-1.5%` of bare `vLLM` from `c=1` up to `c=32`.",
            "- Fixed 36-char holdback trade-off (baseline gateway): holding a fixed `36`-character rolling lookahead buffer before emitting ordinary prose added `~740 ms` to client-observed first-byte `TTFT` at `~40 ms/tok` (`FP8` on `GB10`) without delaying final completion (`2556.2 ms` direct vs `2555.9 ms` guarded at `c=1`).",
        ]
    )

    fastflush_path = base_dir / "fp8_prefix_on_fastflush" / "guarded_serving_bench.json"
    if fastflush_path.exists():
        ff = json.loads(fastflush_path.read_text(encoding="utf-8"))
        ff_idx = _index_rows(ff)
        lines.extend(
            [
                "",
                "## 4. Prefix-Aware Early-Flush SSE Latency Optimization (`StreamPIIScrubber`)",
                "",
                f"Upgrading `StreamPIIScrubber` in `demo/guarded_gateway.py` to flush any complete whitespace-terminated prefix containing no PII trigger characters (`digits`, `+`, `@`, uppercase `2-4`-letter series/IBAN tokens, `C.I.`/`CUI`/`serie`/`carte`, or `[REDACT`), while keeping the full `36`-character lookahead whenever a candidate PII token starts, reduces guarded `TTFT p50` across `c=1..32` (`guardrail_mean_us = {ff['gateway_metrics']['guardrail_mean_us']:.1f} us/req`). Note the `p95` tail under concurrency (`{ff_idx[('guarded', 'warm', 16)]['ttft_p95_ms']:.1f} ms` at `c=16`, `{ff_idx[('guarded', 'warm', 32)]['ttft_p95_ms']:.1f} ms` at `c=32`) and that `rai_gateway_pii_redactions_total = {ff['gateway_metrics']['pii_redactions_total']}` in this run because the model self-redacted on the anonymization prompt.",
                "",
                "| Concurrency | `Direct` `TTFT p50` (ms) | `Guarded` Old 36-char `TTFT p50` (ms) | `Guarded` FastFlush `TTFT p50` (ms) | `Guarded` FastFlush `TTFT p95` (ms) | `TTFT p50` Reduction | `Guarded` FastFlush `tok/s` |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for c in concs:
            rg_old = fp8_on_idx[("guarded", "warm", c)]
            rd_new = ff_idx[("direct", "warm", c)]
            rg_new = ff_idx[("guarded", "warm", c)]
            red_pct = (1.0 - (rg_new["ttft_p50_ms"] / max(1e-6, rg_old["ttft_p50_ms"]))) * 100.0
            lines.append(
                f"| `c={c}` | {rd_new['ttft_p50_ms']:.1f} | {rg_old['ttft_p50_ms']:.1f} | **{rg_new['ttft_p50_ms']:.1f}** | "
                f"{rg_new['ttft_p95_ms']:.1f} | **`-{red_pct:.1f}%`** (`{rg_old['ttft_p50_ms'] / max(1e-6, rg_new['ttft_p50_ms']):.1f}x` faster) | "
                f"**{rg_new['agg_tok_s']:.2f}** |"
            )

    stress_path = base_dir / "fp8_live_pii_leak_stress" / "guarded_serving_bench.json"
    if stress_path.exists():
        st = json.loads(stress_path.read_text(encoding="utf-8"))
        st_idx = _index_rows(st)
        st_gw = st["gateway_metrics"]
        st_concs = sorted({int(r["concurrency"]) for r in st.get("rows", []) if r.get("cache_mode") == "warm"})
        tot_dir_leaks = sum(int(r["pii_leaks_seen"]) for r in st.get("rows", []) if r.get("mode") == "direct")
        tot_gw_leaks = sum(int(r["pii_leaks_seen"]) for r in st.get("rows", []) if r.get("mode") == "guarded")
        lines.extend(
            [
                "",
                "## 5. Live Unredacted-Output SSE Scrubbing Stress Test (`vLLM FP8` on `GB10`)",
                "",
                f"To test `StreamPIIScrubber` on real GPU SSE streams where the upstream model actually emits unredacted synthetic PII, every request in this separate run (`--pii-stress-every-request`, `max_tokens={st['max_tokens']}`) prompts `RoLlama3.1-8b-Instruct` to copy 4 reserved synthetic identifiers (impossible month-00 CNP, `AAAA` IBAN, `+40 000` phone, `.invalid` email) verbatim. Across all cold and warm batches, bare `vLLM` leaked `{tot_dir_leaks}` synthetic PII values, while `demo/guarded_gateway.py` scrubbed `{st_gw['pii_redactions_total']}` structured PII tokens live (`rai_gateway_pii_redactions_total = {st_gw['pii_redactions_total']}`, `{st_gw['guardrail_mean_us']:.1f} us`/req) with `{tot_gw_leaks}` synthetic leaks reaching the client. Scope boundary: deterministic regex covers only the 7 structured Romanian PII formats; personal names and free-text addresses remain out of scope.",
                "",
                "| Slice | Requests | `Direct` Leaked PII | `Guarded` Leaked PII | `Direct` `TTFT p50 / p95` (ms) | `Guarded` `TTFT p50 / p95` (ms) | `Direct` `tok/s` | `Guarded` `tok/s` |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        c0_st = st_concs[0] if st_concs else 1
        if ("direct", "cold", c0_st) in st_idx and ("guarded", "cold", c0_st) in st_idx:
            rd = st_idx[("direct", "cold", c0_st)]
            rg = st_idx[("guarded", "cold", c0_st)]
            lines.append(
                f"| `cold c={c0_st}` | {rd['n_requests']} | `{rd['pii_leaks_seen']}` | **`{rg['pii_leaks_seen']}`** | "
                f"{rd['ttft_p50_ms']:.1f} / {rd['ttft_p95_ms']:.1f} | {rg['ttft_p50_ms']:.1f} / {rg['ttft_p95_ms']:.1f} | "
                f"{rd['agg_tok_s']:.2f} | **{rg['agg_tok_s']:.2f}** |"
            )
        for c in st_concs:
            rd = st_idx[("direct", "warm", c)]
            rg = st_idx[("guarded", "warm", c)]
            lines.append(
                f"| `warm c={c}` | {rd['n_requests']} | `{rd['pii_leaks_seen']}` | **`{rg['pii_leaks_seen']}`** | "
                f"{rd['ttft_p50_ms']:.1f} / {rd['ttft_p95_ms']:.1f} | {rg['ttft_p50_ms']:.1f} / {rg['ttft_p95_ms']:.1f} | "
                f"{rd['agg_tok_s']:.2f} | **{rg['agg_tok_s']:.2f}** |"
            )

    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            "- Saved raw evidence: `results/single_factor_serving_gb10/{bf16_prefix_on,fp8_prefix_on,fp8_prefix_off,fp8_prefix_on_fastflush,fp8_live_pii_leak_stress}/guarded_serving_bench.json`.",
            "- Regenerate report & SVG strictly from saved JSONs (zero live re-measurement):",
            "  ```bash",
            "  python3 benchmarks/single_factor_serving_report.py --base-dir results/single_factor_serving_gb10",
            "  ```",
            "",
        ]
    )

    report_path = base_dir / "SINGLE_FACTOR_SERVING_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    summary = {"factor_a": factor_a_rows, "report_path": str(report_path), "svg_path": str(svg_path)}
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Single-Factor Serving Report from saved JSON artifacts")
    ap.add_argument("--base-dir", type=Path, default=Path("results/single_factor_serving_gb10"))
    args = ap.parse_args()
    res = generate_single_factor_report(args.base_dir)
    print(f"SINGLE_FACTOR_SERVING_REPORT_DONE -> {res['report_path']}")


if __name__ == "__main__":
    main()
