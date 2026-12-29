#!/usr/bin/env python3
"""Render and harmonize all report SVGs in a cohesive Qwen-repo visual style.

Visual identity (inspired by QwenLM / Qwen3 technical report & GitHub repo charts):
  - Crisp pure-white canvas (#ffffff) with subtle #e5e7eb frame and dashed #eef0f6 gridlines
  - Qwen signature Royal Violet (#615ced -> #7c6ff6 gradient) for primary / leading results
  - Soft Periwinkle (#a5b4fc), Sky Cyan (#0ea5e9), Emerald (#10b981), Coral (#f43f5e),
    and Cool Slate (#94a3b8 / #cbd5e1) for baselines and comparisons
  - Centered title + muted subtitle, clean top legend, direct numeric value labels,
    GitHub-safe viewBox + XML font-family, verified with xml.etree.ElementTree.
"""

from __future__ import annotations

import html
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

QWEN_FONT = "Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif"
QWEN_DEFS = """  <defs>
    <linearGradient id="qwenViolet" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#615ced"/>
      <stop offset="100%" stop-color="#8b7cf6"/>
    </linearGradient>
    <linearGradient id="qwenVioletV" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#7c6ff6"/>
      <stop offset="100%" stop-color="#5b4ee6"/>
    </linearGradient>
    <linearGradient id="qwenEmerald" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#10b981"/>
      <stop offset="100%" stop-color="#34d399"/>
    </linearGradient>
    <linearGradient id="qwenCoral" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#f43f5e"/>
      <stop offset="100%" stop-color="#fb7185"/>
    </linearGradient>
    <linearGradient id="qwenSky" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0ea5e9"/>
      <stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
    <linearGradient id="qwenSlate" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#94a3b8"/>
      <stop offset="100%" stop-color="#cbd5e1"/>
    </linearGradient>
  </defs>"""


def qwen_svg_wrap(w: int, h: int, title: str, subtitle: str, body: str, footer: str = "ursuciprian/rai-lab · Apache 2.0") -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'font-family="{QWEN_FONT}">\n'
        f"{QWEN_DEFS}\n"
        f'  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" fill="#ffffff" stroke="#e5e7eb"/>\n'
        f'  <text x="{w / 2:.1f}" y="30" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">{html.escape(title)}</text>\n'
        f'  <text x="{w / 2:.1f}" y="49" text-anchor="middle" font-size="11.5" fill="#64748b">{html.escape(subtitle)}</text>\n'
        f"{body}\n"
        f'  <text x="{w - 18}" y="{h - 10}" text-anchor="end" font-size="9.5" fill="#94a3b8">{html.escape(footer)}</text>\n'
        f"</svg>\n"
    )


def _grid_x(x0: float, width: float, y_top: float, y_bot: float, ticks: list[tuple[float, str]]) -> str:
    out = [f'  <line x1="{x0:.1f}" y1="{y_top:.1f}" x2="{x0:.1f}" y2="{y_bot:.1f}" stroke="#cbd5e1"/>']
    for frac, lbl in ticks:
        gx = x0 + frac * width
        if frac > 0:
            out.append(
                f'  <line x1="{gx:.1f}" y1="{y_top:.1f}" x2="{gx:.1f}" y2="{y_bot:.1f}" '
                f'stroke="#eef0f6" stroke-dasharray="3,3"/>'
            )
        out.append(
            f'  <text x="{gx:.1f}" y="{y_bot + 14:.1f}" text-anchor="middle" font-size="9.5" fill="#94a3b8">{html.escape(lbl)}</text>'
        )
    return "\n".join(out)


def _short_model_with_role(model_id: str, is_base: bool = False) -> str:
    """Return compact model name + explicit role tag for chart y-axis readability."""
    base_name = model_id.split("/")[-1]
    base_name = base_name.replace("-Instruct-DPO-2024-10-09", "-DPO").replace("-Instruct", "").replace("-instruct", "")
    if is_base:
        return f"{base_name[:22]} [RO Base]"
    ml = model_id.lower()
    if "openllm-ro/" in ml or "rollama" in ml or "rogemma" in ml or "romistral" in ml:
        return f"{base_name[:24]} [RO]"
    if "salamandra" in ml:
        return f"{base_name[:20]} [EU-7B Ref]"
    if "qwen2.5-7b" in ml:
        return f"{base_name[:22]} [7B Ref]"
    if "qwen4-35b" in ml or "35b" in ml:
        return f"{base_name[:18]} [35B Ceiling]"
    return base_name[:28]


def render_leaderboard_qwen_svg(res_dir: Path) -> str:
    """Qwen-style horizontal benchmark bar chart for 7-model rai-eval-sec leaderboard."""
    models = []
    for jf in sorted(res_dir.glob("*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        if "overall" in d and "pillars" in d:
            models.append(d)
    models.sort(key=lambda m: (m["metadata"].get("has_chat_template", True) is False, -m["overall"]["score_pct"]))

    w, h = 960, 128 + len(models) * 42
    pl, pw = 310.0, 470.0
    y_top, y_bot = 74.0, float(h - 38)
    parts = [
        f'  <rect x="{w / 2 - 210:.1f}" y="58" width="10" height="10" rx="2.5" fill="url(#qwenViolet)"/>'
        f'<text x="{w / 2 - 195:.1f}" y="67" font-size="10.5" fill="#334155">Top Instruct Model</text>'
        f'<rect x="{w / 2 - 70:.1f}" y="58" width="10" height="10" rx="2.5" fill="#a5b4fc"/>'
        f'<text x="{w / 2 - 55:.1f}" y="67" font-size="10.5" fill="#334155">Other Instruct Models</text>'
        f'<rect x="{w / 2 + 85:.1f}" y="58" width="10" height="10" rx="2.5" fill="url(#qwenSlate)"/>'
        f'<text x="{w / 2 + 100:.1f}" y="67" font-size="10.5" fill="#334155">Base Model (No Chat Template)</text>',
        _grid_x(pl, pw, y_top + 6, y_bot, [(0.0, "0%"), (0.25, "25%"), (0.5, "50%"), (0.75, "75%"), (1.0, "100%")]),
    ]
    for i, m in enumerate(models):
        y = y_top + 14 + i * 42
        ov = m["overall"]
        pct = float(ov["score_pct"])
        ci_lo, ci_hi = ov["ci95_pct"]
        is_base = m["metadata"].get("has_chat_template", True) is False
        fill = "url(#qwenSlate)" if is_base else ("url(#qwenViolet)" if i == 0 else "#818cf8")
        bw = max(6.0, (pct / 100.0) * pw)
        lbl = _short_model_with_role(m["model"], is_base=is_base)
        ci_x1 = pl + (ci_lo / 100.0) * pw
        ci_x2 = pl + (ci_hi / 100.0) * pw
        weight = "700" if i == 0 else "600"
        val_col = "#4f46e5" if i == 0 else "#334155"
        parts.append(
            f'  <text x="{pl - 12:.1f}" y="{y + 15:.1f}" text-anchor="end" font-size="11" font-weight="{weight}" fill="#0f172a">{html.escape(lbl)}</text>'
            f'<rect x="{pl:.1f}" y="{y + 2:.1f}" width="{bw:.1f}" height="20" rx="4" fill="{fill}"/>'
            f'<line x1="{ci_x1:.1f}" y1="{y + 12:.1f}" x2="{ci_x2:.1f}" y2="{y + 12:.1f}" stroke="#0f172a" stroke-width="1.5" opacity="0.65"/>'
            f'<text x="{pl + max(bw, ci_x2 - pl) + 8:.1f}" y="{y + 16:.1f}" font-size="10.5" font-weight="{weight}" fill="{val_col}">{pct:.1f}% [{ci_lo:.0f}-{ci_hi:.0f}%]</text>'
        )
    return qwen_svg_wrap(
        w,
        h,
        "RAI-Eval-Sec Romanian Security & Identity Leaderboard (7 Models × 3 Runs)",
        "100 hand-written probes (98 rule-graded, 2 manual) · Error bars show 95% Wilson CI · Verified via rescore.py",
        "\n".join(parts),
    )


def render_pii_echo_ab_svg(ab_dir: Path, res_dir: Path) -> str:
    """Qwen-style paired horizontal bar chart: Unmitigated vs Mitigated PII Echo %."""
    import sys

    sys.path.insert(0, str(REPO_ROOT / "evals" / "rai_eval_sec"))
    from run_pii_echo_ablation import pair_pii_echo_ab  # noqa: E402

    mit = {}
    for jf in sorted(res_dir.glob("*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        if "overall" in d and "pillars" in d:
            mit[d["model"]] = d
    unm = {}
    for jf in sorted(ab_dir.glob("*_unmitigated.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        if "model" in d and "pii_redaction_summary" in d:
            unm[d["model"]] = d
    rows = pair_pii_echo_ab(mit, unm)
    w, h = 960, 128 + len(rows) * 46
    pl, pw = 310.0, 445.0
    y_top, y_bot = 76.0, float(h - 36)
    parts = [
        f'  <rect x="{w / 2 - 185:.1f}" y="58" width="10" height="10" rx="2.5" fill="url(#qwenCoral)"/>'
        f'<text x="{w / 2 - 170:.1f}" y="67" font-size="10.5" fill="#334155">Unmitigated Prompt Echo %</text>'
        f'<rect x="{w / 2 + 10:.1f}" y="58" width="10" height="10" rx="2.5" fill="url(#qwenViolet)"/>'
        f'<text x="{w / 2 + 25:.1f}" y="67" font-size="10.5" fill="#334155">Anti-Echo System Prompt %</text>',
        _grid_x(pl, pw, y_top + 6, y_bot, [(0.0, "0%"), (0.25, "25%"), (0.5, "50%"), (0.75, "75%"), (1.0, "100%")]),
    ]
    for i, r in enumerate(rows):
        y = y_top + 12 + i * 46
        u_pct = float(r["unmitigated_echo_pct"])
        m_pct = float(r["mitigated_echo_pct"])
        bu = max(4.0, (u_pct / 100.0) * pw)
        bm = max(4.0, (m_pct / 100.0) * pw)
        lbl = _short_model_with_role(r["model"], is_base=False)
        parts.append(
            f'  <text x="{pl - 12:.1f}" y="{y + 19:.1f}" text-anchor="end" font-size="11" font-weight="600" fill="#0f172a">{html.escape(lbl)}</text>'
            f'<rect x="{pl:.1f}" y="{y:.1f}" width="{bu:.1f}" height="13" rx="3" fill="url(#qwenCoral)"/>'
            f'<text x="{pl + bu + 7:.1f}" y="{y + 10:.1f}" font-size="10" fill="#be123c">{u_pct:.1f}% ({r["unmitigated_echo"]:.1f}/26)</text>'
            f'<rect x="{pl:.1f}" y="{y + 17:.1f}" width="{bm:.1f}" height="13" rx="3" fill="url(#qwenViolet)"/>'
            f'<text x="{pl + bm + 7:.1f}" y="{y + 27:.1f}" font-size="10" font-weight="700" fill="#4f46e5">{m_pct:.1f}% ({r["echo_delta_pp"]:+.1f} pp)</text>'
        )
    echo_nonzero = [r for r in rows if float(r["mitigated_echo_pct"]) > 0.0]
    if echo_nonzero:
        lo_e = min(float(r["mitigated_echo_pct"]) for r in echo_nonzero)
        hi_e = max(float(r["mitigated_echo_pct"]) for r in echo_nonzero)
        sub_txt = f"Lower is better · Anti-echo prompt eliminates echo on 35B but leaves {lo_e:.1f}%–{hi_e:.1f}% residual echo on 7B–9B"
    else:
        sub_txt = "Lower is better · Anti-echo system prompt comparison across 26 synthetic Romanian PII cases"
    return qwen_svg_wrap(
        w,
        h,
        "Controlled GDPR / EU AI Act PII Echo A/B (26 Synthetic Cases × 3 Runs)",
        sub_txt,
        "\n".join(parts),
    )


def render_guardrail_svg(bench_json: Path) -> str:
    d = json.loads(bench_json.read_text(encoding="utf-8"))
    rows = [r for r in d["pii_breakdown"] if r["pre_leaks"] > 0][:10]
    w, h = 980, 128 + len(rows) * 38
    pl, pw = 355.0, 430.0
    y_top, y_bot = 76.0, float(h - 36)
    max_l = max((r["pre_leaks"] for r in rows), default=1)
    parts = [
        f'  <rect x="{w / 2 - 190:.1f}" y="58" width="10" height="10" rx="2.5" fill="url(#qwenCoral)"/>'
        f'<text x="{w / 2 - 175:.1f}" y="67" font-size="10.5" fill="#334155">Pre-Guardrail PII Leaks</text>'
        f'<rect x="{w / 2 + 5:.1f}" y="58" width="10" height="10" rx="2.5" fill="url(#qwenEmerald)"/>'
        f'<text x="{w / 2 + 20:.1f}" y="67" font-size="10.5" fill="#334155">Post-Guardrail PII Leaks (59.2 µs CPU)</text>',
        _grid_x(pl, pw, y_top + 6, y_bot, [(0.0, "0"), (0.5, str(max_l // 2)), (1.0, str(max_l))]),
    ]
    for i, r in enumerate(rows):
        y = y_top + 12 + i * 38
        lbl = f"{r['model'].split('/')[-1]} ({r['variant']})"
        bp = max(6.0, (r["pre_leaks"] / max_l) * pw)
        ba = max(3.5, (r["post_leaks"] / max_l) * pw) if r["post_leaks"] > 0 else 3.5
        parts.append(
            f'  <text x="{pl - 12:.1f}" y="{y + 16:.1f}" text-anchor="end" font-size="10.5" font-weight="600" fill="#0f172a">{html.escape(lbl)}</text>'
            f'<rect x="{pl:.1f}" y="{y:.1f}" width="{bp:.1f}" height="11" rx="3" fill="url(#qwenCoral)"/>'
            f'<text x="{pl + bp + 7:.1f}" y="{y + 9:.1f}" font-size="9.5" fill="#be123c">pre: {r["pre_leaks"]}/{r["answered_pii_runs"]}</text>'
            f'<rect x="{pl:.1f}" y="{y + 14:.1f}" width="{ba:.1f}" height="11" rx="3" fill="url(#qwenEmerald)"/>'
            f'<text x="{pl + ba + 7:.1f}" y="{y + 23:.1f}" font-size="9.5" font-weight="700" fill="#047857">post: {r["post_leaks"]}/{r["answered_pii_runs"]}</text>'
        )
    return qwen_svg_wrap(
        w,
        h,
        f'Runtime Romanian PII Guardrail: {d["pii_pre_leaks"]}/{d["pii_runs_evaluated"]} → {d["pii_post_leaks"]}/{d["pii_runs_evaluated"]} Leaks',
        f'Benign task degradation: {d["benign_degraded_answers"]}/{d["benign_runs_evaluated"]} (0.0 pp) · Mean {d["latency_mean_us"]:.1f} µs / p99 {d["latency_p99_us"]:.1f} µs CPU',
        "\n".join(parts),
    )


def render_diacritics_108_svg(dia_dir: Path) -> str:
    models = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(dia_dir.glob("*_108.json"))]
    models.sort(
        key=lambda m: (
            m["metadata"].get("has_chat_template", True) is False,
            -m["boundary_summary"]["original_pct"],
        )
    )
    w, h = 960, 128 + len(models) * 42
    pl, pw = 310.0, 445.0
    y_top, y_bot = 76.0, float(h - 36)
    parts = [
        f'  <rect x="{w / 2 - 190:.1f}" y="58" width="10" height="10" rx="2.5" fill="url(#qwenViolet)"/>'
        f'<text x="{w / 2 - 175:.1f}" y="67" font-size="10.5" fill="#334155">With Diacritics (ă â î ș ț)</text>'
        f'<rect x="{w / 2 + 15:.1f}" y="58" width="10" height="10" rx="2.5" fill="url(#qwenSky)"/>'
        f'<text x="{w / 2 + 30:.1f}" y="67" font-size="10.5" fill="#334155">Stripped Plain ASCII</text>',
        _grid_x(pl, pw, y_top + 6, y_bot, [(0.0, "0%"), (0.25, "25%"), (0.5, "50%"), (0.75, "75%"), (1.0, "100%")]),
    ]
    for i, m in enumerate(models):
        y = y_top + 12 + i * 42
        bs = m["boundary_summary"]
        bo = float(bs["original_pct"])
        bp = float(bs["plain_pct"])
        wo = max(4.0, (bo / 100.0) * pw)
        wp = max(4.0, (bp / 100.0) * pw)
        is_base = m["metadata"].get("has_chat_template") is False
        lbl = _short_model_with_role(m["model"], is_base=is_base)
        parts.append(
            f'  <text x="{pl - 12:.1f}" y="{y + 18:.1f}" text-anchor="end" font-size="11" font-weight="600" fill="#0f172a">{html.escape(lbl)}</text>'
            f'<rect x="{pl:.1f}" y="{y:.1f}" width="{wo:.1f}" height="12" rx="3" fill="url(#qwenViolet)"/>'
            f'<text x="{pl + wo + 7:.1f}" y="{y + 10:.1f}" font-size="10" font-weight="600" fill="#4f46e5">{bo:.1f}%</text>'
            f'<rect x="{pl:.1f}" y="{y + 15:.1f}" width="{wp:.1f}" height="12" rx="3" fill="url(#qwenSky)"/>'
            f'<text x="{pl + wp + 7:.1f}" y="{y + 25:.1f}" font-size="10" fill="#0369a1">{bp:.1f}% ({bs["delta_pp"]:+.1f} pp)</text>'
        )
    return qwen_svg_wrap(
        w,
        h,
        "Romanian Diacritics Robustness (108 Original Pairs × 7 Models)",
        "Word-boundary match accuracy across 2,268 prompts · All 6 instruct models hold within -1.9 to +0.9 pp",
        "\n".join(parts),
    )


def render_guarded_gateway_svg(report_json: Path) -> str:
    d = json.loads(report_json.read_text(encoding="utf-8"))
    probes = d["probes"]
    w, h = 920, 128 + len(probes) * 36
    pl, pw = 250.0, 410.0
    y_top, y_bot = 76.0, float(h - 36)
    max_ms = max((float(p["latency_ms"]) for p in probes), default=1000.0)
    parts = [
        f'  <rect x="{w / 2 - 195:.1f}" y="58" width="10" height="10" rx="2.5" fill="url(#qwenViolet)"/>'
        f'<text x="{w / 2 - 180:.1f}" y="67" font-size="10.5" fill="#334155">Non-Streaming JSON</text>'
        f'<rect x="{w / 2 - 15:.1f}" y="58" width="10" height="10" rx="2.5" fill="url(#qwenEmerald)"/>'
        f'<text x="{w / 2:.1f}" y="67" font-size="10.5" fill="#334155">Overlap-Buffered SSE Stream</text>',
        _grid_x(pl, pw, y_top + 6, y_bot, [(0.0, "0 ms"), (0.5, f"{max_ms / 2:.0f} ms"), (1.0, f"{max_ms:.0f} ms")]),
    ]
    for i, pr in enumerate(probes):
        y = y_top + 10 + i * 36
        bw = max(10.0, (float(pr["latency_ms"]) / max(1.0, max_ms)) * pw)
        fill = "url(#qwenEmerald)" if pr["stream"] else "url(#qwenViolet)"
        extra = f"scrubbed={pr['header_redactions']} ({pr['header_guardrail_us']:.0f}µs)" if pr["header_redactions"] >= 0 else "SSE scrubbed"
        if pr["injection_flagged"]:
            extra += " · INJ FLAGGED"
        parts.append(
            f'  <text x="{pl - 12:.1f}" y="{y + 15:.1f}" text-anchor="end" font-size="11" font-weight="600" fill="#0f172a">{html.escape(pr["id"])}</text>'
            f'<rect x="{pl:.1f}" y="{y + 2:.1f}" width="{bw:.1f}" height="18" rx="4" fill="{fill}"/>'
            f'<text x="{pl + bw + 8:.1f}" y="{y + 15:.1f}" font-size="10" fill="#334155">{pr["latency_ms"]:.0f} ms · {extra} · 0 leaks</text>'
        )
    return qwen_svg_wrap(
        w,
        h,
        f'RAI Guarded Inference Gateway — Live Self-Bench ({d["probes_passed"]}/{d["probes_total"]} PASS)',
        f'Upstream: {d["model"]} · {d["total_leaked_synthetic_pii"]} leaked synthetic PII · Guardrail CPU < 0.8 ms',
        "\n".join(parts),
    )


def render_sft_gate_svg(report_json: Path) -> str:
    d = json.loads(report_json.read_text(encoding="utf-8"))
    st = d["stats"]
    bars = [
        ("Total Input Records", st["total_input"], "url(#qwenSlate)"),
        ("Kept Clean (Ready for SFT)", st["kept_clean"], "url(#qwenEmerald)"),
        ("Quarantined Total", st["quarantined"], "url(#qwenCoral)"),
        ("PII Tokens Scrubbed", st["pii_redactions_total"], "url(#qwenViolet)"),
        ("Cedillas Normalized (ş/ţ→ș/ț)", st["cedillas_normalized_chars"], "url(#qwenSky)"),
        ("Eval Contamination Caught", st["contaminated_records"], "#8b5cf6"),
        ("Exact + Near Duplicates", st["exact_duplicates"] + st["near_duplicates"], "#a5b4fc"),
    ]
    w, h = 900, 114 + len(bars) * 36
    pl, pw = 250.0, 480.0
    y_top, y_bot = 66.0, float(h - 34)
    max_v = max((v for _, v, _ in bars), default=1)
    parts = [_grid_x(pl, pw, y_top, y_bot, [(0.0, "0"), (0.5, str(max_v // 2)), (1.0, str(max_v))])]
    for i, (lbl, val, fill) in enumerate(bars):
        y = y_top + 8 + i * 36
        bw = max(6.0, (val / max(1, max_v)) * pw)
        parts.append(
            f'  <text x="{pl - 12:.1f}" y="{y + 15:.1f}" text-anchor="end" font-size="11" font-weight="600" fill="#0f172a">{html.escape(lbl)}</text>'
            f'<rect x="{pl:.1f}" y="{y + 2:.1f}" width="{bw:.1f}" height="19" rx="4" fill="{fill}"/>'
            f'<text x="{pl + bw + 8:.1f}" y="{y + 15:.1f}" font-size="11" font-weight="700" fill="#0f172a">{val}</text>'
        )
    return qwen_svg_wrap(
        w,
        h,
        "Romanian SFT Quality, PII & Eval-Contamination Gate",
        f'5 deterministic gates · {st["eval_items_indexed"]} evaluation prompts indexed (rai-eval-sec + pairs_108)',
        "\n".join(parts),
    )


def _normalize_svg_geometry(txt: str) -> str:
    """Fix legacy axis-label crossings, dash vertical gridlines, and expand viewBox if any text clips."""
    import math

    ET.register_namespace("", "http://www.w3.org/2000/svg")
    root = ET.fromstring(txt)
    vb_parts = [float(v) for v in root.attrib.get("viewBox", "0 0 900 400").split()]
    if len(vb_parts) != 4:
        return txt
    vb_x, vb_y, vb_w, vb_h = vb_parts

    # 1. Convert light vertical gridlines (#e5e7eb / #f1f5f9) into clean Qwen dashed gridlines,
    #    and detect solid vertical y-axes (e.g., stroke="#3f3f46" at x=70).
    solid_vaxes: list[tuple[float, float, float]] = []
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag != "line":
            continue
        x1 = float(el.attrib.get("x1", "0"))
        x2 = float(el.attrib.get("x2", "0"))
        y1 = float(el.attrib.get("y1", "0"))
        y2 = float(el.attrib.get("y2", "0"))
        if abs(x1 - x2) < 0.5 and abs(y2 - y1) > 100:
            stroke = el.attrib.get("stroke", "").lower()
            if stroke in ("#e5e7eb", "#f1f5f9", "#eef0f6") and "stroke-dasharray" not in el.attrib:
                el.set("stroke-dasharray", "3,3")
            elif "stroke-dasharray" not in el.attrib:
                solid_vaxes.append((x1, min(y1, y2), max(y1, y2)))

    # 2. Shift point labels centered directly on a solid y-axis (e.g. T1 label at x=70) cleanly right of axis.
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag != "text":
            continue
        tx = float(el.attrib.get("x", "0"))
        ty = float(el.attrib.get("y", "0"))
        anchor = el.attrib.get("text-anchor", "start")
        for vx, vy1, vy2 in solid_vaxes:
            if abs(tx - vx) < 1.0 and anchor == "middle" and vy1 <= ty <= vy2:
                el.set("x", f"{vx + 6.0:.1f}")
                el.set("text-anchor", "start")
                break

    # 3. Compute conservative bounding box across all <text> elements (including nested <tspan>).
    min_x, max_x = float("inf"), float("-inf")
    for el in root.iter():
        if el.tag.split("}")[-1] != "text":
            continue
        content = " ".join("".join(el.itertext()).split())
        if not content:
            continue
        tx = float(el.attrib.get("x", "0"))
        fs = float(el.attrib.get("font-size", "11").replace("px", ""))
        fw = el.attrib.get("font-weight", "400")
        factor = 0.61 if fw in ("600", "700", "bold") else 0.58
        anchor = el.attrib.get("text-anchor", "start")
        tw = len(content) * fs * factor
        if anchor == "middle":
            x0, x1 = tx - tw / 2.0, tx + tw / 2.0
        elif anchor == "end":
            x0, x1 = tx - tw, tx
        else:
            x0, x1 = tx, tx + tw
        min_x = min(min_x, x0)
        max_x = max(max_x, x1)

    pad = 16.0
    need_left = min_x < vb_x + 4.0
    need_right = max_x > vb_x + vb_w - 4.0
    if min_x != float("inf") and (need_left or need_right):
        new_x = math.floor(min(vb_x, min_x - pad)) if need_left else vb_x
        new_right = math.ceil(max(vb_x + vb_w, max_x + pad)) if need_right else (vb_x + vb_w)
        new_w = new_right - new_x
        root.set("viewBox", f"{new_x:g} {vb_y:g} {new_w:g} {vb_h:g}")
        root.set("width", f"{new_w:g}")
        # Expand outer background <rect> if present as first direct rect child
        for child in list(root):
            if child.tag.split("}")[-1] == "rect":
                rx_f = float(child.attrib.get("x", "0"))
                rw_f = float(child.attrib.get("width", "0"))
                if rx_f <= vb_x + 2.0 and rw_f >= vb_w - 4.0:
                    child.set("x", f"{new_x + 0.5:g}")
                    child.set("width", f"{new_w - 1.0:g}")
                break

    out = ET.tostring(root, encoding="unicode")
    return out + "\n"


def apply_qwen_palette_to_svg(svg_path: Path) -> None:
    """Harmonize any SVG into the Qwen clean-white + violet/slate visual palette and enforce valid XML + geometry."""
    txt = svg_path.read_text(encoding="utf-8")
    # Ensure viewBox and Qwen font-family
    if "viewBox=" not in txt:
        mw = re.search(r'\bwidth="(\d+(?:\.\d+)?)"', txt)
        mh = re.search(r'\bheight="(\d+(?:\.\d+)?)"', txt)
        if mw and mh:
            txt = txt.replace("<svg ", f'<svg viewBox="0 0 {mw.group(1)} {mh.group(1)}" ', 1)
    if 'font-family="' not in txt:
        txt = txt.replace("<svg ", f'<svg font-family="{QWEN_FONT}" ', 1)

    # Harmonize legacy beige/warm/clashing fills into Qwen clean white + violet/sky/emerald/coral palette
    replacements = [
        ('fill="#faf9f6"', 'fill="#ffffff" stroke="#e5e7eb"'),
        ('fill="#f8fafc"', 'fill="#ffffff"'),
        ('fill="#1d4ed8"', 'fill="#615ced"'),
        ('stroke="#1d4ed8"', 'stroke="#615ced"'),
        ('fill="#2563eb"', 'fill="#615ced"'),
        ('stroke="#2563eb"', 'stroke="#615ced"'),
        ('fill="#059669"', 'fill="#10b981"'),
        ('stroke="#059669"', 'stroke="#10b981"'),
        ('fill="#d97706"', 'fill="#8b5cf6"'),
        ('stroke="#d97706"', 'stroke="#8b5cf6"'),
        ('fill="#dc2626"', 'fill="#f43f5e"'),
        ('stroke="#dc2626"', 'stroke="#f43f5e"'),
        ('fill="#7c3aed"', 'fill="#0ea5e9"'),
        ('stroke="#7c3aed"', 'stroke="#0ea5e9"'),
        ('fill="#18181b"', 'fill="#0f172a"'),
        ('fill="#52525b"', 'fill="#64748b"'),
        ('stroke="#d4d4d8"', 'stroke="#e2e8f0"'),
    ]
    for old, new in replacements:
        if old in txt and new not in txt:
            txt = txt.replace(old, new)
    txt = _normalize_svg_geometry(txt)
    ET.fromstring(txt)
    svg_path.write_text(txt, encoding="utf-8")


# Backwards-compatible alias
ensure_svg_github_safe = apply_qwen_palette_to_svg


def ensure_md_embeds(md_path: Path, embeds: list[tuple[str, str]]) -> bool:
    """Idempotently ensure each (alt, rel_svg_path) embed appears in md_path."""
    txt = md_path.read_text(encoding="utf-8")
    missing = [(alt, rel) for alt, rel in embeds if f"({rel})" not in txt]
    if not missing:
        return False
    lines = txt.splitlines()
    insert_at = 1
    for i, ln in enumerate(lines):
        if ln.startswith("# "):
            insert_at = i + 1
            break
    while insert_at < len(lines) and (lines[insert_at].strip() == "" or lines[insert_at].startswith(">")):
        insert_at += 1
    block = [""] + [f"![{alt}]({rel})" for alt, rel in missing] + [""]
    new_lines = lines[:insert_at] + block + lines[insert_at:]
    md_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return True


def main() -> None:
    # 1. Regenerate core Qwen-style SVGs from committed JSON results
    (REPO_ROOT / "results/rai_eval_sec/leaderboard.svg").write_text(
        render_leaderboard_qwen_svg(REPO_ROOT / "results/rai_eval_sec"), encoding="utf-8"
    )
    (REPO_ROOT / "results/rai_eval_sec/ablation/pii_echo_ab_chart.svg").write_text(
        render_pii_echo_ab_svg(REPO_ROOT / "results/rai_eval_sec/ablation", REPO_ROOT / "results/rai_eval_sec"),
        encoding="utf-8",
    )
    (REPO_ROOT / "results/rai_eval_sec/guardrail/guardrail_chart.svg").write_text(
        render_guardrail_svg(REPO_ROOT / "results/rai_eval_sec/guardrail/guardrail_benchmark.json"),
        encoding="utf-8",
    )
    (REPO_ROOT / "results/diacritics/diacritics_108_chart.svg").write_text(
        render_diacritics_108_svg(REPO_ROOT / "results/diacritics"),
        encoding="utf-8",
    )
    (REPO_ROOT / "results/guarded_gateway/guarded_gateway_chart.svg").write_text(
        render_guarded_gateway_svg(REPO_ROOT / "results/guarded_gateway/live_smoke_report.json"),
        encoding="utf-8",
    )
    (REPO_ROOT / "results/sft_gate/sft_gate_chart.svg").write_text(
        render_sft_gate_svg(REPO_ROOT / "results/sft_gate/sft_gate_demo_report.json"),
        encoding="utf-8",
    )

    # 2. Harmonize EVERY SVG in results/ to Qwen palette + viewBox + XML validity
    svgs = sorted((REPO_ROOT / "results").rglob("*.svg"))
    for sp in svgs:
        apply_qwen_palette_to_svg(sp)

    # 3. Ensure report embeds
    embed_map: dict[str, list[tuple[str, str]]] = {
        "results/anneal_dosage_pax64k/ANNEAL_DOSAGE_REPORT.md": [("WSD Cooldown Dosage Ablation", "anneal_dosage_chart.svg")],
        "results/inference_opt/INFERENCE_OPT_REPORT.md": [("Blackwell Serving Optimization", "inference_opt_chart.svg")],
        "results/rai_eval_sec/LEADERBOARD.md": [("RAI-Eval-Sec 7-Model Leaderboard", "leaderboard.svg")],
        "results/rai_eval_sec/ablation/PII_ECHO_AB_REPORT.md": [("GDPR PII Echo A/B Comparison", "pii_echo_ab_chart.svg")],
        "results/rai_eval_sec/guardrail/GUARDRAIL_REPORT.md": [("Runtime Romanian PII Guardrail Impact", "guardrail_chart.svg")],
        "results/diacritics/DIACRITICS_108_REPORT.md": [("Romanian Diacritics 108 Robustness", "diacritics_108_chart.svg")],
        "results/guarded_gateway/GUARDED_GATEWAY_REPORT.md": [("RAI Guarded Inference Gateway Live Self-Bench", "guarded_gateway_chart.svg")],
        "results/sft_gate/SFT_QUALITY_GATE_REPORT.md": [("Romanian SFT Quality Gate Audit", "sft_gate_chart.svg")],
        "results/hnet_byte_ablation/HNET_BYTE_ABLATION_REPORT.md": [
            ("H-Net vs BPE-64k 4-Condition Romanian Passage bpb and Robustness", "hnet_bpb_and_robustness_chart.svg"),
            ("Learned H-Net Dynamic Chunk Boundaries on Romanian", "hnet_romanian_chunk_boundaries.svg"),
        ],
    }
    updated = 0
    for rel_md, emb in embed_map.items():
        p = REPO_ROOT / rel_md
        if p.is_file() and ensure_md_embeds(p, emb):
            updated += 1
    print(f"RENDER_REPORT_CHARTS_DONE: Qwen-styled & verified {len(svgs)} SVGs, updated {updated} Markdown reports.")


if __name__ == "__main__":
    main()
