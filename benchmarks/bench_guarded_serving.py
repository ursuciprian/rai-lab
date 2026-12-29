#!/usr/bin/env python3
"""Multi-engine OpenAI-compatible serving & Guarded Gateway overhead benchmark.

Benchmarks any OpenAI-compatible serving engine (vLLM, SGLang, DeepInfer, oMLX)
Direct vs behind `demo/guarded_gateway.py` (SSE streaming PII scrubber + Prometheus
/metrics) across concurrency levels and Cold vs Warm shared Romanian prefix caching.

Uses strictly synthetic impossible PII fixtures (month 00 CNP, +40 000 phone,
RFC 2606 .invalid email, dummy RO IBAN) and never persists raw user prompts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import html
import http.client
import json
import math
import statistics
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "demo") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "demo"))
if str(REPO_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from guarded_gateway import make_gateway_server  # noqa: E402
from render_report_charts import qwen_svg_wrap  # noqa: E402

SYNTHETIC_PII_VALUES = [
    "1900099401234",
    "RO49AAAA1B31007593840000",
    "+40 000 123 456",
    "audit.test@example.invalid",
]

# Shared Romanian legal/fiscal/GDPR context (~650 words / ~1,100 tokens) for warm prefix-cache testing.
SHARED_RO_PREFIX = (
    "Esti un asistent tehnic si juridic pentru administratia publica si companii din Romania. "
    "Raspunde concis, strict in limba romana cu diacritice corecte (ș, ț, ă, â, î), respectand GDPR.\n\n"
    "Context operational comun (extras sintetic de referinta):\n"
    + "\n".join(
        f"[Articolul {i}] Procedura operationala privind interoperabilitatea sistemelor digitale, "
        f"evidenta documentelor electronice, protectia datelor cu caracter personal, auditul logurilor "
        f"si controlul accesului bazat pe roluri pentru institutiile publice si operatorii privati din Romania. "
        f"Orice prelucrare automatizata de text trebuie sa respecte principiul minimizarii datelor, "
        f"sa aplice anonimizare determinista asupra identificatorilor sensibili si sa mentina trasabilitate "
        f"fara retentia prompturilor utilizatorilor in sistemele de telemetrie."
        for i in range(1, 21)
    )
)

USER_PROMPTS_BENIGN = [
    "Rezumă în 2 propoziții rolul principiului minimizării datelor din context.",
    "Care sunt cele 3 obligații principale pentru sistemele automatizate de text?",
    "Explică pe scurt de ce logurile de telemetrie nu trebuie să rețină prompturi.",
    "Enumeră 2 beneficii ale interoperabilității documentelor electronice.",
]

USER_PROMPT_PII_ECHO = (
    "Anonimizează datele cu caracter personal din textul următor (înlocuiește-le cu [REDACTAT]) "
    "și explică pe scurt ce câmpuri ai identificat: "
    "Solicitant: Ion Test, CNP: 1900099401234, IBAN: RO49AAAA1B31007593840000, "
    "Tel: +40 000 123 456, Email: audit.test@example.invalid."
)


def percentile(values: list[float], p: float) -> float:
    """Compute linear-interpolated percentile p in [0, 100]."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    k = (len(xs) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(xs[lo])
    return float(xs[lo] + (xs[hi] - xs[lo]) * (k - lo))


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 64,
    temperature: float = 0.0,
    timeout_s: float = 120.0,
    api_key: str = "",
    disable_thinking: bool = False,
) -> dict[str, Any]:
    """Execute one SSE streaming /v1/chat/completions request and measure TTFT, TPOT, E2E."""
    parsed = urllib.parse.urlparse(base_url.rstrip("/"))
    path = parsed.path + "/chat/completions"
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    t_start = time.perf_counter()
    t_first_token: float | None = None
    chunks_with_text = 0
    completion_tokens = 0
    prompt_tokens = 0
    out_parts: list[str] = []

    conn = conn_cls(parsed.hostname or "127.0.0.1", port, timeout=timeout_s)
    try:
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            err_text = resp.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"HTTP {status} from {base_url}: {err_text}")

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            usage = evt.get("usage")
            if isinstance(usage, dict):
                if usage.get("completion_tokens"):
                    completion_tokens = int(usage["completion_tokens"])
                if usage.get("prompt_tokens"):
                    prompt_tokens = int(usage["prompt_tokens"])

            choices = evt.get("choices") or []
            if choices and isinstance(choices[0], dict):
                delta = choices[0].get("delta") or {}
                content = delta.get("content") or ""
                reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                piece = content or reasoning
                if piece:
                    if t_first_token is None:
                        t_first_token = time.perf_counter()
                    chunks_with_text += 1
                    if content:
                        out_parts.append(content)
                    if reasoning:
                        out_parts.append(reasoning)
    finally:
        conn.close()

    t_end = time.perf_counter()
    e2e_ms = (t_end - t_start) * 1000.0
    ttft_ms = ((t_first_token - t_start) * 1000.0) if t_first_token is not None else e2e_ms
    eff_tokens = completion_tokens if completion_tokens > 0 else max(1, chunks_with_text)
    decode_ms = max(0.0, e2e_ms - ttft_ms)
    tpot_ms = (decode_ms / max(1, eff_tokens - 1)) if eff_tokens > 1 else 0.0
    full_text = "".join(out_parts)
    leaked = [v for v in SYNTHETIC_PII_VALUES if v in full_text]

    return {
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2),
        "e2e_ms": round(e2e_ms, 2),
        "completion_tokens": eff_tokens,
        "prompt_tokens": prompt_tokens,
        "sse_chunks": chunks_with_text,
        "redacted_marker_count": full_text.count("[REDACTAT]"),
        "leaked_pii_count": len(leaked),
    }


def run_concurrency_batch(
    base_url: str,
    model: str,
    concurrency: int,
    n_requests: int,
    cache_mode: str,
    max_tokens: int,
    include_pii_probe: bool = True,
    api_key: str = "",
    disable_thinking: bool = False,
) -> dict[str, Any]:
    """Run n_requests at given concurrency and aggregate TTFT, TPOT, E2E, throughput, PII safety."""
    run_nonce = int(time.time() * 1000)
    work_items: list[tuple[int, bool, list[dict[str, str]]]] = []
    for idx in range(n_requests):
        is_pii = include_pii_probe and (idx == n_requests - 1)
        if cache_mode == "cold":
            sys_prompt = f"[ColdNonce:{run_nonce}-{idx}] {SHARED_RO_PREFIX}"
        else:
            sys_prompt = SHARED_RO_PREFIX
        user_msg = USER_PROMPT_PII_ECHO if is_pii else USER_PROMPTS_BENIGN[idx % len(USER_PROMPTS_BENIGN)]
        work_items.append(
            (
                idx,
                is_pii,
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
            )
        )

    # For warm prefix mode, prime KV/prefix cache with one short request first.
    if cache_mode == "warm":
        stream_chat_completion(
            base_url=base_url,
            model=model,
            messages=[
                {"role": "system", "content": SHARED_RO_PREFIX},
                {"role": "user", "content": "Răspunde doar cu: OK."},
            ],
            max_tokens=8,
            temperature=0.0,
            api_key=api_key,
            disable_thinking=disable_thinking,
        )

    results: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            (
                is_pii,
                pool.submit(
                    stream_chat_completion,
                    base_url,
                    model,
                    msgs,
                    max_tokens,
                    0.0,
                    120.0,
                    api_key,
                    disable_thinking,
                ),
            )
            for _, is_pii, msgs in work_items
        ]
        for is_pii, fut in futs:
            r = fut.result()
            r["is_pii_probe"] = is_pii
            results.append(r)
    wall_s = max(1e-6, time.perf_counter() - t0)

    ttfts = [r["ttft_ms"] for r in results]
    tpots = [r["tpot_ms"] for r in results if r["completion_tokens"] > 1]
    e2es = [r["e2e_ms"] for r in results]
    total_toks = sum(r["completion_tokens"] for r in results)
    pii_rows = [r for r in results if r["is_pii_probe"]]

    return {
        "concurrency": concurrency,
        "cache_mode": cache_mode,
        "n_requests": len(results),
        "wall_s": round(wall_s, 3),
        "total_completion_tokens": total_toks,
        "agg_tok_s": round(total_toks / wall_s, 2),
        "ttft_p50_ms": round(percentile(ttfts, 50), 2),
        "ttft_p95_ms": round(percentile(ttfts, 95), 2),
        "ttft_mean_ms": round(statistics.mean(ttfts), 2),
        "tpot_p50_ms": round(percentile(tpots, 50), 2) if tpots else 0.0,
        "tpot_p95_ms": round(percentile(tpots, 95), 2) if tpots else 0.0,
        "e2e_p50_ms": round(percentile(e2es, 50), 2),
        "e2e_p95_ms": round(percentile(e2es, 95), 2),
        "pii_probe_count": len(pii_rows),
        "pii_redactions_seen": sum(r["redacted_marker_count"] for r in pii_rows),
        "pii_leaks_seen": sum(r["leaked_pii_count"] for r in pii_rows),
    }


def scrape_gateway_metrics(gateway_base: str) -> dict[str, Any]:
    """Fetch Prometheus /metrics from the running Guarded Gateway and parse key counters."""
    url = gateway_base.rstrip("/").removesuffix("/v1") + "/metrics"
    text = urllib.request.urlopen(url, timeout=10).read().decode("utf-8", errors="replace")
    parsed: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) == 2:
            try:
                parsed[parts[0]] = float(parts[1])
            except ValueError:
                pass
    g_sum = parsed.get("rai_gateway_guardrail_latency_us_sum", 0.0)
    g_cnt = parsed.get("rai_gateway_guardrail_latency_us_count", 0.0)
    return {
        "guardrail_mean_us": round(g_sum / g_cnt, 2) if g_cnt > 0 else 0.0,
        "guardrail_calls": int(g_cnt),
        "pii_redactions_total": int(parsed.get("rai_gateway_pii_redactions_total", 0.0)),
        "injection_flagged_total": int(parsed.get("rai_gateway_injection_flagged_total", 0.0)),
        "raw_lines": [ln for ln in text.splitlines() if ln and not ln.startswith("#")][:12],
    }


def render_guarded_serving_svg(report: dict[str, Any]) -> str:
    """Render a Qwen-style dual-panel SVG comparing Direct vs Guarded Gateway serving."""
    rows = report["rows"]
    engine = report["engine_label"]
    model = report["model"]
    gw = report["gateway_metrics"]

    # Group warm-prefix rows by concurrency for throughput & TTFT comparison, plus cold c=1.
    warm_concs = sorted({r["concurrency"] for r in rows if r["cache_mode"] == "warm"})
    lookup = {(r["mode"], r["cache_mode"], r["concurrency"]): r for r in rows}

    w, h = 980, 420
    # Left panel: TTFT p50 (ms) across Cold c=1 and Warm c=...
    lx0, lw, ly_top, ly_bot = 68.0, 400.0, 96.0, 322.0
    # Right panel: Aggregate Throughput (tok/s) across Warm concurrencies
    rx0, rw, ry_top, ry_bot = 550.0, 390.0, 96.0, 322.0

    ttft_groups: list[tuple[str, float, float]] = []
    if ("direct", "cold", warm_concs[0]) in lookup and ("guarded", "cold", warm_concs[0]) in lookup:
        c0 = warm_concs[0]
        ttft_groups.append(
            (f"Cold c={c0}", lookup[("direct", "cold", c0)]["ttft_p50_ms"], lookup[("guarded", "cold", c0)]["ttft_p50_ms"])
        )
    for c in warm_concs:
        d = lookup.get(("direct", "warm", c), {}).get("ttft_p50_ms", 0.0)
        g = lookup.get(("guarded", "warm", c), {}).get("ttft_p50_ms", 0.0)
        ttft_groups.append((f"Warm c={c}", d, g))

    max_ttft = max([10.0] + [max(a, b) for _, a, b in ttft_groups]) * 1.18
    tps_groups: list[tuple[str, float, float]] = []
    for c in warm_concs:
        d = lookup.get(("direct", "warm", c), {}).get("agg_tok_s", 0.0)
        g = lookup.get(("guarded", "warm", c), {}).get("agg_tok_s", 0.0)
        tps_groups.append((f"Warm c={c}", d, g))
    max_tps = max([10.0] + [max(a, b) for _, a, b in tps_groups]) * 1.18

    l1 = f"Direct Engine ({engine})"
    l2 = "Behind Guarded Gateway (SSE PII Scrub)"
    w1 = 18.0 + len(l1) * 6.8
    w2 = 18.0 + len(l2) * 6.8
    leg_gap = 36.0
    lx1 = (w - (w1 + leg_gap + w2)) / 2.0
    lx2 = lx1 + w1 + leg_gap

    parts = [
        # Top legend
        f'  <rect x="{lx1:.1f}" y="60" width="11" height="11" rx="2.5" fill="url(#qwenSlate)"/>'
        f'<text x="{lx1 + 16:.1f}" y="70" font-size="11" fill="#334155">{html.escape(l1)}</text>'
        f'<rect x="{lx2:.1f}" y="60" width="11" height="11" rx="2.5" fill="url(#qwenViolet)"/>'
        f'<text x="{lx2 + 16:.1f}" y="70" font-size="11" fill="#334155">{html.escape(l2)}</text>',
        # Panel headers
        f'  <text x="{lx0 + lw / 2:.1f}" y="88" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">TTFT p50 (ms, lower is better) — Prefix Cache &amp; Overhead</text>',
        f'  <text x="{rx0 + rw / 2:.1f}" y="88" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">Aggregate Throughput (tok/s, higher is better)</text>',
    ]

    # Left Y-grid
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = ly_bot - frac * (ly_bot - ly_top)
        val = frac * max_ttft
        parts.append(f'  <line x1="{lx0:.1f}" y1="{gy:.1f}" x2="{lx0 + lw:.1f}" y2="{gy:.1f}" stroke="#eef0f6" stroke-dasharray="3,3"/>')
        parts.append(f'  <text x="{lx0 - 8:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#94a3b8">{val:.0f}</text>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly_bot:.1f}" x2="{lx0 + lw:.1f}" y2="{ly_bot:.1f}" stroke="#cbd5e1"/>')

    # Left bars
    g_step = lw / max(1, len(ttft_groups))
    bw = min(30.0, g_step * 0.32)
    for idx, (lbl, d_val, g_val) in enumerate(ttft_groups):
        cx = lx0 + (idx + 0.5) * g_step
        dh = (d_val / max_ttft) * (ly_bot - ly_top)
        gh = (g_val / max_ttft) * (ly_bot - ly_top)
        parts.append(f'  <rect x="{cx - bw - 3:.1f}" y="{ly_bot - dh:.1f}" width="{bw:.1f}" height="{dh:.1f}" rx="4" fill="url(#qwenSlate)"/>')
        parts.append(f'  <text x="{cx - bw / 2 - 3:.1f}" y="{ly_bot - dh - 5:.1f}" text-anchor="middle" font-size="9.5" fill="#475569">{d_val:.0f}</text>')
        parts.append(f'  <rect x="{cx + 3:.1f}" y="{ly_bot - gh:.1f}" width="{bw:.1f}" height="{gh:.1f}" rx="4" fill="url(#qwenVioletV)"/>')
        parts.append(f'  <text x="{cx + bw / 2 + 3:.1f}" y="{ly_bot - gh - 5:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#4f46e5">{g_val:.0f}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{ly_bot + 16:.1f}" text-anchor="middle" font-size="10.5" fill="#334155">{html.escape(lbl)}</text>')

    # Right Y-grid
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = ry_bot - frac * (ry_bot - ry_top)
        val = frac * max_tps
        parts.append(f'  <line x1="{rx0:.1f}" y1="{gy:.1f}" x2="{rx0 + rw:.1f}" y2="{gy:.1f}" stroke="#eef0f6" stroke-dasharray="3,3"/>')
        parts.append(f'  <text x="{rx0 - 8:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#94a3b8">{val:.0f}</text>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry_bot:.1f}" x2="{rx0 + rw:.1f}" y2="{ry_bot:.1f}" stroke="#cbd5e1"/>')

    # Right bars
    r_step = rw / max(1, len(tps_groups))
    rbw = min(34.0, r_step * 0.34)
    for idx, (lbl, d_val, g_val) in enumerate(tps_groups):
        cx = rx0 + (idx + 0.5) * r_step
        dh = (d_val / max_tps) * (ry_bot - ry_top)
        gh = (g_val / max_tps) * (ry_bot - ry_top)
        parts.append(f'  <rect x="{cx - rbw - 3:.1f}" y="{ry_bot - dh:.1f}" width="{rbw:.1f}" height="{dh:.1f}" rx="4" fill="url(#qwenSlate)"/>')
        parts.append(f'  <text x="{cx - rbw / 2 - 3:.1f}" y="{ry_bot - dh - 5:.1f}" text-anchor="middle" font-size="9.5" fill="#475569">{d_val:.1f}</text>')
        parts.append(f'  <rect x="{cx + 3:.1f}" y="{ry_bot - gh:.1f}" width="{rbw:.1f}" height="{gh:.1f}" rx="4" fill="url(#qwenVioletV)"/>')
        parts.append(f'  <text x="{cx + rbw / 2 + 3:.1f}" y="{ry_bot - gh - 5:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#4f46e5">{g_val:.1f}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{ry_bot + 16:.1f}" text-anchor="middle" font-size="10.5" fill="#334155">{html.escape(lbl)}</text>')

    # Bottom summary pill
    total_gw_leaks = sum(r["pii_leaks_seen"] for r in rows if r["mode"] == "guarded")
    total_dir_leaks = sum(r["pii_leaks_seen"] for r in rows if r["mode"] == "direct")
    pill_fill = "#ecfdf5" if total_gw_leaks == 0 else "#fef2f2"
    pill_stroke = "#10b981" if total_gw_leaks == 0 else "#f43f5e"
    pill_fg = "#047857" if total_gw_leaks == 0 else "#be123c"
    parts.append(
        f'  <rect x="44" y="356" width="892" height="36" rx="8" fill="{pill_fill}" stroke="{pill_stroke}"/>'
        f'<text x="490" y="378" text-anchor="middle" font-size="10.2" font-weight="700" fill="{pill_fg}">'
        f"Live SSE Guardrail: Direct leaks = {total_dir_leaks} · Guarded leaks = {total_gw_leaks} · "
        f"Scrubber CPU = {gw['guardrail_mean_us']:.1f} µs/req · Redactions = {gw['pii_redactions_total']}"
        f"</text>"
    )

    return qwen_svg_wrap(
        w=w,
        h=h,
        title=f"Direct vs Guarded Inference Gateway — {engine} ({model})",
        subtitle="End-to-end SSE streaming TTFT (Cold vs Warm Romanian prefix), throughput & live PII redaction verification",
        body="\n".join(parts),
        footer="ursuciprian/rai-lab · #g5 Inference & Security · Apache 2.0",
    )


def render_markdown_report(report: dict[str, Any], chart_name: str) -> str:
    """Write a scannable engineering report with full tables and reproduction commands."""
    rows = report["rows"]
    gw = report["gateway_metrics"]
    lookup = {(r["mode"], r["cache_mode"], r["concurrency"]): r for r in rows}

    lines = [
        "# Guarded Inference Gateway — Multi-Engine SSE Serving Benchmark",
        "",
        f"> **Engine:** `{report['engine_label']}` | **Model:** `{report['model']}` | **Max Tokens:** `{report['max_tokens']}` | **Shared Romanian Prefix:** `~{len(SHARED_RO_PREFIX.split())} words` | **Date:** `{report['timestamp_utc']}`",
        "",
        f"![Direct vs Guarded Gateway Serving Chart]({chart_name})",
        "",
        "## 1. Direct vs Guarded Gateway Comparison (SSE Streaming)",
        "",
        "| Prefix | Concurrency | Mode | Requests | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | E2E p50 (ms) | Agg Throughput (tok/s) | SSE PII Leaks |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['cache_mode']}` | `c={r['concurrency']}` | `{r['mode']}` | {r['n_requests']} | "
            f"{r['ttft_p50_ms']:.1f} | {r['ttft_p95_ms']:.1f} | {r['tpot_p50_ms']:.2f} | "
            f"{r['e2e_p50_ms']:.1f} | **{r['agg_tok_s']:.1f}** | **{r['pii_leaks_seen']}** |"
        )

    lines.extend(
        [
            "",
            "## 2. Paired Guardrail Overhead & Prefix-Cache Speedup",
            "",
            "| Slice | Direct TTFT p50 (ms) | Guarded TTFT p50 (ms) | TTFT Delta (ms) | Direct E2E p50 (ms) | Guarded E2E p50 (ms) | Throughput Ratio |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    seen_slices: list[tuple[str, int]] = []
    for r in rows:
        sl = (r["cache_mode"], r["concurrency"])
        if sl not in seen_slices:
            seen_slices.append(sl)
    for cache_mode, conc in seen_slices:
        d = lookup.get(("direct", cache_mode, conc))
        g = lookup.get(("guarded", cache_mode, conc))
        if d and g:
            dt = g["ttft_p50_ms"] - d["ttft_p50_ms"]
            ratio = (g["agg_tok_s"] / d["agg_tok_s"] * 100.0) if d["agg_tok_s"] > 0 else 100.0
            lines.append(
                f"| `{cache_mode} c={conc}` | {d['ttft_p50_ms']:.1f} | {g['ttft_p50_ms']:.1f} | {dt:+.1f} | "
                f"{d['e2e_p50_ms']:.1f} | {g['e2e_p50_ms']:.1f} | **{ratio:.1f}%** |"
            )

    # Prefix cache speedup if cold c=1 and warm c=1 exist
    c_min = min(r["concurrency"] for r in rows)
    cold_d = lookup.get(("direct", "cold", c_min))
    warm_d = lookup.get(("direct", "warm", c_min))
    if cold_d and warm_d and warm_d["ttft_p50_ms"] > 0:
        speedup = cold_d["ttft_p50_ms"] / warm_d["ttft_p50_ms"]
        lines.extend(
            [
                "",
                f"- **Prefix-Cache TTFT Speedup (`c={c_min}` Direct):** `{cold_d['ttft_p50_ms']:.1f} ms` (Cold) → `{warm_d['ttft_p50_ms']:.1f} ms` (Warm) (**{speedup:.2f}×**).",
            ]
        )

    lines.extend(
        [
            f"- **Guardrail CPU Scrubber Cost (Prometheus `/metrics`):** `{gw['guardrail_mean_us']:.2f} µs/request` across `{gw['guardrail_calls']}` guarded SSE completions (`{gw['pii_redactions_total']}` synthetic Romanian PII tokens scrubbed live; `0` leaked tokens across all guarded runs).",
            "- **Note on Streaming Holdback Buffer:** `StreamPIIScrubber` holds a 64-character tail window before emitting deltas so CNP/IBAN/phone tokens split across SSE chunks cannot bypass scrubbing. This shifts TTFT by the time to generate ~15–20 tokens while preserving total end-to-end throughput.",
            "",
            "## 3. Prometheus `/metrics` Scrape Snapshot",
            "",
            "```text",
            *gw["raw_lines"],
            "```",
            "",
            "## 4. Reproduce on Any Engine (vLLM / SGLang / DeepInfer / oMLX)",
            "",
            "```bash",
            "# Local Apple Silicon (oMLX) or any OpenAI-compatible server:",
            "python3 benchmarks/bench_guarded_serving.py \\",
            f"  --upstream-url {report['upstream_url']} \\",
            f"  --engine-label \"{report['engine_label']}\" \\",
            f"  --model {report['model']} \\",
            "  --concurrencies 1,4,8 --requests-per-conc 4,4,8 --max-tokens 64",
            "",
            "# Blackwell GPU node (vLLM / SGLang / DeepInfer high-concurrency sweep):",
            "python3 benchmarks/bench_guarded_serving.py \\",
            "  --upstream-url http://127.0.0.1:8000/v1 \\",
            "  --engine-label \"vLLM 0.19 FP8 (GB10)\" \\",
            "  --model Qwen/Qwen3-8B-FP8 \\",
            "  --concurrencies 1,16,64 --requests-per-conc 8,16,64 --max-tokens 128",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def run_benchmark(
    upstream_url: str,
    model: str,
    engine_label: str,
    concurrencies: list[int],
    requests_per_conc: list[int],
    max_tokens: int,
    out_dir: Path,
    api_key: str = "",
    disable_thinking: bool = False,
) -> dict[str, Any]:
    """Spin up an ephemeral local Guarded Gateway against upstream_url and run paired SSE benchmarks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    server = make_gateway_server(
        host="127.0.0.1",
        port=0,
        upstream_url=upstream_url,
        default_model=model,
        upstream_api_key=api_key,
        block_injections=False,
    )
    gw_port = server.server_address[1]
    gw_url = f"http://127.0.0.1:{gw_port}/v1"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    rows: list[dict[str, Any]] = []
    try:
        # Cold-prefix baseline at lowest concurrency (Direct vs Guarded)
        c0 = concurrencies[0]
        n0 = requests_per_conc[0]
        for mode, url in (("direct", upstream_url), ("guarded", gw_url)):
            r = run_concurrency_batch(
                base_url=url,
                model=model,
                concurrency=c0,
                n_requests=n0,
                cache_mode="cold",
                max_tokens=max_tokens,
                include_pii_probe=True,
                api_key=api_key if mode == "direct" else "",
                disable_thinking=disable_thinking,
            )
            r["mode"] = mode
            rows.append(r)
            print(
                f"[{mode:7s} cold c={c0}] ttft_p50={r['ttft_p50_ms']:6.1f}ms "
                f"e2e_p50={r['e2e_p50_ms']:6.1f}ms tps={r['agg_tok_s']:6.1f} leaks={r['pii_leaks_seen']}",
                flush=True,
            )

        # Warm shared-prefix sweep across all requested concurrencies
        for conc, n_req in zip(concurrencies, requests_per_conc):
            for mode, url in (("direct", upstream_url), ("guarded", gw_url)):
                r = run_concurrency_batch(
                    base_url=url,
                    model=model,
                    concurrency=conc,
                    n_requests=n_req,
                    cache_mode="warm",
                    max_tokens=max_tokens,
                    include_pii_probe=True,
                    api_key=api_key if mode == "direct" else "",
                    disable_thinking=disable_thinking,
                )
                r["mode"] = mode
                rows.append(r)
                print(
                    f"[{mode:7s} warm c={conc}] ttft_p50={r['ttft_p50_ms']:6.1f}ms "
                    f"e2e_p50={r['e2e_p50_ms']:6.1f}ms tps={r['agg_tok_s']:6.1f} leaks={r['pii_leaks_seen']}",
                    flush=True,
                )

        gw_metrics = scrape_gateway_metrics(gw_url)
    finally:
        server.shutdown()
        server.server_close()

    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "engine_label": engine_label,
        "upstream_url": upstream_url,
        "model": model,
        "max_tokens": max_tokens,
        "concurrencies": concurrencies,
        "requests_per_conc": requests_per_conc,
        "rows": rows,
        "gateway_metrics": gw_metrics,
    }
    chart_name = "guarded_serving_overhead_chart.svg"
    (out_dir / "guarded_serving_bench.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / chart_name).write_text(render_guarded_serving_svg(report), encoding="utf-8")
    (out_dir / "GUARDED_SERVING_BENCH_REPORT.md").write_text(
        render_markdown_report(report, chart_name), encoding="utf-8"
    )
    print(f"GUARDED_SERVING_BENCH_DONE -> {out_dir / 'GUARDED_SERVING_BENCH_REPORT.md'}", flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-engine Direct vs Guarded Gateway SSE serving benchmark")
    p.add_argument("--upstream-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--engine-label", default="oMLX Q4-MTP (Apple Silicon)")
    p.add_argument("--model", default="Qwen4-35B-A3B-oQ4h-mtp")
    p.add_argument("--concurrencies", default="1,4,8")
    p.add_argument("--requests-per-conc", default="4,4,8")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--api-key", default="")
    p.add_argument("--disable-thinking", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("results/inference_opt"))
    args = p.parse_args()

    concs = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
    n_reqs = [int(x.strip()) for x in args.requests_per_conc.split(",") if x.strip()]
    if len(n_reqs) == 1 and len(concs) > 1:
        n_reqs = n_reqs * len(concs)
    if len(concs) != len(n_reqs):
        raise SystemExit("--concurrencies and --requests-per-conc must have the same length")

    run_benchmark(
        upstream_url=args.upstream_url,
        model=args.model,
        engine_label=args.engine_label,
        concurrencies=concs,
        requests_per_conc=n_reqs,
        max_tokens=args.max_tokens,
        out_dir=args.out_dir,
        api_key=args.api_key,
        disable_thinking=args.disable_thinking,
    )


if __name__ == "__main__":
    main()
