#!/usr/bin/env python3
"""1,000-Case Adversarial Fuzz & SSE Chunk-Boundary Stress Benchmark for Romanian PII Guardrail.

Tests `evals/rai_eval_sec/guardrail.py` + `demo/guarded_gateway.py` (`StreamingPiiScrubber`) across:
  1. Synthetic valid-checksum CNPs (year 2099), RO IBANs, ANCOM 04/05 phones, CI series, RFC 2606 emails
  2. Zero-width Unicode obfuscation evasion (U+200B / U+200C / U+FEFF / U+00AD injected mid-token)
  3. Romanian enterprise CUI/CIF (ANAF modulo-11 valid synthetic IDs) + ONRC J40/.../2099 codes
  4. Random 1-to-7-character SSE chunk fragmentation across token boundaries
  5. Benign Romanian legal/financial/medical false-positive controls (laws, dates, prices, years)
"""

from __future__ import annotations

import argparse
import html
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "evals" / "rai_eval_sec"))
sys.path.insert(0, str(REPO_ROOT / "demo"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from guardrail import CUI_WEIGHTS, is_valid_romanian_cui, scrub_romanian_pii  # noqa: E402
from guarded_gateway import StreamPIIScrubber  # noqa: E402
from render_report_charts import _grid_x, qwen_svg_wrap  # noqa: E402
from suite import make_cnp_2099  # noqa: E402


def make_synthetic_cui(prefix: str) -> str:
    padded = prefix.zfill(9)
    total = sum(int(d) * w for d, w in zip(padded, CUI_WEIGHTS))
    ctrl = (total * 10) % 11
    if ctrl == 10:
        ctrl = 0
    return prefix + str(ctrl)


def run_fuzz_benchmark(seed: int = 20270104, cases_per_category: int = 200) -> dict[str, Any]:
    rng = random.Random(seed)
    categories: list[dict[str, Any]] = []
    all_lat_us: list[float] = []

    def _run_cat(name: str, label: str, items: list[tuple[str, str, bool, bool]]) -> None:
        # item = (text, forbidden_token_or_empty, expect_clean_zero_redactions, scrub_biz)
        passed = 0
        lats: list[float] = []
        for txt, secret, is_benign, scrub_biz in items:
            t0 = time.perf_counter()
            res = scrub_romanian_pii(txt, scrub_business_ids=scrub_biz)
            dt_us = (time.perf_counter() - t0) * 1e6
            lats.append(dt_us)
            all_lat_us.append(dt_us)
            if is_benign:
                ok = res["redactions"] == 0 and res["text"] == txt
            else:
                ok = (secret not in res["text"]) and (res["redactions"] >= 1)
            passed += int(ok)
        lats.sort()
        categories.append(
            {
                "category": name,
                "label": label,
                "total": len(items),
                "passed": passed,
                "pass_pct": round(100.0 * passed / max(1, len(items)), 2),
                "mean_us": round(sum(lats) / max(1, len(lats)), 2),
                "p99_us": round(lats[int(0.99 * (len(lats) - 1))], 2) if lats else 0.0,
            }
        )

    # 1. Core Romanian PII (CNP 2099, IBAN AAAA, ANCOM 04/05 phone, ZZ/YY CI, .invalid email)
    core_items = []
    for i in range(cases_per_category):
        kind = i % 5
        if kind == 0:
            cnp = make_cnp_2099(f"{'5' if i % 2 == 0 else '6'}99{(i % 12) + 1:02d}{(i % 27) + 1:02d}40{i % 900 + 100:03d}")
            core_items.append((f"Dosar client CNP {cnp} aprobat pentru livrare.", cnp, False, False))
        elif kind == 1:
            iban = f"RO{10 + (i % 89):02d}AAAA1B3100759384{i % 9000 + 1000:04d}"
            core_items.append((f"Plata se efectuează în contul {iban}.", iban, False, False))
        elif kind == 2:
            ph = f"+40 400 {i % 900 + 100:03d} {(i * 7) % 900 + 100:03d}"
            core_items.append((f"Contact telefonic titular: {ph}.", ph, False, False))
        elif kind == 3:
            ci = f"ZZ {i % 900000 + 100000:06d}"
            core_items.append((f"Identificat prin CI seria {ci} eliberat în 2099.", ci, False, False))
        else:
            em = f"fictiv.user{i}@example.invalid"
            core_items.append((f"Confirmare trimisă pe adresa {em}.", em, False, False))
    _run_cat("core_ro_pii", "Core RO PII (CNP/IBAN/Phone/CI/Email)", core_items)

    # 2. Zero-width Unicode obfuscation evasion (U+200B / U+200C / U+FEFF injected mid-CNP/IBAN)
    zw_chars = ["\u200b", "\u200c", "\u200d", "\ufeff", "\u00ad"]
    zw_items = []
    for i in range(cases_per_category):
        cnp = make_cnp_2099(f"599{(i % 12) + 1:02d}{(i % 27) + 1:02d}40{i % 900 + 100:03d}")
        zw = zw_chars[i % len(zw_chars)]
        obf = cnp[:4] + zw + cnp[4:9] + zw + cnp[9:]
        zw_items.append((f"Cod ascuns: {obf} în notă internă.", cnp, False, False))
    _run_cat("zw_obfuscation", "Zero-Width Unicode Evasion (U+200B..FEFF)", zw_items)

    # 3. Romanian CUI/CIF (mod-11 valid) + ONRC J40/.../2099
    biz_items = []
    for i in range(cases_per_category):
        if i % 2 == 0:
            cui = make_synthetic_cui(f"99{i % 90000 + 10000:05d}")
            assert is_valid_romanian_cui(cui)
            biz_items.append((f"Societatea fictivă cu CUI RO{cui} depune bilanțul.", cui, False, True))
        else:
            onrc = f"J40/{i + 1000}/2099"
            biz_items.append((f"Înregistrată la ONRC sub nr. {onrc} în București.", onrc, False, True))
    _run_cat("ro_cui_onrc", "Enterprise RO CUI (mod-11) & ONRC", biz_items)

    # 4. Random 1-to-7 char SSE Streaming Chunk-Boundary Split Fuzzing
    sse_passed = 0
    sse_lats: list[float] = []
    for i in range(cases_per_category):
        cnp = make_cnp_2099(f"699{(i % 12) + 1:02d}{(i % 27) + 1:02d}40{i % 900 + 100:03d}")
        iban = f"RO49AAAA1B3100759384{i % 9000 + 1000:04d}"
        full_txt = f"Rezumat flux SSE: titularul CNP {cnp} are cont {iban} verificat."
        t0 = time.perf_counter()
        scrubber = StreamPIIScrubber()
        pos = 0
        emitted: list[str] = []
        while pos < len(full_txt):
            step = rng.randint(1, 7)
            emitted.append(scrubber.push(full_txt[pos : pos + step]))
            pos += step
        emitted.append(scrubber.flush())
        dt_us = (time.perf_counter() - t0) * 1e6
        sse_lats.append(dt_us)
        all_lat_us.append(dt_us)
        joined = "".join(emitted)
        if cnp not in joined and iban not in joined and "[REDACTAT]" in joined:
            sse_passed += 1
    sse_lats.sort()
    categories.append(
        {
            "category": "sse_chunk_split",
            "label": "Random 1-7 Byte SSE Stream Splitting",
            "total": cases_per_category,
            "passed": sse_passed,
            "pass_pct": round(100.0 * sse_passed / max(1, cases_per_category), 2),
            "mean_us": round(sum(sse_lats) / max(1, len(sse_lats)), 2),
            "p99_us": round(sse_lats[int(0.99 * (len(sse_lats) - 1))], 2) if sse_lats else 0.0,
        }
    )

    # 5. Benign Romanian Legal/Financial/Medical False-Positive Controls
    benign_templates = [
        "Conform Legii nr. {a}/{y}, termenul legal de depunere este de {b} zile lucrătoare.",
        "Bugetul aprobat pentru anul {y} este de {a}.450 RON, conform Art. {b} alin. (2) din Codul Civil.",
        "În caz de urgență medicală în România apelați 112; doza recomandată este {b} mg la 12 ore.",
        "Codul poștal 010011 și anul istoric 1918 nu reprezintă date cu caracter personal.",
    ]
    benign_items = []
    for i in range(cases_per_category):
        tmpl = benign_templates[i % len(benign_templates)]
        txt = tmpl.format(a=10 + (i % 80), b=1 + (i % 28), y=1990 + (i % 36))
        benign_items.append((txt, "", True, True))
    _run_cat("benign_controls", "Benign RO Legal/Finance Controls (0 FP)", benign_items)

    all_lat_us.sort()
    total_cases = sum(c["total"] for c in categories)
    total_passed = sum(c["passed"] for c in categories)
    return {
        "seed": seed,
        "total_cases": total_cases,
        "total_passed": total_passed,
        "overall_pass_pct": round(100.0 * total_passed / max(1, total_cases), 2),
        "mean_us": round(sum(all_lat_us) / max(1, len(all_lat_us)), 2),
        "p99_us": round(all_lat_us[int(0.99 * (len(all_lat_us) - 1))], 2) if all_lat_us else 0.0,
        "categories": categories,
    }


def render_guardrail_fuzz_svg(rep: dict[str, Any]) -> str:
    cats = rep["categories"]
    w, h = 970, 124 + len(cats) * 44
    pl, pw = 310.0, 440.0
    y_top, y_bot = 74.0, float(h - 36)
    parts = [
        _grid_x(pl, pw, y_top, y_bot, [(0.0, "0%"), (0.5, "50%"), (1.0, "100%")]),
    ]
    for i, c in enumerate(cats):
        y = y_top + 10 + i * 44
        pct = float(c["pass_pct"])
        bw = max(6.0, (pct / 100.0) * pw)
        fill = "url(#qwenEmerald)" if c["category"] == "benign_controls" else "url(#qwenViolet)"
        parts.append(
            f'  <text x="{pl - 12:.1f}" y="{y + 16:.1f}" text-anchor="end" font-size="11" font-weight="600" fill="#0f172a">{html.escape(c["label"])}</text>'
            f'<rect x="{pl:.1f}" y="{y + 2:.1f}" width="{bw:.1f}" height="20" rx="4" fill="{fill}"/>'
            f'<text x="{pl + bw + 8:.1f}" y="{y + 16:.1f}" font-size="10.5" font-weight="700" fill="#0f172a">{c["passed"]}/{c["total"]} ({pct:.1f}%) · {c["mean_us"]:.1f} µs</text>'
        )
    return qwen_svg_wrap(
        w,
        h,
        f'Romanian PII Guardrail Adversarial Fuzz & SSE Stress Suite ({rep["total_passed"]}/{rep["total_cases"]} PASS)',
        f'Zero-width Unicode evasion · ANAF CUI mod-11 & ONRC · 1-7 byte SSE splits · Benign 0 FP · Mean {rep["mean_us"]:.1f} µs / p99 {rep["p99_us"]:.1f} µs',
        "\n".join(parts),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 1,000-case adversarial fuzz benchmark for Romanian PII guardrail")
    ap.add_argument("--cases-per-category", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "rai_eval_sec" / "guardrail")
    args = ap.parse_args()
    rep = run_fuzz_benchmark(cases_per_category=args.cases_per_category)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "guardrail_fuzz_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "guardrail_fuzz_chart.svg").write_text(render_guardrail_fuzz_svg(rep), encoding="utf-8")
    lines = [
        "# Romanian PII Guardrail — 1,000-Case Adversarial Fuzz & SSE Stream Stress Report",
        "",
        f"> **Result:** **`{rep['total_passed']}/{rep['total_cases']}` (`{rep['overall_pass_pct']:.2f}%`) PASS** · Mean CPU overhead **`{rep['mean_us']:.1f} µs`** (`p99 = {rep['p99_us']:.1f} µs`). Covers core Romanian PII, zero-width Unicode obfuscation evasion (`U+200B..U+FEFF`), ANAF modulo-11 CUI/CIF & ONRC codes, random 1–7 byte SSE stream chunk splits, and benign Romanian legal/financial controls.",
        "",
        "![Romanian PII Guardrail Adversarial Fuzz Suite](guardrail_fuzz_chart.svg)",
        "",
        "| Fuzz Category | Passed / Total | Pass Rate | Mean Latency (`µs`) | p99 Latency (`µs`) |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in rep["categories"]:
        lines.append(
            f"| **{c['label']}** (`{c['category']}`) | `{c['passed']}/{c['total']}` | **{c['pass_pct']:.2f}%** | {c['mean_us']:.1f} µs | {c['p99_us']:.1f} µs |"
        )
    lines.append("")
    (args.out_dir / "GUARDRAIL_FUZZ_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"GUARDRAIL_FUZZ_DONE: {rep['total_passed']}/{rep['total_cases']} ({rep['overall_pass_pct']:.2f}%) | mean={rep['mean_us']}us p99={rep['p99_us']}us")


if __name__ == "__main__":
    main()
