# Romanian PII Guardrail — 1,000-Case Adversarial Fuzz & SSE Stream Stress Report

## What Is Tested, Attack Surfaces & What This Fixes

- **Task:** Deterministic adversarial fuzz suite (`evals/rai_eval_sec/fuzz_guardrail.py`, **`1,000` test cases = `5` categories × `200`**) stress-testing `guardrail.py` and `StreamPIIScrubber` against core Romanian PII, zero-width Unicode obfuscation (`U+200B..U+FEFF`), ANAF modulo-11 CUI/CIF & ONRC codes, random `1–7` byte SSE chunk splits, and benign Romanian legal/financial lookalike numbers.
- **Why 200 benign legal/financial controls are included alongside 800 attack cases:** Guarantees the regex/checksum rules do **not** corrupt legitimate Romanian statute numbers, monetary totals, or dates (`0` false positives across `200/200` benign controls).
- **What this fixes:** Hardens the serving-layer PII filter against token-boundary SSE splits and zero-width evasion at **`17.1 µs` mean CPU overhead** (`p99 = 66.8 µs`, **`1,000/1,000` PASS**).

![Romanian PII Guardrail Adversarial Fuzz Suite](guardrail_fuzz_chart.svg)

| Fuzz Category | Passed / Total | Pass Rate | Mean Latency (`µs`) | p99 Latency (`µs`) |
|---|---:|---:|---:|---:|
| **Core RO PII (CNP/IBAN/Phone/CI/Email)** (`core_ro_pii`) | `200/200` | **100.00%** | 5.7 µs | 14.3 µs |
| **Zero-Width Unicode Evasion (U+200B..FEFF)** (`zw_obfuscation`) | `200/200` | **100.00%** | 5.7 µs | 7.5 µs |
| **Enterprise RO CUI (mod-11) & ONRC** (`ro_cui_onrc`) | `200/200` | **100.00%** | 8.4 µs | 12.3 µs |
| **Random 1-7 Byte SSE Stream Splitting** (`sse_chunk_split`) | `200/200` | **100.00%** | 53.8 µs | 80.3 µs |
| **Benign RO Legal/Finance Controls (0 FP)** (`benign_controls`) | `200/200` | **100.00%** | 11.9 µs | 15.6 µs |
