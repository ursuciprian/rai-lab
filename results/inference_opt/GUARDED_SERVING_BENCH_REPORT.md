# Guarded Inference Gateway — Multi-Engine SSE Serving Benchmark

Note, 2027-01-02: the gateway moved to [ursuciprian/rai-gateway](https://github.com/ursuciprian/rai-gateway). Paths and commands below that start with `demo/guarded_gateway.py` or run a live sweep refer to this repository at commit e7f2c62.

## What Is Tested, Engines & Models Included, and What This Fixes

- **Task:** Benchmarks end-to-end OpenAI SSE streaming (**Direct upstream** vs **through `demo/guarded_gateway.py`**) under a shared `~1,276`-word Romanian institutional system prompt (Cold vs Warm Prefix Cache) across concurrency `c = 1 → 64`, while injecting live synthetic Romanian PII probes to verify zero SSE leakage.
- **Engines & models tested:**
  1. **`NVIDIA GB10 vLLM FP8 + PrefixCache`** serving `OpenLLM-Ro/RoLlama3.1-8b-Instruct` (`c=1, 16, 64`) — target Blackwell quantized production serving path.
  2. **`NVIDIA GB10 vLLM BF16 + PrefixCache`** serving `OpenLLM-Ro/RoLlama3.1-8b-Instruct` (`c=1, 16, 64`) — full-precision Blackwell baseline.
  3. **`Apple Silicon oMLX Q4-MTP`** serving `Qwen4-35B-A3B-oQ4h-mtp` (`c=1, 4, 8`) — local developer/consumer workstation reference.
- **Why Guarded TTFT is higher than Direct TTFT while E2E latency and `tok/s` are identical (`99.1%–101.2%`):** `StreamPIIScrubber` intentionally holds a rolling 64-character lookahead buffer before flushing the first SSE token so a 13-digit CNP or 24-char IBAN split across token boundaries can never leak. That adds only the time to generate the first ~12 tokens once per response (`0 ms` incremental delay afterward), so total E2E latency and peak `c=64` throughput (`601.4` vs `607.0 tok/s`) stay unchanged.
- **What this fixes:** Caught and fixed a real Linux high-concurrency failure mode (`ThreadingHTTPServer` default `request_queue_size = 5` caused `ConnectionResetError` bursts at `c=64`; raised to `request_queue_size = 256` in `demo/guarded_gateway.py`), and measured `vLLM FP8` (`RoLlama3.1-8b`) at `601.4 tok/s` vs `BF16` (`RoMistral-7b`) at `255.2 tok/s` at `c=64`, with `6.52×` Prefix-Cache TTFT speedup and **`0` structured synthetic PII leaks on single-choice (`n=1`) plain-text SSE responses** (names/addresses and `n > 1` / tool-call shapes were not exercised in this benchmark).

![Multi-Engine Direct vs Guarded Gateway Serving Chart](guarded_serving_overhead_chart.svg)

## 1. Cross-Engine Summary (Prefix-Cache Speedup & Peak Concurrency Retention)

| Engine & Precision | Model | Cold `c=1` Direct TTFT | Warm `c=1` Direct TTFT (Speedup) | Peak Conc | Direct Peak (`tok/s` / E2E p50) | Guarded Peak (`tok/s` / E2E p50) | Retention | Guarded PII Leaks |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `vLLM FP8+PrefixCache (NVIDIA GB10)` | `OpenLLM-Ro/RoLlama3.1-8b-Instruct` | 400.8 ms | **61.5 ms** (**6.52×**) | `c=64` | 607.0 tok/s (3321 ms) | **601.4 tok/s** (3350 ms) | **99.1%** | **0** |
| `vLLM BF16+PrefixCache (NVIDIA GB10)` | `OpenLLM-Ro/RoMistral-7b-Instruct-DPO-2024-10-09` | 755.0 ms | **90.3 ms** (**8.36×**) | `c=64` | 252.1 tok/s (8049 ms) | **255.2 tok/s** (8000 ms) | **101.2%** | **0** |
| `oMLX Q4-MTP (Apple Silicon)` | `Qwen4-35B-A3B-oQ4h-mtp` | 535.9 ms | **182.1 ms** (**2.94×**) | `c=8` | 190.3 tok/s (3669 ms) | **182.7 tok/s** (3782 ms) | **96.0%** | **0** |

## 2. Per-Concurrency Breakdown — `vLLM FP8+PrefixCache (NVIDIA GB10)` (`OpenLLM-Ro/RoLlama3.1-8b-Instruct`)

- **Max tokens:** `64` · **Guardrail CPU mean:** `1144.53 µs/req` · **Redactions scrubbed live:** `0` · **Timestamp:** `2026-12-29T18:33:39Z`

| Prefix | Concurrency | Mode | Requests | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | E2E p50 (ms) | Agg Throughput (tok/s) | SSE PII Leaks |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `cold` | `c=1` | `direct` | 4 | 400.8 | 427.2 | 39.59 | 2896.5 | **22.1** | **0** |
| `cold` | `c=1` | `guarded` | 4 | 1186.2 | 1538.8 | 27.37 | 2905.8 | **22.0** | **0** |
| `warm` | `c=1` | `direct` | 4 | 61.5 | 83.3 | 39.60 | 2556.1 | **25.0** | **0** |
| `warm` | `c=1` | `guarded` | 4 | 801.6 | 1182.5 | 27.98 | 2551.2 | **25.0** | **0** |
| `warm` | `c=16` | `direct` | 16 | 213.0 | 215.7 | 43.09 | 2927.6 | **348.5** | **0** |
| `warm` | `c=16` | `guarded` | 16 | 942.9 | 1397.7 | 30.66 | 2861.0 | **352.8** | **0** |
| `warm` | `c=64` | `direct` | 32 | 178.9 | 277.4 | 49.88 | 3321.1 | **607.0** | **0** |
| `warm` | `c=64` | `guarded` | 32 | 1144.7 | 1635.3 | 34.68 | 3349.9 | **601.4** | **0** |

## 3. Per-Concurrency Breakdown — `vLLM BF16+PrefixCache (NVIDIA GB10)` (`OpenLLM-Ro/RoMistral-7b-Instruct-DPO-2024-10-09`)

- **Max tokens:** `64` · **Guardrail CPU mean:** `1237.83 µs/req` · **Redactions scrubbed live:** `0` · **Timestamp:** `2026-12-29T18:29:24Z`

| Prefix | Concurrency | Mode | Requests | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | E2E p50 (ms) | Agg Throughput (tok/s) | SSE PII Leaks |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `cold` | `c=1` | `direct` | 4 | 755.0 | 780.5 | 67.72 | 5021.6 | **12.7** | **0** |
| `cold` | `c=1` | `guarded` | 4 | 1961.7 | 2089.8 | 49.00 | 5030.7 | **12.7** | **0** |
| `warm` | `c=1` | `direct` | 4 | 90.3 | 104.3 | 67.67 | 4352.7 | **14.7** | **0** |
| `warm` | `c=1` | `guarded` | 4 | 1268.4 | 1428.1 | 48.92 | 4350.9 | **14.7** | **0** |
| `warm` | `c=16` | `direct` | 16 | 238.2 | 241.0 | 92.63 | 6074.0 | **168.4** | **0** |
| `warm` | `c=16` | `guarded` | 16 | 1803.0 | 2123.9 | 66.80 | 6026.4 | **167.8** | **0** |
| `warm` | `c=64` | `direct` | 32 | 348.2 | 433.7 | 122.23 | 8048.7 | **252.1** | **0** |
| `warm` | `c=64` | `guarded` | 32 | 2391.9 | 2750.3 | 88.34 | 7999.6 | **255.2** | **0** |

## 4. Per-Concurrency Breakdown — `oMLX Q4-MTP (Apple Silicon)` (`Qwen4-35B-A3B-oQ4h-mtp`)

- **Max tokens:** `96` · **Guardrail CPU mean:** `739.21 µs/req` · **Redactions scrubbed live:** `0` · **Timestamp:** `2026-12-29T17:39:25Z`

| Prefix | Concurrency | Mode | Requests | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | E2E p50 (ms) | Agg Throughput (tok/s) | SSE PII Leaks |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `cold` | `c=1` | `direct` | 4 | 535.9 | 554.8 | 9.64 | 1451.7 | **67.2** | **0** |
| `cold` | `c=1` | `guarded` | 4 | 847.1 | 1002.6 | 7.25 | 1583.1 | **62.3** | **0** |
| `warm` | `c=1` | `direct` | 4 | 182.1 | 581.8 | 9.77 | 1102.9 | **80.5** | **0** |
| `warm` | `c=1` | `guarded` | 4 | 284.2 | 285.7 | 8.10 | 1051.3 | **94.8** | **0** |
| `warm` | `c=4` | `direct` | 4 | 262.1 | 339.7 | 24.43 | 2583.0 | **139.7** | **0** |
| `warm` | `c=4` | `guarded` | 4 | 549.4 | 648.8 | 21.09 | 2485.4 | **142.5** | **0** |
| `warm` | `c=8` | `direct` | 8 | 459.6 | 745.7 | 35.66 | 3668.9 | **190.3** | **0** |
| `warm` | `c=8` | `guarded` | 8 | 1039.9 | 1219.8 | 28.87 | 3782.3 | **182.7** | **0** |

## Reproduce

The live sweep needs the gateway and is maintained in [ursuciprian/rai-gateway](https://github.com/ursuciprian/rai-gateway) as `benchmarks/bench_guarded_serving.py`. The saved JSON files can still be aggregated here:

```bash
# Re-aggregate all saved engine JSONs into this report & chart:
python3 benchmarks/bench_guarded_serving.py --aggregate --out-dir results/inference_opt
```
