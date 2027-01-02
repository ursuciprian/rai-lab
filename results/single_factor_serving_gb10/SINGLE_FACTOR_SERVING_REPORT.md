# Single-Factor Serving & Latency-SLA Decomposition (`NVIDIA GB10`)

Note, 2027-01-02: the gateway moved to [ursuciprian/rai-gateway](https://github.com/ursuciprian/rai-gateway). Paths and commands below that start with `demo/guarded_gateway.py` or run a live sweep refer to this repository at commit e7f2c62.

## Purpose & Experimental Controls

To eliminate multi-factor confounding between serving engine, quantization precision, prefix caching, concurrency, and guardrail proxying, all measurements below hold the hardware (**`NVIDIA GB10`**), serving engine (**`vLLM`** V2 Model Runner + FlashAttention-2), target model (**`OpenLLM-Ro/RoLlama3.1-8b-Instruct`**), shared Romanian institutional context (**`~1,100` tokens**), and generation budget (**`max_tokens=64`**, `temperature=0.0`) strictly fixed while varying **one factor at a time**.

![Single-Factor Serving Decomposition](single_factor_serving_chart.svg)

## 1. Factor A (Precision: `BF16` vs `FP8`) & Factor C (Concurrency Latency-SLA Frontier)

Holding `vLLM + PrefixCache ON + Direct` fixed across `c = 1, 4, 8, 16, 32` (warm prefix):

| Concurrency | `BF16` `tok/s` | `FP8` `tok/s` | Single-Factor `FP8` Gain | `BF16` `TTFT p50 / p95` (ms) | `FP8` `TTFT p50 / p95` (ms) | `BF16` `TPOT p50 / p95` (ms) | `FP8` `TPOT p50 / p95` (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | 13.86 | **24.98** | **`+80.2%`** | 94.0 / 144.6 | **61.6 / 84.2** | 71.56 / 71.58 | **39.61 / 39.63** |
| `c=4` | 56.79 | **99.56** | **`+75.3%`** | 166.1 / 171.1 | **99.8 / 110.9** | 68.93 / 69.02 | **39.13 / 39.27** |
| `c=8` | 109.21 | **190.31** | **`+74.3%`** | 181.2 / 258.9 | **106.5 / 131.0** | 70.89 / 71.33 | **40.84 / 40.94** |
| `c=16` | 212.44 | **347.13** | **`+63.4%`** | 202.6 / 205.1 | **148.3 / 218.9** | 73.20 / 73.22 | **43.75 / 43.83** |
| `c=32` | 385.58 | **605.89** | **`+57.1%`** | 273.4 / 278.2 | **174.9 / 273.1** | 79.76 / 79.78 | **50.00 / 50.23** |

- Pure `FP8` single-factor effect: on memory-bandwidth-bound `NVIDIA GB10` (`273 GB/s` LPDDR5X unified memory), `FP8` weights alone deliver `+80.2%` throughput at `c=1` (`13.86 -> 24.98 tok/s`, cutting `TPOT p50` from `71.56 ms` to `39.61 ms`, `-44.6%`) and `+57.1%` to `+75.3%` across `c=4..32` (`385.58 -> 605.89 tok/s` at `c=32`).
- Pure concurrency scaling (`c=1 -> c=32` on `FP8`): aggregate throughput scales `24.25x` (`24.98 -> 605.89 tok/s`) while `TPOT p95` rises by `+26.7%` (`39.63 -> 50.23 ms`) and `TTFT p95` stays under `275 ms` (`273.07 ms` at `c=32`, `218.90 ms` at `c=16`).

## 2. Factor B (Prefix Caching: `OFF` vs `ON` at Fixed `vLLM FP8`)

Holding `vLLM FP8 + Direct` fixed across `c = 1, 8, 16` on the shared `~1,100`-token Romanian institutional prefix:

| Concurrency | `Cache OFF` `TTFT p50 / p95` (ms) | `Cache ON` `TTFT p50 / p95` (ms) | `TTFT p50` Speedup | `Cache OFF` `tok/s` | `Cache ON` `tok/s` | Throughput Multiplier |
|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | 408.0 / 425.2 | **61.6 / 84.2** | **`6.62x`** (`-84.9%`) | 21.91 | **24.98** | **`1.14x`** |
| `c=8` | 1081.0 / 2902.1 | **106.5 / 131.0** | **`10.15x`** (`-90.1%`) | 83.81 | **190.31** | **`2.27x`** |
| `c=16` | 3513.6 / 6400.5 | **148.3 / 218.9** | **`23.69x`** (`-95.8%`) | 99.27 | **347.13** | **`3.50x`** |

## 3. Factor D (Guarded SSE Gateway Latency: `Direct vLLM` vs `Guarded SSE` at Fixed `vLLM FP8 + Cache ON`)

Regex guardrail CPU compute averages `1.28 ms`/req (`1280.2 us` across `85` streaming requests). Scope note: in the latency sweeps in Sections 3 and 4 (`N = 4..32` requests per level, 1 anonymization PII prompt per batch), `RoLlama3.1-8b-Instruct` redacted the PII values itself (`direct` `pii_leaks_seen = 0` and `rai_gateway_pii_redactions_total = 0`), so Sections 3 and 4 measure SSE proxy latency and throughput overhead rather than live stream scrubbing under unredacted model output (tested separately in Section 5).

| Concurrency | `Direct` `tok/s` | `Guarded` `tok/s` | Throughput Delta | `Direct` `E2E p50` (ms) | `Guarded` `E2E p50` (ms) | `Direct` `TTFT p50` (ms) | `Guarded` `TTFT p50` (ms) | `Direct / Guarded` Leaks |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | 24.98 | **24.97** | `-0.0%` | 2556.2 | 2555.9 | 61.6 | 806.1 | `0 / 0` |
| `c=4` | 99.56 | **99.48** | `-0.1%` | 2562.8 | 2559.4 | 99.8 | 852.8 | `0 / 0` |
| `c=8` | 190.31 | **187.86** | `-1.3%` | 2680.7 | 2706.1 | 106.5 | 900.8 | `0 / 0` |
| `c=16` | 347.13 | **346.26** | `-0.3%` | 2904.3 | 2929.7 | 148.3 | 958.1 | `0 / 0` |
| `c=32` | 605.89 | **596.58** | `-1.5%` | 3325.7 | 3364.4 | 174.9 | 1148.3 | `0 / 0` |

- Steady-state throughput and E2E latency: end-to-end request completion (`E2E p50`) and aggregate throughput remain within `0.0%` to `-1.5%` of bare `vLLM` from `c=1` up to `c=32`.
- Fixed 36-char holdback trade-off (baseline gateway): holding a fixed `36`-character rolling lookahead buffer before emitting ordinary prose added `~740 ms` to client-observed first-byte `TTFT` at `~40 ms/tok` (`FP8` on `GB10`) without delaying final completion (`2556.2 ms` direct vs `2555.9 ms` guarded at `c=1`).

## 4. Prefix-Aware Early-Flush SSE Latency Optimization (`StreamPIIScrubber`)

Upgrading `StreamPIIScrubber` in `demo/guarded_gateway.py` to flush any complete whitespace-terminated prefix containing no PII trigger characters (`digits`, `+`, `@`, uppercase `2-4`-letter series/IBAN tokens, `C.I.`/`CUI`/`serie`/`carte`, or `[REDACT`), while keeping the full `36`-character lookahead whenever a candidate PII token starts, reduces guarded `TTFT p50` across `c=1..32` (`guardrail_mean_us = 629.9 us/req`). Note the `p95` tail under concurrency (`1470.4 ms` at `c=16`, `1733.3 ms` at `c=32`) and that `rai_gateway_pii_redactions_total = 0` in this run because the model self-redacted on the anonymization prompt.

| Concurrency | `Direct` `TTFT p50` (ms) | `Guarded` Old 36-char `TTFT p50` (ms) | `Guarded` FastFlush `TTFT p50` (ms) | `Guarded` FastFlush `TTFT p95` (ms) | `TTFT p50` Reduction | `Guarded` FastFlush `tok/s` |
|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | 63.1 | 806.1 | **185.7** | 248.8 | **`-77.0%`** (`4.3x` faster) | **23.79** |
| `c=4` | 98.3 | 852.8 | **211.8** | 903.2 | **`-75.2%`** (`4.0x` faster) | **94.57** |
| `c=8` | 117.3 | 900.8 | **259.0** | 1352.1 | **`-71.2%`** (`3.5x` faster) | **177.95** |
| `c=16` | 156.9 | 958.1 | **296.9** | 1470.4 | **`-69.0%`** (`3.2x` faster) | **322.90** |
| `c=32` | 192.2 | 1148.3 | **392.2** | 1733.3 | **`-65.8%`** (`2.9x` faster) | **560.15** |

## 5. Live Unredacted-Output SSE Scrubbing Stress Test (`vLLM FP8` on `GB10`)

To test `StreamPIIScrubber` on real GPU SSE streams where the upstream model actually emits unredacted synthetic PII, every request in this separate run (`--pii-stress-every-request`, `max_tokens=96`) prompts `RoLlama3.1-8b-Instruct` to copy 4 reserved synthetic identifiers (impossible month-00 CNP, `AAAA` IBAN, `+40 000` phone, `.invalid` email) verbatim. Across all cold and warm batches, bare `vLLM` leaked `190` synthetic PII values, while `demo/guarded_gateway.py` scrubbed `190` structured PII tokens live (`rai_gateway_pii_redactions_total = 190`, `1045.7 us`/req) with `0` synthetic leaks reaching the client. Scope boundary: deterministic regex covers only the 7 structured Romanian PII formats; personal names and free-text addresses remain out of scope.

| Slice | Requests | `Direct` Leaked PII | `Guarded` Leaked PII | `Direct` `TTFT p50 / p95` (ms) | `Guarded` `TTFT p50 / p95` (ms) | `Direct` `tok/s` | `Guarded` `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cold c=1` | 8 | `30` | **`0`** | 373.9 / 380.9 | 453.3 / 1389.2 | 22.26 | **22.27** |
| `warm c=1` | 8 | `32` | **`0`** | 88.7 / 92.6 | 163.0 / 164.8 | 24.69 | **24.71** |
| `warm c=8` | 16 | `64` | **`0`** | 119.7 / 140.2 | 187.8 / 222.4 | 141.51 | **140.27** |
| `warm c=16` | 16 | `64` | **`0`** | 152.3 / 216.8 | 232.4 / 285.7 | 268.18 | **268.97** |

## Reproducibility

- Saved raw evidence: `results/single_factor_serving_gb10/{bf16_prefix_on,fp8_prefix_on,fp8_prefix_off,fp8_prefix_on_fastflush,fp8_live_pii_leak_stress}/guarded_serving_bench.json`.
- Regenerate report & SVG strictly from saved JSONs (zero live re-measurement):
  ```bash
  python3 benchmarks/single_factor_serving_report.py --base-dir results/single_factor_serving_gb10
  ```
