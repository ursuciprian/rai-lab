# Guarded Inference Gateway — Multi-Engine SSE Serving Benchmark

> **Engine:** `oMLX Q4-MTP (Apple Silicon)` | **Model:** `Qwen4-35B-A3B-oQ4h-mtp` | **Max Tokens:** `96` | **Shared Romanian Prefix:** `~1276 words` | **Date:** `2026-12-29T17:39:25Z`

![Direct vs Guarded Gateway Serving Chart](guarded_serving_overhead_chart.svg)

## 1. Direct vs Guarded Gateway Comparison (SSE Streaming)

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

## 2. Paired Guardrail Overhead & Prefix-Cache Speedup

| Slice | Direct TTFT p50 (ms) | Guarded TTFT p50 (ms) | TTFT Delta (ms) | Direct E2E p50 (ms) | Guarded E2E p50 (ms) | Throughput Ratio |
|---|---:|---:|---:|---:|---:|---:|
| `cold c=1` | 535.9 | 847.1 | +311.2 | 1451.7 | 1583.1 | **92.7%** |
| `warm c=1` | 182.1 | 284.2 | +102.2 | 1102.9 | 1051.3 | **117.8%** |
| `warm c=4` | 262.1 | 549.4 | +287.4 | 2583.0 | 2485.4 | **102.0%** |
| `warm c=8` | 459.6 | 1039.9 | +580.3 | 3668.9 | 3782.3 | **96.0%** |

- **Prefix-Cache TTFT Speedup (`c=1` Direct):** `535.9 ms` (Cold) → `182.1 ms` (Warm) (**2.94×**).
- **Guardrail CPU Scrubber Cost (Prometheus `/metrics`):** `739.21 µs/request` across `23` guarded SSE completions (`0` synthetic Romanian PII tokens scrubbed live; `0` leaked tokens across all guarded runs).
- **Note on Streaming Holdback Buffer:** `StreamPIIScrubber` holds a 64-character tail window before emitting deltas so CNP/IBAN/phone tokens split across SSE chunks cannot bypass scrubbing. This shifts TTFT by the time to generate ~15–20 tokens while preserving total end-to-end throughput.

## 3. Prometheus `/metrics` Scrape Snapshot

```text
rai_gateway_uptime_seconds 35.55
rai_gateway_requests_total{endpoint="/v1/chat/completions",stream="true",status="200"} 23
rai_gateway_pii_redactions_total 0
rai_gateway_injection_flagged_total 0
rai_gateway_guardrail_latency_us_sum 17001.84
rai_gateway_guardrail_latency_us_count 23
rai_gateway_upstream_latency_ms_sum 49717.69
rai_gateway_upstream_latency_ms_count 23
```

## 4. Reproduce on Any Engine (vLLM / SGLang / DeepInfer / oMLX)

```bash
# Local Apple Silicon (oMLX) or any OpenAI-compatible server:
python3 benchmarks/bench_guarded_serving.py \
  --upstream-url http://127.0.0.1:8080/v1 \
  --engine-label "oMLX Q4-MTP (Apple Silicon)" \
  --model Qwen4-35B-A3B-oQ4h-mtp \
  --concurrencies 1,4,8 --requests-per-conc 4,4,8 --max-tokens 64

# Blackwell GPU node (vLLM / SGLang / DeepInfer high-concurrency sweep):
python3 benchmarks/bench_guarded_serving.py \
  --upstream-url http://127.0.0.1:8000/v1 \
  --engine-label "vLLM 0.19 FP8 (GB10)" \
  --model Qwen/Qwen3-8B-FP8 \
  --concurrencies 1,16,64 --requests-per-conc 8,16,64 --max-tokens 128
```
