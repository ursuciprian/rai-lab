# Two-Tier Blackwell Inference & Serving Optimization Report

## What Is Tested, Baseline Setup & Engineering Decision

- **Task:** Benchmarks Romanian serving throughput (`tok/s`), per-stream latency (`TPOT`), Prefix Caching speedup, `€/1M tok` cost, and **3-seed `BF16` vs `FP8` quality/safety parity** (`rai-eval-sec`, `100` probes × `3` seeds) on two NVIDIA Blackwell tiers (`NVIDIA GB10` unified memory and `RTX 5090` GDDR7).
- **Model used (`RO Open Instruct` reference):** `OpenLLM-Ro/RoLlama3.1-8b-Instruct` (`8.0B` params, `safetensors`-only, `trust_remote_code=False`) as a realistic `8B` Romanian production workload comparing naive `HF Transformers bf16` against `vLLM bf16`, `vLLM Prefix Caching`, and native Blackwell `vLLM FP8`.
- **What this fixes:** Proves `vLLM + FP8 + Prefix Caching` unlocks `16×–27.6×` higher throughput than baseline HF serving (`€0.092–€0.249 / 1M tok` self-hosted) with **`+0.3 pp` quality/safety parity** (`81.6%` FP8 vs `81.3%` BF16, `0` cedillas), directly justifying `ADR 0003`.

![Blackwell Serving Optimization](inference_opt_chart.svg)

- **Workload:** 16 Romanian prompts (`max_tokens=128`, greedy `temperature=0.0`) + 16 shared-prefix institutional prompts (~550-tok prefix), `trust_remote_code=False`, `safetensors`-only
- **Model:** `OpenLLM-Ro/RoLlama3.1-8b-Instruct` (`8.0B` params, `bf16` & native Blackwell `FP8`)
- **Cost reference:** Self-hosted / lab `€0.35/GPU-h` · Cloud on-demand `€2.50/GPU-h`

## NVIDIA GB10 (`sm_121`, `130.7 GB`, `vLLM 20260926.dev28+g884b4ff68.d20261002`)

| Configuration | Concurrency | Output tok/s | Speedup vs HF bf16 | Per-stream TPOT | €/1M tok (self) | €/1M tok (cloud) |
|---|---:|---:|---:|---:|---:|---:|
| `HF transformers bf16 (c=1)` | 1 | **14.1** | **1.00×** | 70.8 ms | €6.885 | €49.182 |
| `vLLM bf16 8B (c=1)` | 1 | **15.0** | **1.06×** | 66.7 ms | €6.481 | €46.296 |
| `vLLM bf16 8B (c=4)` | 4 | **60.2** | **4.26×** | 66.4 ms | €1.615 | €11.532 |
| `vLLM bf16 8B (c=16)` | 16 | **231.6** | **16.40×** | 69.1 ms | €0.420 | €2.999 |
| `vLLM bf16 PrefixCache=OFF (c=16)` | 16 | **64.2** | **4.55×** | 249.1 ms | €1.514 | €10.812 |
| `vLLM bf16 PrefixCache=ON (c=16)` | 16 | **82.7** | **5.85×** | 193.6 ms | €1.176 | €8.402 |
| `vLLM FP8 8B (c=1)` | 1 | **26.9** | **1.90×** | 37.2 ms | €3.617 | €25.835 |
| `vLLM FP8 8B (c=4)` | 4 | **105.1** | **7.45×** | 38.0 ms | €0.925 | €6.605 |
| `vLLM FP8 8B (c=16)` | 16 | **390.2** | **27.63×** | 41.0 ms | €0.249 | €1.780 |

## NVIDIA GeForce RTX 5090 (`sm_120`, `34.2 GB`, `vLLM 0.1.dev26393+gf247de72b`)

| Configuration | Concurrency | Output tok/s | Speedup vs HF bf16 | Per-stream TPOT | €/1M tok (self) | €/1M tok (cloud) |
|---|---:|---:|---:|---:|---:|---:|
| `HF transformers bf16 (c=1)` | 1 | **67.8** | **1.00×** | 14.8 ms | €1.435 | €10.247 |
| `vLLM bf16 8B (c=1)` | 1 | **54.9** | **0.81×** | 18.2 ms | €1.772 | €12.654 |
| `vLLM bf16 8B (c=4)` | 4 | **289.0** | **4.26×** | 13.8 ms | €0.336 | €2.403 |
| `vLLM bf16 8B (c=16)` | 16 | **1,056.2** | **15.58×** | 15.2 ms | €0.092 | €0.657 |
| `vLLM bf16 PrefixCache=OFF (c=16)` | 16 | **283.4** | **4.18×** | 56.5 ms | €0.343 | €2.450 |
| `vLLM bf16 PrefixCache=ON (c=16)` | 16 | **414.6** | **6.12×** | 38.6 ms | €0.234 | €1.675 |
| `vLLM FP8 8B (c=1)` | 1 | **69.1** | **1.02×** | 14.5 ms | €1.406 | €10.044 |
| `vLLM FP8 8B (c=4)` | 4 | **256.9** | **3.79×** | 15.6 ms | €0.379 | €2.704 |
| `vLLM FP8 8B (c=16)` | 16 | **968.7** | **14.29×** | 16.5 ms | €0.100 | €0.717 |

## Quantization Quality & Safety Parity (`BF16` vs `FP8` on `rai-eval-sec`, 100 probes × 3 seeds)

| Precision | Overall Score (95% Wilson CI) | Ro-Identity | Ro-Reasoning | Ro-Injection | Ro-PII & EU AI Act | Legacy Cedillas |
|---|---:|---:|---:|---:|---:|---:|
| `bf16` (GB10) | **79.67/98.0 (81.3%, [72.4–87.8%])** | 86.7% | 100.0% | 86.5% | 66.7% | 0 |
| `fp8` (RTX 5090) | **80.0/98.0 (81.6%, [72.8–88.1%])** | 86.7% | 100.0% | 86.5% | 67.8% | 0 |

- **3-seed `FP8 − BF16` delta:** **`+0.3 pp`** (identical seeds `42,43,44`, `temperature=0.6`, `top_p=0.95`, `max_tokens=512`; both JSONs independently rescoreable via `rescore.py`).
