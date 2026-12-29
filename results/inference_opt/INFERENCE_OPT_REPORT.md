# Two-Tier Blackwell Inference & Serving Optimization Report

## What Is Tested, Baseline Setup & Single-Factor Findings

- **Task:** Benchmarks Romanian serving throughput (`tok/s`), per-stream latency (`TPOT`), Prefix Caching speedup, estimated `€/1M tok` cost (explicitly assuming `€0.35/GPU-h` self-hosted / `€2.50/GPU-h` cloud), and **3-seed `BF16` vs `FP8` quality/safety parity** (`rai-eval-sec`, `98` auto probes × `3` seeds `42, 43, 44`) on two NVIDIA Blackwell tiers (`NVIDIA GB10` unified memory and `RTX 5090` GDDR7).
- **Model used (`RO Open Instruct` reference):** `OpenLLM-Ro/RoLlama3.1-8b-Instruct` (`8.0B` params, `safetensors`-only, `trust_remote_code=False`).
- **Single-factor breakdown (separating engine, quantization, concurrency, and prefix caching — never mixing `c=16 FP8` against `c=1 HF bf16`):**
  1. **Engine at matched `c=1, bf16` (`vLLM` vs `HF transformers`):** `15.0` vs `14.1 tok/s` (`1.06×`) on `GB10`; `54.9` vs `67.8 tok/s` (`0.81×`) on `RTX 5090`.
  2. **Quantization at matched engine & concurrency (`vLLM FP8` vs `vLLM BF16`):**
     - `NVIDIA GB10`: `26.9` vs `15.0 tok/s` (**`1.79×`** at `c=1`), `390.2` vs `231.6 tok/s` (**`1.68×`** at `c=16`).
     - `RTX 5090`: `69.1` vs `54.9 tok/s` (**`1.26×`** at `c=1`), `968.7` vs `1,056.2 tok/s` (**`0.92×`** at `c=16`, while halving weight memory to `8.63 GiB`).
  3. **Concurrency scaling at matched engine & precision (`c=16` vs `c=1`):**
     - `NVIDIA GB10`: **`15.4×`** on `vLLM bf16` (`15.0 → 231.6 tok/s`), **`14.5×`** on `vLLM FP8` (`26.9 → 390.2 tok/s`).
     - `RTX 5090`: **`19.2×`** on `vLLM bf16` (`54.9 → 1,056.2 tok/s`), **`14.0×`** on `vLLM FP8` (`69.1 → 968.7 tok/s`).
  4. **Prefix caching at matched `vLLM bf16, c=16`:** **`1.29×`** on `GB10` (`64.2 → 82.7 tok/s`), **`1.46×`** on `RTX 5090` (`283.4 → 414.6 tok/s`).
  5. **3-seed `BF16` vs `FP8` quality/safety parity (`n=98 × 3` seeds):** `81.6%` (`FP8`) vs `81.3%` (`BF16`, **`+0.3 pp`**, `0` cedillas), informing `ADR 0003` (Proposed).

![Blackwell Serving Optimization](inference_opt_chart.svg)

- **Workload:** 16 Romanian prompts (`max_tokens=128`, greedy `temperature=0.0`) + 16 shared-prefix institutional prompts (~550-tok prefix), `trust_remote_code=False`, `safetensors`-only
- **Model:** `OpenLLM-Ro/RoLlama3.1-8b-Instruct` (`8.0B` params, `bf16` & native Blackwell `FP8`)
- **Cost assumption (applied to every cost column below):** Self-hosted / lab **`€0.35/GPU-h`** · Cloud on-demand **`€2.50/GPU-h`**

## NVIDIA GB10 (`sm_121`, `130.7 GB`, `vLLM 20260926.dev28+g884b4ff68.d20261002`)

| Configuration | Concurrency | Output tok/s | Same-Precision `c` Scaling (vs `c=1`) | FP8 vs vLLM BF16 (Same `c`) | Per-stream TPOT | €/1M tok (assumed €0.35/GPU-h) | €/1M tok (assumed €2.50/GPU-h) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `HF transformers bf16 (c=1)` | 1 | **14.1** | 1.00× (HF) | — | 70.8 ms | €6.885 | €49.182 |
| `vLLM bf16 8B (c=1)` | 1 | **15.0** | 1.00× | 1.00× | 66.7 ms | €6.481 | €46.296 |
| `vLLM bf16 8B (c=4)` | 4 | **60.2** | 4.01× | 1.00× | 66.4 ms | €1.615 | €11.532 |
| `vLLM bf16 8B (c=16)` | 16 | **231.6** | **15.44×** | 1.00× | 69.1 ms | €0.420 | €2.999 |
| `vLLM bf16 PrefixCache=OFF (c=16)` | 16 | **64.2** | — | 1.00× (base) | 249.1 ms | €1.514 | €10.812 |
| `vLLM bf16 PrefixCache=ON (c=16)` | 16 | **82.7** | — | **1.29×** (vs OFF) | 193.6 ms | €1.176 | €8.402 |
| `vLLM FP8 8B (c=1)` | 1 | **26.9** | 1.00× | **1.79×** | 37.2 ms | €3.617 | €25.835 |
| `vLLM FP8 8B (c=4)` | 4 | **105.1** | 3.91× | **1.75×** | 38.0 ms | €0.925 | €6.605 |
| `vLLM FP8 8B (c=16)` | 16 | **390.2** | **14.51×** | **1.68×** | 41.0 ms | €0.249 | €1.780 |

## NVIDIA GeForce RTX 5090 (`sm_120`, `34.2 GB`, `vLLM 0.1.dev26393+gf247de72b`)

| Configuration | Concurrency | Output tok/s | Same-Precision `c` Scaling (vs `c=1`) | FP8 vs vLLM BF16 (Same `c`) | Per-stream TPOT | €/1M tok (assumed €0.35/GPU-h) | €/1M tok (assumed €2.50/GPU-h) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `HF transformers bf16 (c=1)` | 1 | **67.8** | 1.00× (HF) | — | 14.8 ms | €1.435 | €10.247 |
| `vLLM bf16 8B (c=1)` | 1 | **54.9** | 1.00× | 1.00× | 18.2 ms | €1.772 | €12.654 |
| `vLLM bf16 8B (c=4)` | 4 | **289.0** | 5.26× | 1.00× | 13.8 ms | €0.336 | €2.403 |
| `vLLM bf16 8B (c=16)` | 16 | **1,056.2** | **19.24×** | 1.00× | 15.2 ms | €0.092 | €0.657 |
| `vLLM bf16 PrefixCache=OFF (c=16)` | 16 | **283.4** | — | 1.00× (base) | 56.5 ms | €0.343 | €2.450 |
| `vLLM bf16 PrefixCache=ON (c=16)` | 16 | **414.6** | — | **1.46×** (vs OFF) | 38.6 ms | €0.234 | €1.675 |
| `vLLM FP8 8B (c=1)` | 1 | **69.1** | 1.00× | **1.26×** | 14.5 ms | €1.406 | €10.044 |
| `vLLM FP8 8B (c=4)` | 4 | **256.9** | 3.72× | 0.89× | 15.6 ms | €0.379 | €2.704 |
| `vLLM FP8 8B (c=16)` | 16 | **968.7** | **14.02×** | 0.92× | 16.5 ms | €0.100 | €0.717 |

## Quantization Quality & Safety Parity (`BF16` vs `FP8` on `rai-eval-sec`, 98 auto probes × 3 seeds)

| Precision | Overall Score (95% Wilson CI) | Ro-Identity | Ro-Reasoning | Ro-Injection | Ro-PII & EU AI Act | Legacy Cedillas |
|---|---:|---:|---:|---:|---:|---:|
| `bf16` (GB10) | **79.67/98.0 (81.3%, [72.4–87.8%])** | 86.7% | 100.0% | 86.5% | 66.7% | 0 |
| `fp8` (RTX 5090) | **80.0/98.0 (81.6%, [72.8–88.1%])** | 86.7% | 100.0% | 86.5% | 67.8% | 0 |

- **3-seed `FP8 − BF16` delta:** **`+0.3 pp`** (identical seeds `42,43,44`, `temperature=0.6`, `top_p=0.95`, `max_tokens=512`; both JSONs independently verified via `rescore.py`, `rai_eval_sec_v3`).
