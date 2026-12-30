# RAI-1B & RAI-3B Reference Stack Pretraining & Serving Scaling Plan

## What Is Tested, Sizing Baselines & Engineering Decision

- **Task:** Projects exact parameter counts, `32k` (`c=32`) serving KV-cache VRAM, `8×` FSDP2 static optimizer memory (`Muon` vs `AdamW`), and conservative `8× H100` / `8× B200` wall-clock & EUR budgets for `RAI-1B` (`50B` tok) and `RAI-3B` (`100B` tok), paired with a live matched-compute `Muon vs Fused AdamW` `125M` proxy check on `RTX 5090`.
- **Why these 3 architectures are sized side by side:** Contrasts `Dense-GQA` (baseline) against the two `ADR 0001` (Proposed) hybrid candidates (`2:1 Hybrid-ShortConv` and `3:1 Hybrid-SWA W=128`) on `bpe-64k-ro70` (`ADR 0002`, Proposed; tokenizer provenance and Apache-2.0 attribution in [THIRD_PARTY.md](../../THIRD_PARTY.md)) using `infra/torchtitan_rai_1b_3b.toml` (`38%` MFU at `1B`, `42%` at `3B` — analytical projection, not measured `1B/3B` runs).
- **What this fixes:** Shows `Dense-GQA` overflows a `32 GB` GPU on KV-cache alone at `3B` (`64.0 GB` at `32k c=32`), whereas `2:1 Hybrid-ShortConv` (`20.0 GB`, `-68.8%`) and `3:1 Hybrid-SWA W=128` (`16.2 GB`, `-74.7%`) fit comfortably on a single `32 GB–80 GB` GPU while `HybridMuonAdamW` trims static FSDP2 optimizer memory by `~19%`.

![RAI-1B & RAI-3B KV-Cache and 8xB200 Scaling](scale_plan_1b_3b_chart.svg)

## 1. Analytical `1B` & `3B` Memory, KV-Cache & Cluster Sizing

| Model Variant | Exact Params | Train Tokens | `32k c=32` KV (`bf16`) | FSDP2 State/GPU (`8×`, Muon vs AdamW) | `8× H100` Hours (`€2.80/h`) | `8× B200` Hours (`€5.00/h`) |
|---|---:|---:|---:|---:|---:|---:|
| **RAI-1B Dense-GQA** | `1.326B` | `50B` | **48.0 GB** (`8k`: 12.0 GB) | 2.01 vs 2.47 GB | 36.7h (€823) | 16.1h (€646) |
| **RAI-1B Hybrid-ShortConv (2:1)** | `1.359B` | `50B` | **16.0 GB** (`8k`: 4.0 GB) | 2.06 vs 2.53 GB | 37.7h (€844) | 16.6h (€662) |
| **RAI-1B Hybrid-SWA (3:1, W=128)** | `1.326B` | `50B` | **12.1 GB** (`8k`: 3.1 GB) | 2.01 vs 2.47 GB | 36.7h (€823) | 16.1h (€646) |
| **RAI-3B Dense-GQA** | `2.530B` | `100B` | **64.0 GB** (`8k`: 16.0 GB) | 3.83 vs 4.71 GB | 126.9h (€2,842) | 55.8h (€2,231) |
| **RAI-3B Hybrid-ShortConv (2:1)** | `2.617B` | `100B` | **20.0 GB** (`8k`: 5.0 GB) | 3.96 vs 4.87 GB | 131.2h (€2,940) | 57.7h (€2,307) |
| **RAI-3B Hybrid-SWA (3:1, W=128)** | `2.530B` | `100B` | **16.2 GB** (`8k`: 4.2 GB) | 3.83 vs 4.71 GB | 126.9h (€2,842) | 55.8h (€2,231) |

## 2. Empirical `125M` Optimizer Proxy (`Hybrid Muon + AdamW` vs `Fused AdamW`, `n=3` seeds `42, 43, 44`)

![Matched-Compute Muon vs Fused AdamW Proxy](muon_vs_adamw_chart.svg)

| Optimizer | Seeds | Val `bpb` (`mean ± std`) ↓ | Δ vs AdamW | Per-Seed `val_bpb` | Plain `bpb` ↓ | RTX 5090 `tok/s` | Wall Time |
|---|---:|---:|---:|---|---:|---:|---:|
| `Fused AdamW` (`lr=6e-4`) | `3` | **1.0090 ± 0.0015** | baseline | `1.0107, 1.0083, 1.0080` | 1.4209 | 172,211 | 685s |
| `Hybrid Muon + AdamW` (`muon_lr=0.02`, `adamw_lr=6e-4`) | `3` | **1.0989 ± 0.0015** | **`+0.0899`** | `1.0973, 1.1002, 1.0992` | 1.5217 (`+0.1008`) | 151,885 | 777s |

- **Empirical Takeaway (`n=3` seeds `42, 43, 44`, `eval_seed=10042`):** Across all 3 seeds, untuned `muon_lr=0.02` (constant schedule, no spectral-norm LR sweep) lags `Fused AdamW` by **`+0.0899 bpb`** (`1.0989 ± 0.0015` vs `1.0090 ± 0.0015`) and runs **`-11.8%` slower** (`151.9k` vs `172.2k tok/s`) due to 5-step Newton-Schulz overhead on `768d` matrices. **Decision:** Keep **`Fused AdamW` as the default `RAI-1B` optimizer** and gate `HybridMuonAdamW` behind a dedicated `muon_lr` sweep (`0.003–0.015` + aspect-ratio scaling) before adopting it at `3B`.

## 3. Key Implications for Pretraining & Serving

- **32k Context Serving Unlock:** At `3B` scale (`c=32`, `32k` context = `~24k` Romanian words per stream on `bpe-64k-ro70`), `Dense-GQA` demands **`64.0 GB`** of KV-cache alone—overflowing a `32 GB RTX 5090` and saturating an `80 GB H100`—whereas `2:1 Hybrid-ShortConv` (`20.0 GB`, `-68.8%`) and `3:1 Hybrid-SWA W=128` (`16.2 GB`, `-74.7%`) fit comfortably on a single `32 GB`–`80 GB` GPU.
- **Muon Optimizer Memory Win:** Switching 2D hidden projection matrices from AdamW (`2` moments) to `HybridMuonAdamW` (`1` momentum buffer + 5-step Newton-Schulz orthogonalization, `overnight/muon_optimizer.py`) trims static FSDP2 optimizer memory by `~19%` (`3.96` vs `4.87 GB/GPU` on `8×` FSDP2 at `3B`).
