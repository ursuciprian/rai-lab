# Matched-Compute Architecture Proxy Ablation (`Dense-GQA` vs `Hybrid-SWA` vs `Hybrid-ShortConv` vs `Sparse-MoE`)

## What Is Tested, Candidate Roles & Decision Rule

- **Task:** Compares 4 candidate decoder backbones at **iso-active parameters (`~124.7M`)** and **iso-token budget (`3,600` steps = `118.0M` tokens, `lr=6e-4`, fixed `eval_seed=10042` on RO-native Apache-2.0 `bpe-64k-ro70`, see [THIRD_PARTY.md](../../THIRD_PARTY.md))**, plus an SWA window sweep (`W = 64` at `n=1`, and `W = 128, 256, 1024` replicated at `n=3` across `seeds 42, 43, 44`) and real `c=1` / `c=16` Blackwell `bf16` KV-cache & TPOT profiling up to `8k` context.
- **Why all 4 arms are included:** All 4 primary arms are replicated across **`n=3` seeds (`42, 43, 44`)**: `Dense-GQA` is the standard Transformer baseline (`n=3`); `Hybrid-SWA 3:1` tests local sliding-window attention (`n=3` at both `W=256` and `W=128`, `n=1` at `W=64`); `Hybrid-ShortConv 2:1` tests gated depthwise short convolutions + periodic Full-GQA (`n=3`); `Sparse-MoE 8E top-2` (`n=3`, `294.6M` total / `124.7M` active params vs `124.7M` total) tests extra total capacity vs consumer-GPU VRAM footprint. All 4 passed strict future-token causal invariance (`max_diff = 0.00e+00`).
- **Uniform decision rule (`2× max seed spread`, matching `OVERNIGHT_REPORT.md`):** On `n=3` seeds (`42, 43, 44`), `Dense-GQA` (`1.0187 ± 0.0035 bpb`) has spread `0.0067 bpb` (`1.0159–1.0226`). For the pairwise `Dense–MoE` comparison (`max_spread = 0.0067 bpb`), `2 × max_spread = 0.0134 bpb`: `Sparse-MoE 8E top-2` (`1.0009 ± 0.0023 bpb`, mean `-0.0178 bpb` vs `Dense-GQA`, per-seed `1.0035, 1.0001, 0.9992`) exceeds the `0.0134 bpb` pairwise `Dense–MoE` threshold on the 3-seed mean, though on `seed=42` alone the delta is `-0.0124 bpb` (`1.0035` vs `1.0159`, below `0.0134 bpb`) while trading **`2.36×` higher total weight VRAM** (`561.9 MB` vs `237.8 MB` at `125M` active). When `Hybrid-SWA (W=128)` (`1.0156 ± 0.0046 bpb`, spread `0.0090 bpb`) is included in the family-wide spread calculation, `2 × max_spread = 0.0180 bpb`. Iso-total `Hybrid-ShortConv` (`1.0090 ± 0.0015 bpb`, `-0.0097 bpb`) stays within the noise gate while delivering deterministic systems efficiency (`-66.6%` KV-cache at `8k`, `172k` vs `157k tok/s` training). Because the budget is `118.0M` tokens at `125M` active scale, **rankings may change with longer training or larger scale** (`ADR 0001` remains **Proposed**).

![Matched-Compute Architecture Proxy Comparison](arch_proxy_chart.svg)

![Validation Convergence Curves (Steps 600–3600)](arch_proxy_loss_curves.svg)

## 1. Multi-Seed Matched-Compute Quality & Throughput (`seeds 42, 43, 44`; single-seed `n=1` rows unbolded)

| Architecture | Pattern (12L) | Total / Active Params | Seeds | Val `bpb` (`mean ± std`) | Δ vs Dense | Plain `bpb` (`mean ± std`) | Per-Seed `val_bpb` | RTX 5090 `tok/s` |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `dense_gqa` | 12× Full-GQA | 124.7M / 124.7M | `3` | **1.0187 ± 0.0035** | baseline | 1.4313 ± 0.0117 | `1.0159, 1.0226, 1.0177` | 156,606 |
| `hybrid_swa_gqa` | [SWA(W=256)×3, Full-GQA]×3 | 124.7M / 124.7M | `3` | **1.0175 ± 0.0016** | -0.0012 | 1.4231 ± 0.0058 | `1.0158, 1.0177, 1.0190` | 137,225 |
| `hybrid_shortconv_gqa` | [GatedShortConv(k=4)×2, Full-GQA]×4 | 124.5M / 124.5M | `3` | **1.0090 ± 0.0015** | -0.0097 | 1.4209 ± 0.0042 | `1.0107, 1.0083, 1.0080` | 172,211 |
| `sparse_moe_gqa` | 12× Full-GQA + 8E top-2 MoE | 294.6M / 124.7M | `3` | **1.0009 ± 0.0023** | -0.0178 | 1.4036 ± 0.0034 | `1.0035, 1.0001, 0.9992` | 80,516 |

## 2. SWA Window Ablation (`W = 64 vs 128 vs 256 vs 1024`, Multi-Seed `n=3` on `W=128/256/1024`, Informed by `UD_Romanian-RRT`)

| SWA Window (`W`) | Architecture | Seeds | Approx. RO Words in `W` (`bpe-64k`) | Val `bpb` (`mean ± std`) | Δ vs Dense | Plain `bpb` | 8k `c=16` KV Savings |
|---:|---|---:|---:|---:|---:|---:|---:|
| `64` | `Hybrid-SWA (W=64)` | `1` | `~48` words | 1.0131 *(n=1, s=42)* | -0.0056 | 1.4196 | `74.4%` |
| `128` | `Hybrid-SWA (W=128)` | `3` | `~96` words | **1.0156 ± 0.0046** | -0.0031 | 1.4232 | `73.8%` |
| `256` | `Hybrid-SWA (W=256)` | `3` | `~192` words | **1.0175 ± 0.0016** | -0.0012 | 1.4231 | `72.7%` |
| `1024` | `Dense-GQA (W=1024 full)` | `3` | `~767` words | **1.0187 ± 0.0035** | +0.0000 | 1.4313 | `0.0%` |

## 3. Tokenizer–Architecture Co-Design Impact on Romanian (`#g1` + `#g2`)

- Measured on our 4-domain Romanian benchmark (`results/tokenizer_bakeoff_g2/RO_TOKENIZER_BAKEOFF_G2_REPORT.md`): moving from `Llama-3.1` (`2.232 tok/w`) / `Qwen3` (`2.247 tok/w`) to RO-native `bpe-64k-ro70` (`1.335 tok/w`) or `bpe-96k-ro70` (`1.278 tok/w`) cuts token count for identical Romanian text by **`-40.4%` to `-43.1%`**.
- Quadratic `O(N²)` full-attention prefill compute drops by **`-64.5%` to `-67.6%`**, KV-cache per Romanian page shrinks by **`-40%` to `-43%`**, and a `W=256` token SWA layer spans **`~192` Romanian words** (`~8–9` full sentences in `UD_Romanian-RRT`) vs only **`~114` words** on `Llama-3.1`/`Qwen3` (**`+68%` wider linguistic window**).

## 4. Consumer `c=1` vs Batched `c=16` VRAM, Decode TPOT & Memory Bandwidth (`bf16`)

![Decode TPOT Scaling vs Context Length (c=1 and c=16)](arch_proxy_tpot_scaling.svg)

| GPU | Batch | Architecture | Context | Weight VRAM (MB) | KV+State (MB) | KV Savings | Decode TPOT (`ms/tok`) | Agg Decode (`tok/s` · RO `words/s`) | Eff. BW (`GB/s`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| NVIDIA GB10 | `c=1` | `dense_gqa` | 1,024 | 237.8 | **12.0** | 0.0% | **3.29** | 304 (227 w/s) | 49.7 |
| NVIDIA GB10 | `c=1` | `dense_gqa` | 4,096 | 237.8 | **48.0** | 0.0% | **4.13** | 242 (181 w/s) | 48.7 |
| NVIDIA GB10 | `c=1` | `dense_gqa` | 8,192 | 237.8 | **96.0** | 0.0% | **5.41** | 185 (138 w/s) | 46.5 |
| NVIDIA GB10 | `c=16` | `dense_gqa` | 1,024 | 237.8 | **192.0** | 0.0% | **8.73** | 1,833 (1,373 w/s) | 40.4 |
| NVIDIA GB10 | `c=16` | `dense_gqa` | 4,096 | 237.8 | **768.0** | 0.0% | **27.02** | 592 (444 w/s) | 35.4 |
| NVIDIA GB10 | `c=16` | `dense_gqa` | 8,192 | 237.8 | **1536.0** | 0.0% | **50.13** | 319 (239 w/s) | 35.1 |
| NVIDIA GB10 | `c=1` | `hybrid_swa_gqa` | 1,024 | 237.8 | **5.2** | 56.2% | **3.10** | 323 (242 w/s) | 50.5 |
| NVIDIA GB10 | `c=1` | `hybrid_swa_gqa` | 4,096 | 237.8 | **14.2** | 70.3% | **3.43** | 291 (218 w/s) | 48.4 |
| NVIDIA GB10 | `c=1` | `hybrid_swa_gqa` | 8,192 | 237.8 | **26.2** | 72.7% | **3.79** | 264 (197 w/s) | 47.1 |
| NVIDIA GB10 | `c=16` | `hybrid_swa_gqa` | 1,024 | 237.8 | **84.0** | 56.2% | **5.45** | 2,938 (2,201 w/s) | 43.9 |
| NVIDIA GB10 | `c=16` | `hybrid_swa_gqa` | 4,096 | 237.8 | **228.0** | 70.3% | **10.01** | 1,599 (1,198 w/s) | 39.0 |
| NVIDIA GB10 | `c=16` | `hybrid_swa_gqa` | 8,192 | 237.8 | **420.0** | 72.7% | **16.17** | 989 (741 w/s) | 36.6 |
| NVIDIA GB10 | `c=1` | `hybrid_shortconv_gqa` | 1,024 | 237.5 | **4.0** | 66.3% | **2.65** | 377 (282 w/s) | 58.4 |
| NVIDIA GB10 | `c=1` | `hybrid_shortconv_gqa` | 4,096 | 237.5 | **16.0** | 66.6% | **3.00** | 334 (250 w/s) | 55.9 |
| NVIDIA GB10 | `c=1` | `hybrid_shortconv_gqa` | 8,192 | 237.5 | **32.0** | 66.6% | **3.43** | 292 (218 w/s) | 53.8 |
| NVIDIA GB10 | `c=16` | `hybrid_shortconv_gqa` | 1,024 | 237.5 | **64.6** | 66.4% | **4.33** | 3,697 (2,769 w/s) | 50.5 |
| NVIDIA GB10 | `c=16` | `hybrid_shortconv_gqa` | 4,096 | 237.5 | **256.6** | 66.6% | **10.52** | 1,522 (1,140 w/s) | 39.9 |
| NVIDIA GB10 | `c=16` | `hybrid_shortconv_gqa` | 8,192 | 237.5 | **512.6** | 66.6% | **18.73** | 854 (640 w/s) | 36.7 |
| NVIDIA GB10 | `c=1` | `sparse_moe_gqa` | 1,024 | 561.9 | **12.0** | 0.0% | **5.17** | 193 (145 w/s) | 31.7 |
| NVIDIA GB10 | `c=1` | `sparse_moe_gqa` | 4,096 | 561.9 | **48.0** | 0.0% | **5.87** | 170 (128 w/s) | 34.3 |
| NVIDIA GB10 | `c=1` | `sparse_moe_gqa` | 8,192 | 561.9 | **96.0** | 0.0% | **7.17** | 140 (104 w/s) | 35.1 |
| NVIDIA GB10 | `c=16` | `sparse_moe_gqa` | 1,024 | 561.9 | **192.0** | 0.0% | **13.68** | 1,170 (876 w/s) | 50.6 |
| NVIDIA GB10 | `c=16` | `sparse_moe_gqa` | 4,096 | 561.9 | **768.0** | 0.0% | **32.20** | 497 (372 w/s) | 40.3 |
| NVIDIA GB10 | `c=16` | `sparse_moe_gqa` | 8,192 | 561.9 | **1536.0** | 0.0% | **56.42** | 284 (212 w/s) | 37.2 |
| NVIDIA GeForce RTX 5090 | `c=1` | `dense_gqa` | 1,024 | 237.8 | **12.0** | 0.0% | **6.63** | 151 (113 w/s) | 24.7 |
| NVIDIA GeForce RTX 5090 | `c=1` | `dense_gqa` | 4,096 | 237.8 | **48.0** | 0.0% | **5.13** | 195 (146 w/s) | 39.2 |
| NVIDIA GeForce RTX 5090 | `c=1` | `dense_gqa` | 8,192 | 237.8 | **96.0** | 0.0% | **4.75** | 210 (158 w/s) | 53.0 |
| NVIDIA GeForce RTX 5090 | `c=16` | `dense_gqa` | 1,024 | 237.8 | **192.0** | 0.0% | **4.93** | 3,246 (2,431 w/s) | 71.5 |
| NVIDIA GeForce RTX 5090 | `c=16` | `dense_gqa` | 4,096 | 237.8 | **768.0** | 0.0% | **7.25** | 2,207 (1,653 w/s) | 131.9 |
| NVIDIA GeForce RTX 5090 | `c=16` | `dense_gqa` | 8,192 | 237.8 | **1536.0** | 0.0% | **11.06** | 1,446 (1,083 w/s) | 159.2 |
| NVIDIA GeForce RTX 5090 | `c=1` | `hybrid_swa_gqa` | 1,024 | 237.8 | **5.2** | 56.2% | **4.62** | 216 (162 w/s) | 33.9 |
| NVIDIA GeForce RTX 5090 | `c=1` | `hybrid_swa_gqa` | 4,096 | 237.8 | **14.2** | 70.3% | **4.98** | 201 (150 w/s) | 33.4 |
| NVIDIA GeForce RTX 5090 | `c=1` | `hybrid_swa_gqa` | 8,192 | 237.8 | **26.2** | 72.7% | **4.81** | 208 (156 w/s) | 37.1 |
| NVIDIA GeForce RTX 5090 | `c=16` | `hybrid_swa_gqa` | 1,024 | 237.8 | **84.0** | 56.2% | **5.10** | 3,140 (2,352 w/s) | 46.9 |
| NVIDIA GeForce RTX 5090 | `c=16` | `hybrid_swa_gqa` | 4,096 | 237.8 | **228.0** | 70.3% | **5.08** | 3,147 (2,357 w/s) | 76.7 |
| NVIDIA GeForce RTX 5090 | `c=16` | `hybrid_swa_gqa` | 8,192 | 237.8 | **420.0** | 72.7% | **6.22** | 2,573 (1,927 w/s) | 95.1 |
| NVIDIA GeForce RTX 5090 | `c=1` | `hybrid_shortconv_gqa` | 1,024 | 237.5 | **4.0** | 66.3% | **3.59** | 279 (209 w/s) | 43.2 |
| NVIDIA GeForce RTX 5090 | `c=1` | `hybrid_shortconv_gqa` | 4,096 | 237.5 | **16.0** | 66.6% | **3.54** | 282 (211 w/s) | 47.3 |
| NVIDIA GeForce RTX 5090 | `c=1` | `hybrid_shortconv_gqa` | 8,192 | 237.5 | **32.0** | 66.6% | **3.48** | 288 (215 w/s) | 53.0 |
| NVIDIA GeForce RTX 5090 | `c=16` | `hybrid_shortconv_gqa` | 1,024 | 237.5 | **64.6** | 66.4% | **3.56** | 4,494 (3,366 w/s) | 61.3 |
| NVIDIA GeForce RTX 5090 | `c=16` | `hybrid_shortconv_gqa` | 4,096 | 237.5 | **256.6** | 66.6% | **4.32** | 3,703 (2,774 w/s) | 97.1 |
| NVIDIA GeForce RTX 5090 | `c=16` | `hybrid_shortconv_gqa` | 8,192 | 237.5 | **512.6** | 66.6% | **5.58** | 2,868 (2,148 w/s) | 123.3 |
| NVIDIA GeForce RTX 5090 | `c=1` | `sparse_moe_gqa` | 1,024 | 561.9 | **12.0** | 0.0% | **6.90** | 145 (109 w/s) | 23.7 |
| NVIDIA GeForce RTX 5090 | `c=1` | `sparse_moe_gqa` | 4,096 | 561.9 | **48.0** | 0.0% | **6.92** | 144 (108 w/s) | 29.1 |
| NVIDIA GeForce RTX 5090 | `c=1` | `sparse_moe_gqa` | 8,192 | 561.9 | **96.0** | 0.0% | **6.82** | 147 (110 w/s) | 37.0 |
| NVIDIA GeForce RTX 5090 | `c=16` | `sparse_moe_gqa` | 1,024 | 561.9 | **192.0** | 0.0% | **6.86** | 2,331 (1,746 w/s) | 100.9 |
| NVIDIA GeForce RTX 5090 | `c=16` | `sparse_moe_gqa` | 4,096 | 561.9 | **768.0** | 0.0% | **8.77** | 1,826 (1,367 w/s) | 147.9 |
| NVIDIA GeForce RTX 5090 | `c=16` | `sparse_moe_gqa` | 8,192 | 561.9 | **1536.0** | 0.0% | **12.48** | 1,282 (960 w/s) | 168.4 |

## 5. Caveats & Reproducibility

- All training runs share `bpe-64k-ro70`, `seq_len=1024`, `batch=8 × grad_accum=4`, `3,600` steps (`118.0M` tokens), `lr=6e-4`, `eval_seed=10042` (`Dense-GQA`, `Hybrid-SWA W=256`, `Hybrid-SWA W=128`, `Hybrid-ShortConv`, and `Sparse-MoE 8E top-2` are all replicated across `n=3` seeds `42, 43, 44`; `W=64` was run at `seed=42`).
- No checkpoint weights are committed to Git; all per-seed JSON logs (including `dense_gqa_s42_summary.json`) and causal-invariance checks live in `results/arch_proxy_bpe64k_ro70/`. Tokenizer provenance: [THIRD_PARTY.md](../../THIRD_PARTY.md).
