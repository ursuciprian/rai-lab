# Romanian RAG Retrieval & Embedding Benchmark Report

## What Is Tested, Candidate Roles & What This Fixes

- **Task:** Evaluates retrieval quality (`MRR@10`, `Recall@1`, `Recall@5`), linguistic robustness (**Diacritics vs No-Diacritics vs Romgleză**), and real Blackwell throughput/VRAM (`GB10` & `RTX 5090`) on `ro-rag-eval-v2`: **96 original Romanian passages authored in this repository** across 6 practical domains (`48` gold passages paired with `48` sibling hard-negative clauses sharing the same statutes/institutions/acronyms), queried by **144 queries** (`48 × 3` variants).
- **Why these 5 models are compared:** Selects only **ungated Apache-2.0 / MIT `safetensors`-only multilingual embedding models** (`trust_remote_code=False`) spanning `278M` (`mE5-base`, `mMPNet-base-v2`), `471M` (`LaBSE`), and `560M–596M` (`mE5-large-instruct`, `Qwen3-Embedding-0.6B`) to test baseline Romanian retrieval and serving cost.
- **Benchmark saturation & operational takeaway (`n=96` passages, `144` queries):** Both `Qwen3-Embedding-0.6B` and `intfloat/multilingual-e5-large-instruct` hit **`100.0%` MRR@10 / R@1**, meaning **`ro-rag-eval-v2` (`n=96`) is saturated at the top** and needs a larger, harder corpus to rank dense encoders on quality. On this `n=96` set, the measured differences are systems cost (`mE5-large-instruct` indexes **`4.16×` faster on GB10** (`804` vs `193 doc/s`) in **`42%` less VRAM** (`1,169` vs `2,026 MB`)) and `mMPNet-base-v2`'s `-5.9 pp` Romgleză drop.

![Romanian RAG Embeddings Benchmark](ro_embeddings_chart.svg)

## Retrieval Quality (Overall & Linguistic Robustness)

| Model | License | Params | Dim | Overall MRR@10 | Recall@1 | Recall@5 | Diacritics MRR@10 | Plain MRR@10 (Δ) | Romgleză MRR@10 (Δ) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-Embedding-0.6B` | `Apache-2.0` | 595.8M | 1024 | **100.0%** | 100.0% | 100.0% | 100.0% | 100.0% (+0.0 pp) | 100.0% (+0.0 pp) |
| `intfloat/multilingual-e5-large-instruct` | `MIT` | 559.9M | 1024 | **100.0%** | 100.0% | 100.0% | 100.0% | 100.0% (+0.0 pp) | 100.0% (+0.0 pp) |
| `intfloat/multilingual-e5-base` | `MIT` | 278.0M | 768 | **99.3%** | 98.6% | 100.0% | 100.0% | 100.0% (+0.0 pp) | 97.9% (-2.1 pp) |
| `sentence-transformers/LaBSE` | `Apache-2.0` | 470.9M | 768 | **99.0%** | 97.9% | 100.0% | 99.0% | 99.0% (+0.0 pp) | 99.0% (+0.0 pp) |
| `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | `Apache-2.0` | 278.0M | 768 | **96.6%** | 94.4% | 99.3% | 99.0% | 97.9% (-1.0 pp) | 93.1% (-5.9 pp) |

## Blackwell Serving Throughput & VRAM (`GB10` vs `RTX 5090`)

| Model | GPU | Peak VRAM (MB) | Passages/s | Queries/s | Single-Query p50 (ms) | Single-Query p95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| `Qwen3-Emb-0.6B` | NVIDIA GB10 | 2026 | **193.3** | 407.1 | 10.52 | 15.31 |
| `Qwen3-Emb-0.6B` | NVIDIA GeForce RTX 5090 | 2026 | **614.7** | 1166.8 | 14.50 | 168.41 |
| `mE5-large-inst` | NVIDIA GB10 | 1169 | **804.1** | 816.3 | 4.87 | 5.68 |
| `mE5-large-inst` | NVIDIA GeForce RTX 5090 | 1169 | **1627.3** | 2221.0 | 5.22 | 7.52 |
| `mE5-base` | NVIDIA GB10 | 624 | **1584.5** | 3200.2 | 2.80 | 4.13 |
| `mE5-base` | NVIDIA GeForce RTX 5090 | 624 | **2992.0** | 3587.2 | 3.04 | 3.31 |
| `LaBSE` | NVIDIA GB10 | 987 | **1260.9** | 3733.9 | 2.65 | 2.94 |
| `LaBSE` | NVIDIA GeForce RTX 5090 | 987 | **3238.7** | 3601.7 | 2.84 | 3.03 |
| `mMPNet-base-v2` | NVIDIA GB10 | 623 | **1361.0** | 3297.1 | 2.72 | 3.11 |
| `mMPNet-base-v2` | NVIDIA GeForce RTX 5090 | 623 | **3127.7** | 3591.5 | 2.89 | 3.13 |

## Per-Domain MRR@10 Breakdown

| Model | Legislation | Finance | Health | Education | IT/Cyber/AI | Transport/Energy |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-Emb-0.6B` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `mE5-large-inst` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `mE5-base` | 97.9% | 100.0% | 100.0% | 97.9% | 100.0% | 100.0% |
| `LaBSE` | 100.0% | 100.0% | 100.0% | 97.9% | 95.8% | 100.0% |
| `mMPNet-base-v2` | 91.0% | 100.0% | 95.1% | 97.9% | 100.0% | 95.8% |

## Methodology & Security Notes

- All models loaded strictly with `use_safetensors=True` and `trust_remote_code=False` (no pickle `.bin` weights, no remote code execution).
- `google/embeddinggemma-300m` (gated) and `BAAI/bge-m3` (`safetensors=False`) were intentionally excluded from automated runs for license/weight-safety compliance.
- Cross-GPU retrieval parity verified between `NVIDIA GB10` and `NVIDIA GeForce RTX 5090`.
