# De-Saturated `576`-Passage Hard-Negative Romanian RAG Retrieval Report

## Purpose & Corpus Scale-Up

- **Why we expanded from `96` to `576` passages:** On the earlier `96`-passage corpus (`results/ro_embeddings/RO_EMBEDDINGS_RAG_REPORT.md`), both `Qwen3-Emb-0.6B` and `mE5-large-inst` hit the **`100.0% MRR@10` ceiling**. Expanding to **`576` Romanian passages (`48` gold targets + `528` high-overlap statutory/procedural hard negatives, `12` sibling clauses per topic)** and **`192` queries (`48` × `4` orthographies: `diacritics`, `plain`, `cedilla ş/ţ`, `romgleza`)** stress-tests disambiguation under real Romanian enterprise retrieval pressure.
- **Hardware:** `NVIDIA GB10` (`safetensors`-only, `trust_remote_code=False`).

![De-Saturated 576-Passage Romanian RAG Benchmark](ro_rag_576_chart.svg)

## 1. Retrieval Quality & Throughput (`576` Passages, `192` Queries)

| Model | Params | **Overall MRR@10** ↑ | Recall@1 ↑ | Recall@5 ↑ | Diacritics MRR | Plain MRR | Cedilla `ş/ţ` MRR | Romgleză MRR | Index (`doc/s`) | VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mE5-large-inst` | 560M | **99.74%** | 99.48% | 100.00% | 100.00% | 100.00% | 100.00% | 98.96% | 674.0 | 1184 |
| `mE5-base` | 278M | **96.14%** | 94.79% | 97.92% | 98.15% | 98.15% | 98.15% | 90.10% | 1,693.3 | 633 |
| `Qwen3-Emb-0.6B` | 596M | **92.55%** | 87.50% | 98.96% | 92.88% | 92.08% | 92.88% | 92.36% | 148.8 | 2362 |
| `mMPNet-base-v2` | 278M | **87.17%** | 80.21% | 97.92% | 88.96% | 86.98% | 88.44% | 84.29% | 1,670.5 | 632 |
| `LaBSE` | 471M | **85.53%** | 78.65% | 97.92% | 85.14% | 85.17% | 85.14% | 86.67% | 1,590.7 | 998 |
| `BM25 RO-Morph` | 0M | **79.17%** | 71.35% | 91.15% | 81.39% | 81.39% | 81.39% | 72.52% | 6,407.0 | 0 |

## Reproducibility

- Regenerate strictly from saved JSON (zero live inference):
  ```bash
  python3 evals/ro_embeddings/bench_ro_rag_576.py --report-only --out-json results/ro_embeddings_576/gb10_ro_rag_576.json --out-dir results/ro_embeddings_576
  ```
