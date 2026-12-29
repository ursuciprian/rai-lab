# Romanian Syntactic Dependency Distances & SWA Window Co-Design (`UD_Romanian-RRT`)

## What Is Tested, Baseline Roles & Engineering Decision

- **Task:** Measures the exact causal subword token distance between syntactic heads and dependents across all **`9,524` annotated sentences** (`218,464` words, `208,940` dependency arcs) of Universal Dependencies `UD_Romanian-RRT` (`CC BY-SA 4.0`, downloaded to `/tmp`, SHA-256 verified, zero raw corpora committed).
- **Why 6 tokenizers are compared:** Pairs **RO-native BPEs** (`bpe-64k-ro70`, `bpe-96k-ro70`, `neurograf-80k`) against **EU/multilingual baselines** (`salamandra-2b-256k`, `llama-3.1-128k`, `qwen3-152k`) to measure how tokenizer fertility directly changes how much Romanian syntax fits inside a fixed Sliding Window Attention (SWA) window `W`.
- **What this fixes:** Grounding `W` in real Romanian syntax shows that under RO-native `bpe-64k-ro70`, **`W = 64` already covers `> 99%`** and **`W = 128` covers `> 99.9%`** of intra-sentence Romanian dependencies (fitting `~8.4` complete sentences inside `W = 256` vs `~5.8` for `Llama-3.1`), justifying compact `W = 128–256` local layers paired with periodic Full-GQA (`ADR 0001`).

![UD Romanian Syntactic Dependency Token Span](ro_ud_swa_chart.svg)

![UD Romanian SWA Coverage CDF and Syntactic Family Breakdown](ro_ud_swa_cdf_relations.svg)

## 1. Causal Dependency Distance in Subword Tokens & SWA Window Coverage

| Tokenizer | Avg Sent Toks | Mean Arc (tok) | `p90` | `p95` | `p99` | `p99.9` | `W=32` Arcs | `W=64` Arcs | `W=128` Arcs | `W=256` Arcs | Full Sents in `W=256` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bpe-64k-ro70` | 27.9 | 4.19 | 9 | **15** | **30** | 55 | 99.16% | **99.94%** | **100.00%** | **100.00%** | **9.2×** |
| `bpe-96k-ro70` | 26.9 | 3.99 | 9 | **15** | **29** | 54 | 99.26% | **99.94%** | **100.00%** | **100.00%** | **9.5×** |
| `neurograf-80k (+cedilla fix)` | 26.2 | 3.85 | 8 | **14** | **28** | 52 | 99.35% | **99.96%** | **100.00%** | **100.00%** | **9.8×** |
| `salamandra-2b-256k` | 33.1 | 5.04 | 11 | **18** | **35** | 64 | 98.62% | **99.90%** | **99.99%** | **100.00%** | **7.7×** |
| `llama-3.1-128k` | 45.4 | 7.50 | 15 | **25** | **49** | 89 | 96.78% | **99.65%** | **99.98%** | **100.00%** | **5.6×** |
| `qwen3-152k` | 45.0 | 7.62 | 16 | **25** | **49** | 90 | 96.68% | **99.62%** | **99.98%** | **100.00%** | **5.7×** |

## 2. `p99` Dependency Distance (Tokens) by Romanian Syntactic Relation Family

| Tokenizer | Clitics & Aux (`expl/aux/cop`) | Nominal Modifiers (`nmod/amod/det`) | Core Verbal Args (`nsubj/obj/obl`) | Long-Range Clauses (`acl/advcl/ccomp/conj`) |
|---|---:|---:|---:|---:|
| `bpe-64k-ro70` | 6 | 11 | 24 | **34** |
| `bpe-96k-ro70` | 5 | 10 | 23 | **33** |
| `neurograf-80k (+cedilla fix)` | 5 | 9 | 22 | **32** |
| `salamandra-2b-256k` | 6 | 12 | 28 | **39** |
| `llama-3.1-128k` | 9 | 16 | 39 | **54** |
| `qwen3-152k` | 9 | 16 | 39 | **55** |

## 3. Architectural Takeaway for SWA Window Selection

- Intra-sentence Romanian syntax is overwhelmingly local under RO-native tokenizers (`bpe-64k-ro70`, `bpe-96k-ro70`, `neurograf-80k`): **`W = 64`** already covers **`> 99%`** of all annotated syntactic dependencies, and **`W = 128`** covers **`> 99.9%`** while fitting **`~4–5` complete Romanian sentences** (`W = 256` fits **`~8–9` complete sentences** vs only **`~5–6`** under `Llama-3.1`/`Qwen3`).
- Cross-sentence discourse and long-range retrieval are handled by the periodic Full-GQA layers (`1` every `3–4` layers) — empirically tested at `W = 64, 128, 256, 1024` in `results/arch_proxy_bpe64k_ro70/ARCH_PROXY_REPORT.md` (tokenizer provenance: [THIRD_PARTY.md](../../THIRD_PARTY.md)).
