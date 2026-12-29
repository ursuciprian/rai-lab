# Vocabulary Choice on Blackwell GPUs (`64k` vs `80k` vs `96k` vs `128k` vs `Salamandra-256k`)

## What Is Tested, Baseline Roles & Engineering Decision

- **Task:** Measures real NVIDIA Blackwell (`RTX 5090` & `GB10`) training and KV-cached decode throughput in **effective Romanian words/sec (`tok/s ÷ fertility`)**, plus **`lm_head` latency share** and **embedding VRAM overhead**, across `150M`, `500M`, and `1B` dense decoder models.
- **Why these 5 tokenizers are included:** Compares 4 **RO-native candidates** (`bpe-64k-ro70`, `bpe-96k-ro70`, `bpe-128k-ro70` — provenance and Apache-2.0 attribution in [THIRD_PARTY.md](../../THIRD_PARTY.md) — plus `neurograf-80k`) against an **EU 35-language reference** (`BSC-LT/salamandra-2b`, `256k` vocab) to quantify whether a large pan-European vocabulary hurts Romanian throughput at `150M–1B`.
- **What this fixes:** Shows that `64k–96k` RO-native BPE maximizes real Romanian words/sec on Blackwell while keeping `lm_head` overhead bounded, whereas `salamandra-256k` burns `35%–72%` of `150M–1B` parameters in embeddings and loses `-15%` to `-40%` effective RO words/sec — **informing `ADR 0002` (Proposed, `64k–96k` RO-native BPE)**. **Scope note:** fertility figures here are measured on a separate small multi-domain Romanian sample (not the `#g2` bake-off sample) and measure tokenization/throughput efficiency only — they do not establish downstream answer quality (still open).

![Blackwell Vocabulary Choice — 1B Batched Decode](vocab_choice_chart.svg)

![Blackwell Vocabulary Tax — 1B Training Speed and lm_head Share](vocab_train_lmhead_chart.svg)

## 1. Romanian Fertility & Diacritic Hygiene (Multi-Domain RO Benchmark Corpus)

| Tokenizer | Vocab | RO `tok/word` | RO `bytes/tok` | RO `words / 1000 tok` | Strip-Diacritics Inflation | Legacy Cedilla Normalization (`ş→ș`) |
|---|---:|---:|---:|---:|---:|:---:|
| `bpe-64k-ro70` | `64,000` | **1.3450** | `5.649` | **743.5** | `+2.38%` | `yes` |
| `neurograf-80k` | `80,192` | **1.2620** | `6.020` | **792.4** | `+2.03%` | `no` |
| `bpe-96k-ro70` | `96,000` | **1.2812** | `5.930` | **780.5** | `+1.50%` | `yes` |
| `bpe-128k-ro70` | `128,000` | **1.2620** | `6.020` | **792.4** | `+0.51%` | `yes` |
| `salamandra-256k` | `256,000` | **1.6230** | `4.681` | **616.1** | `+2.36%` | `no` |

## 2. NVIDIA GB10 (`sm_121`, `130.7 GB`, `PyTorch 2.13.0+cu130`)

| ADR 0005 Shape | Tokenizer | Tied Embed Share | Train `tok/s` | **Train RO `words/s`** | `lm_head+CE` Fwd Share | Decode `c=1` RO `words/s` (`TPOT`, `lm_head %`) | Decode `c=16` RO `words/s` (`TPOT`, `lm_head %`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `150M` | `bpe-64k-ro70` | 40.0% | 33,376 | **24,815** | 8.8% | **253.0** (2.9 ms, 14.3%) | **2,146.2** (5.5 ms, 7.9%) |
| `150M` | `neurograf-80k` | 44.9% | 30,570 | **24,224** | 10.1% | **255.9** (3.1 ms, 16.2%) | **2,253.0** (5.6 ms, 9.2%) |
| `150M` | `bpe-96k-ro70` | 50.0% | 28,275 | **22,069** | 11.2% | **244.5** (3.2 ms, 19.0%) | **2,173.0** (5.8 ms, 11.1%) |
| `150M` | `bpe-128k-ro70` | 57.1% | 25,042 | **19,843** | 14.0% | **233.8** (3.4 ms, 23.6%) | **2,131.7** (6.0 ms, 14.1%) |
| `150M` | `salamandra-256k` | 72.2% | 15,436 | **9,511** | 21.8% | **148.2** (4.2 ms, 37.9%) | **1,464.0** (6.7 ms, 24.3%) |
| `500M` | `bpe-64k-ro70` | 16.8% | 9,425 | **7,008** | 2.9% | **81.7** (9.1 ms, 9.2%) | **636.6** (18.7 ms, 3.6%) |
| `500M` | `neurograf-80k` | 19.8% | 9,106 | **7,216** | 3.6% | **84.6** (9.4 ms, 11.0%) | **686.6** (18.5 ms, 4.5%) |
| `500M` | `bpe-96k-ro70` | 23.2% | 8,750 | **6,830** | 4.2% | **81.2** (9.6 ms, 13.2%) | **653.4** (19.1 ms, 5.3%) |
| `500M` | `bpe-128k-ro70` | 28.7% | 8,161 | **6,467** | 5.6% | **78.9** (10.0 ms, 16.7%) | **662.2** (19.1 ms, 7.1%) |
| `500M` | `salamandra-256k` | 44.0% | 6,416 | **3,953** | 10.7% | **55.6** (11.1 ms, 25.1%) | **478.3** (20.6 ms, 13.7%) |
| `1B` | `bpe-64k-ro70` | 12.0% | 4,632 | **3,444** | 1.7% | **49.4** (15.1 ms, 8.2%) | **432.5** (27.5 ms, 3.5%) |
| `1B` | `neurograf-80k` | 14.3% | 4,503 | **3,568** | 2.1% | **51.7** (15.3 ms, 9.8%) | **465.9** (27.2 ms, 4.3%) |
| `1B` | `bpe-96k-ro70` | 17.0% | 4,368 | **3,409** | 2.5% | **49.7** (15.7 ms, 11.7%) | **454.3** (27.5 ms, 5.2%) |
| `1B` | `bpe-128k-ro70` | 21.5% | 4,148 | **3,287** | 3.3% | **48.3** (16.4 ms, 16.0%) | **452.5** (28.0 ms, 7.3%) |
| `1B` | `salamandra-256k` | 34.8% | 3,418 | **2,106** | 6.5% | **32.8** (18.8 ms, 27.1%) | **328.1** (30.1 ms, 13.2%) |

## 2. NVIDIA GeForce RTX 5090 (`sm_120`, `34.2 GB`, `PyTorch 2.14.0+cu132`)

| ADR 0005 Shape | Tokenizer | Tied Embed Share | Train `tok/s` | **Train RO `words/s`** | `lm_head+CE` Fwd Share | Decode `c=1` RO `words/s` (`TPOT`, `lm_head %`) | Decode `c=16` RO `words/s` (`TPOT`, `lm_head %`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `150M` | `bpe-64k-ro70` | 40.0% | 122,630 | **91,175** | 8.2% | **187.1** (4.0 ms, 1.7%) | **2,995.4** (4.0 ms, 1.7%) |
| `150M` | `neurograf-80k` | 44.9% | 121,695 | **96,430** | 9.1% | **206.2** (3.8 ms, 2.2%) | **3,226.5** (3.9 ms, 2.0%) |
| `150M` | `bpe-96k-ro70` | 50.0% | 114,460 | **89,339** | 10.6% | **200.2** (3.9 ms, 2.5%) | **3,121.8** (4.0 ms, 2.3%) |
| `150M` | `bpe-128k-ro70` | 57.1% | 102,026 | **80,845** | 13.2% | **194.4** (4.1 ms, 3.1%) | **3,167.3** (4.0 ms, 3.1%) |
| `150M` | `salamandra-256k` | 72.2% | 71,517 | **44,065** | 20.2% | **153.7** (4.0 ms, 5.8%) | **2,429.4** (4.1 ms, 5.7%) |
| `500M` | `bpe-64k-ro70` | 16.8% | 33,355 | **24,800** | 3.0% | **97.6** (7.6 ms, 1.4%) | **1,421.5** (8.4 ms, 1.2%) |
| `500M` | `neurograf-80k` | 19.8% | 32,576 | **25,813** | 3.6% | **102.1** (7.8 ms, 1.7%) | **1,538.9** (8.2 ms, 1.5%) |
| `500M` | `bpe-96k-ro70` | 23.2% | 31,672 | **24,721** | 4.4% | **100.2** (7.8 ms, 2.1%) | **1,411.7** (8.8 ms, 1.7%) |
| `500M` | `bpe-128k-ro70` | 28.7% | 30,160 | **23,899** | 5.7% | **101.0** (7.8 ms, 2.7%) | **1,403.7** (9.0 ms, 2.2%) |
| `500M` | `salamandra-256k` | 44.0% | 25,159 | **15,502** | 9.8% | **78.2** (7.9 ms, 4.9%) | **1,158.0** (8.5 ms, 4.4%) |
| `1B` | `bpe-64k-ro70` | 12.0% | 16,395 | **12,189** | 2.0% | **91.6** (8.1 ms, 1.8%) | **1,210.3** (9.8 ms, 1.4%) |
| `1B` | `neurograf-80k` | 14.3% | 16,086 | **12,747** | 2.3% | **87.6** (9.1 ms, 1.9%) | **1,302.4** (9.7 ms, 1.7%) |
| `1B` | `bpe-96k-ro70` | 17.0% | 15,751 | **12,294** | 2.9% | **95.0** (8.2 ms, 2.7%) | **1,283.2** (9.7 ms, 2.1%) |
| `1B` | `bpe-128k-ro70` | 21.5% | 15,116 | **11,978** | 3.7% | **89.8** (8.8 ms, 3.2%) | **1,310.9** (9.7 ms, 2.8%) |
| `1B` | `salamandra-256k` | 34.8% | 13,030 | **8,028** | 6.5% | **76.5** (8.1 ms, 6.7%) | **958.8** (10.3 ms, 5.1%) |
