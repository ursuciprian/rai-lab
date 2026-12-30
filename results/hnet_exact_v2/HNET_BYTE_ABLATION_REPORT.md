# Tokenizer-Free H-Net (`arXiv:2507.07955`) Byte-Level Ablation on Romanian

## What Is Tested, Arm Roles & Engineering Decision

- **Comparison parity status:** **VERIFIED EXACT BYTE PARITY (Δ = 0 bytes across all 4 conditions)**.
- **Multi-seed aggregation method:** All numeric metrics (`bpb`, `nats_per_byte`, `bpic`, `mid_utf8_split_pct`, training throughput) are aggregated across seeds using the **simple arithmetic mean across seeds (sample stdev ddof=1 when n_seeds > 1)**. Individual qualitative boundary probes in Section 2 are explicitly labeled with their single source seed.
- **Task:** Controlled matched-byte (`~444.0M` UTF-8 bytes of `rowiki-20251229`, losslessly decoded with `0` `U+FFFD` artifacts) pretraining comparison between a subword BPE baseline and 3 tokenizer-free `1-Stage` byte-level `H-Net` architectures (`vocab=256`, `89.3M–89.6M` params, `4+4` causal `GatedShortConv` outer byte layers + `12L-768d` Full-GQA main backbone, strict byte-level causal invariance `max_diff = 0.00e+00`), evaluated in **bits-per-UTF-8-byte (`bpb`)** on `200` held-out Romanian passages under 4 conditions (`Clean RO`, `Plain ASCII`, `Legacy Cedilla ş/ţ`, and `5% Char-Swap Typos`).
- **Why all 4 arms are included:**
  1. **`bpe64k_shortconv` (`RO-Native BPE Reference`):** `124.5M`-param `2:1 Hybrid-ShortConv` baseline with `bpe-64k-ro70` ([THIRD_PARTY.md](../../THIRD_PARTY.md), `ADR 0001`/`0002`) — the subword standard to compare against.
  2. **`hnet_dynamic` (`Learned (6)-DC`):** End-to-end learned cosine boundary router + ratio loss + causal EMA smoothing + STE upsampler (`2` seeds).
  3. **`hnet_space` (`Whitespace/Punctuation Control`):** Deterministic UTF-8 delimiter chunking control showing whether learned routing beats hand-crafted word splitting.
  4. **`hnet_pool` (`Fixed k=6 Stride Control`):** Non-adaptive pooling baseline isolating the gain from content-aware boundaries.
- **Current status (`ADR 0004` remains Proposed / Open on real serving):** Checkpointed full-window re-evaluation (`Δ = 0 B` exact byte parity across all 200 passages, `0` truncations) and direct BPE `mid_utf8_split_pct` measurement are complete; closing `ADR 0004` still requires real autoregressive serving benchmarks (`results/hnet_2stage/HNET_2STAGE_PREHOOK_REPORT.md`).

![H-Net vs BPE-64k 4-Condition Romanian Passage bpb and Robustness](hnet_bpb_and_robustness_chart.svg)

## 1. 200-Passage Romanian Evaluation (`Clean`, `Plain`, `Cedilla`, `5% Typos`)

Source byte-count parity check: **PASS** — every arm uses identical source UTF-8 byte denominators (`Δ = 0 B`) with `0` truncations across all 4 conditions (`bpb = -log2 P(passage | '\n') / N_source_utf8_bytes`).

| Arm | Tokenizer | Params | Seeds | BPIC (`B/chunk`) | Clean RO `bpb` ↓ | Plain ASCII `bpb` (`Δ`) | Cedilla `ş/ţ` `bpb` (`Δ`) | 5% Char Typo `bpb` (`Δ`) | Clean Mid-UTF8 Splits (mean) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bpe64k_shortconv` | RO-native bpe-64k-ro70 (vocab=64000) | 124.5M | `2` | 3.63 | **0.9942** ±0.0037 | 1.4405 (`+0.4463`) | 0.9942 (`+0.0000`) | 1.1681 (`+0.1739`) | 0.575% ±0.000% |
| `hnet_dynamic` | none (raw UTF-8 bytes, vocab=256) | 89.6M | `2` | 5.29 | **1.1671** ±0.0197 | 1.5619 (`+0.3948`) | 1.7269 (`+0.5598`) | 1.3135 (`+0.1464`) | 1.749% ±0.519% |
| `hnet_space` | none (raw UTF-8 bytes, vocab=256) | 89.3M | `1` | 6.69 | **1.1563** | 1.5443 (`+0.3880`) | 1.7045 (`+0.5482`) | 1.3038 (`+0.1475`) | 0.000% |
| `hnet_pool` | none (raw UTF-8 bytes, vocab=256) | 89.3M | `1` | 5.99 | **1.2246** | 1.7035 (`+0.4789`) | 1.7946 (`+0.5700`) | 1.3698 (`+0.1452`) | 4.916% |

> **Tokenizer normalization disclosure (`cedilla` / `norm_drift_count`):** `bpe64k_shortconv` on `cedilla` (`norm_drift_count = 198/200` passages, source byte denominator `391,002 B`). The `bpe-64k-ro70` tokenizer internally normalizes legacy cedillas (`ş/ţ → ș/ț`) before subword encoding while `bpb` divides total cross-entropy nats by the unnormalized source UTF-8 byte count (`len(raw)`), whereas raw-byte `H-Net` scores the unnormalized `ş/ţ` byte sequences directly. **Equality of source UTF-8 byte length (`Δ = 0 B`) does not demonstrate identity of the processed text** (`ş/ţ` and `ș/ț` are both 2 bytes in UTF-8).

- **Multi-seed `mid_utf8_split_pct` breakdown (`hnet_dynamic`, Clean RO 200 passages):** seed 42: `1.382%`, seed 43: `2.116%` → simple arithmetic mean **`1.749%`**. For `bpe64k_shortconv`, measured ByteLevel BPE subword mid-UTF8 split rate on the same 200 clean passages is **`0.575%`**.
- **Absolute 5% Typo `bpb` vs Delta (`Δbpb`):** On 5% char-swap typos, `hnet_dynamic` has absolute **`1.3135 bpb`** (`+0.1464` vs clean) compared to `bpe64k_shortconv` absolute **`1.1681 bpb`** (`+0.1739` vs clean). **A smaller degradation delta (`Δbpb`) does not imply a lower absolute loss (`bpb`)**: `bpe64k_shortconv` still achieves lower absolute loss under 5% typos at this `~444M`-byte budget.

## 2. Qualitative Single-Seed Boundary Examples (`hnet_dynamic`, `seed=42` only)

> **Single-seed examples only:** The 3 diagnostic sentences below come strictly from **`hnet_dynamic` `seed=42`** and illustrate local boundary behavior on short probes; they do **not** represent `0.0%` mid-UTF8 splitting across the 200-passage corpus (where the multi-seed mean is reported in Section 1).

![Learned H-Net Dynamic Chunk Boundaries on Romanian](hnet_romanian_chunk_boundaries.svg)

- **Clitics & Diacritics (`seed=42` single-seed example)** (`BPIC=6.79`, `mid-UTF8 splits=7.7%`): � `|` �ntr `|` -adevăr, `|`  și `|` - `|` a amintit `|`   `|` văzâ `|` ndu-le că `|`  școala  `|` românească  `|` își `|`  păstrează `|`  tradiția.
- **Morphology & Definite Articles (`seed=42` single-seed example)** (`BPIC=9.40`, `mid-UTF8 splits=0.0%`): Principiul `|`   `|` constituționalității `|`   `|` reglementează `|`   `|` responsabilitățile `|`   `|` instituțiilor  `|` publice.
- **Legal Citation & Numbers (`seed=42` single-seed example)** (`BPIC=4.65`, `mid-UTF8 splits=0.0%`): Confo `|` rm  `|` Art. `|`  14 d `|` in `|`   `|` Legea `|`   `|` n `|` r. 31 `|` /1990, `|`  societățile `|`   `|` comerciale d `|` e `|` pun `|`   `|` situațiile `|`   `|` financiare.
- **Legacy Windows/PDF Cedillas (ş/ţ) (`seed=42` single-seed example)** (`BPIC=5.00`, `mid-UTF8 splits=5.6%`): � `|` �ntr `|` -adevăr, `|`   `|` şi `|` - `|` a amintit `|`   `|` văzâ `|` ndu-le că `|`   `|` ş `|` coala  `|` românească  `|` î `|` şi  `|` păstrează `|`  tradi `|` ţia.
- **Character-Swap Typos (`seed=42` single-seed example)** (`BPIC=5.75`, `mid-UTF8 splits=6.7%`): � `|` �ntr `|` -adeă `|` v `|` r, `|`  și `|` - `|` a amnitit  `|` văzndu-le `|`   `|` că `|`  șcaola  `|` românască  `|` își `|`  păstraeză  `|` trdaiția.

## 3. Systems & Co-Design Trade-Off (`#g1` + `#g2`)

| Arm | Params (Δ vs BPE-64k) | Est. Forward `MFLOPs/byte` | `8k`-equiv `c=16` KV+State (MB) | Measured Train Speed (`KB/s`) | GPU(s) |
|---|---:|---:|---:|---:|---|
| `bpe64k_shortconv` | 124.5M (+0.0%) | 68.5 | 512.6 | 149.8 KB/s | NVIDIA GB10 |
| `hnet_dynamic` | 89.6M (-28.0%) | 55.9 | 1094.1 | 101.5 KB/s | NVIDIA GB10 |
| `hnet_space` | 89.3M (-28.2%) | 49.2 | 864.5 | 589.8 KB/s | NVIDIA GeForce RTX 5090 |
| `hnet_pool` | 89.3M (-28.2%) | 51.9 | 965.7 | 128.0 KB/s | NVIDIA GB10 |

## 4. Key Takeaways, Caveats & Open Re-Evaluation

- **Parameter & Embedding Efficiency:** Removing the `64,000 × 768` BPE embedding/`lm_head` table (`49.15M` params) and replacing it with `vocab=256` + `4+4` `GatedShortConv` byte layers (`14.0M` params) cuts total model size by **`-28.0%`** (`89.6M` vs `124.5M`) while keeping the exact same `12L-768d` (`75.5M`) main reasoning backbone.
- **Clean vs Corrupted Romanian:** Compare both absolute `bpb` (Clean and 5% Typo) and corruption deltas (`Δbpb`) before extrapolating to `> 30B`-byte scale. See `results/hnet_2stage/HNET_2STAGE_PREHOOK_REPORT.md` for the deterministic byte pre-normalizer (`cedilla Δbpb -> +0.0000` on a trained `26.18M` 2-stage model) and the separate `NVIDIA GB10` simulated step microbenchmark (`498.36 ms` vs `702.75 ms` at `c=16`, random inputs, no Romanian text generated — real serving remains open).
- **Closed vs Open Items:** Exact `Δ = 0 B` 200-passage parity (with persisted `.safetensors` checkpoints on the GPU nodes) and direct BPE subword UTF-8 split measurement are **closed** in this run; **real autoregressive serving** with learned dynamic routing and incremental KV updates remains **open**. No `.pt`/`.bin`/`.safetensors` weights are committed to Git.
