# Tokenizer-Free H-Net (`arXiv:2507.07955`) Byte-Level Ablation on Romanian

## What Is Tested, Arm Roles & Engineering Decision

- **Task:** Controlled matched-byte (`~444.0M` UTF-8 bytes of `rowiki-20251229`, losslessly decoded with `0` `U+FFFD` artifacts) pretraining comparison between a subword BPE baseline and 3 tokenizer-free `1-Stage` byte-level `H-Net` architectures (`vocab=256`, `89.3M–89.6M` params, `4+4` causal `GatedShortConv` outer byte layers + `12L-768d` Full-GQA main backbone, strict byte-level causal invariance `max_diff = 0.00e+00`), evaluated in universal **bits-per-UTF-8-byte (`bpb`)** on the exact same `200` held-out Romanian passages under 4 conditions (`Clean RO`, `Plain ASCII`, `Legacy Cedilla ş/ţ`, and `5% Char-Swap Typos`).
- **Why all 4 arms are included:**
  1. **`bpe64k_shortconv` (`RO-Native BPE Reference`):** `124.5M`-param `2:1 Hybrid-ShortConv` baseline with `bpe-64k-ro70` (`ADR 0001`/`0002`) — the subword standard to compare against.
  2. **`hnet_dynamic` (`Learned (6)-DC`):** End-to-end learned cosine boundary router + ratio loss + causal EMA smoothing + STE upsampler (`2` seeds).
  3. **`hnet_space` (`Whitespace/Punctuation Control`):** Deterministic UTF-8 delimiter chunking control showing whether learned routing beats hand-crafted word splitting.
  4. **`hnet_pool` (`Fixed k=6 Stride Control`):** Non-adaptive pooling baseline isolating the gain from content-aware boundaries.
- **What this fixes / drives (`ADR 0004`):** Quantifies exact Romanian clean `bpb`, noise robustness, and UTF-8 diacritic boundary integrity at `~90M–125M` scale, keeping `bpe-64k-ro70 + NFC/cedilla normalizer` as the primary `1B–3B` serving track while establishing `2-Stage (3,3)-DC + ro_nfc_cedilla_normalize_bytes` (`results/hnet_2stage/HNET_2STAGE_PREHOOK_REPORT.md`) as the byte-level research track.

![H-Net vs BPE-64k 4-Condition Romanian Passage bpb and Robustness](hnet_bpb_and_robustness_chart.svg)

## 1. Matched-Byte 200-Passage Romanian Evaluation (`Clean`, `Plain`, `Cedilla`, `5% Typos`)

All models are scored on the **exact same 200 held-out Romanian passages** using true passage-level bits-per-byte: `bpb = -log2 P(passage | '\n') / N_utf8_bytes` (so BPE token fragmentation under cedillas or typos is penalized accurately with zero denominator bias).

| Arm | Tokenizer | Params | Seeds | BPIC (`B/chunk`) | Clean RO `bpb` ↓ | Plain ASCII `bpb` (`Δ`) | Cedilla `ş/ţ` `bpb` (`Δ`) | 5% Char Typo `bpb` (`Δ`) | Mid-UTF8 Splits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bpe64k_shortconv` | RO-native bpe-64k-ro70 (vocab=64000) | 124.5M | `1` | 3.63 | **0.9963** | 1.4421 (`+0.4458`) | 0.9963 (`+0.0000`) | 1.1709 (`+0.1746`) | 0.00% (BPE) |
| `hnet_dynamic` | none (raw UTF-8 bytes, vocab=256) | 89.6M | `2` | 5.14 | **1.1568** ±0.0467 | 1.5608 (`+0.4040`) | 1.6875 (`+0.5307`) | 1.3045 (`+0.1477`) | 2.07% |
| `hnet_space` | none (raw UTF-8 bytes, vocab=256) | 89.3M | `1` | 6.69 | **1.1550** | 1.5515 (`+0.3965`) | 1.6916 (`+0.5366`) | 1.3019 (`+0.1469`) | 0.00% |
| `hnet_pool` | none (raw UTF-8 bytes, vocab=256) | 89.3M | `1` | 5.99 | **1.2249** | 1.6974 (`+0.4725`) | 1.7950 (`+0.5701`) | 1.3698 (`+0.1449`) | 4.92% |

## 2. Learned Dynamic Chunking on Romanian Clitics, Morphology & Multi-Byte UTF-8 Diacritics

![Learned H-Net Dynamic Chunk Boundaries on Romanian](hnet_romanian_chunk_boundaries.svg)

- **Clitics & Diacritics** (`BPIC=6.33`, `mid-UTF8 splits=0.0%`): Într `|` - `|` adevăr,  `|` și `|` -a  `|` amintit  `|` văzând `|` u-le  `|` că  `|` școala  `|` românească  `|` îș `|` i păstrea `|` ză  `|` tradiția.
- **Morphology & Definite Articles** (`BPIC=11.75`, `mid-UTF8 splits=0.0%`): Princip `|` iul  `|` constituționalității  `|` reglementea `|` ză  `|` responsabilitățile  `|` instituțiilor  `|` publice.
- **Legal Citation & Numbers** (`BPIC=8.46`, `mid-UTF8 splits=0.0%`): Conform  `|` Art. `|`  14 `|`  din  `|` Legea  `|` nr. 31/1990,  `|` societățile  `|` comerciale de `|` pun  `|` situațiile  `|` financiare.
- **Legacy Windows/PDF Cedillas (ş/ţ)** (`BPIC=3.65`, `mid-UTF8 splits=12.0%`): Într `|` - `|` adevăr,  `|` ş `|` i `|` - `|` a  `|` amintit  `|` văzând `|` u-le  `|` că  `|` � `|` � `|` coa `|` la  `|` românească  `|` î `|` � `|` � `|` i  `|` păstrea `|` ză  `|` tradi `|` � `|` � `|` ia.
- **Character-Swap Typos** (`BPIC=4.84`, `mid-UTF8 splits=0.0%`): Într `|` - `|` adeă `|` vr,  `|` și `|` -a  `|` amnitit  `|` văz `|` ndu- `|` le  `|` că  `|` șca `|` ola  `|` românască  `|` îș `|` i păstraeză  `|` tr `|` da `|` iția.

## 3. Systems & Co-Design Trade-Off (`#g1` + `#g2`)

| Arm | Params (Δ vs BPE-64k) | Est. Forward `MFLOPs/byte` | `8k`-equiv `c=16` KV+State (MB) | Measured Train Speed (`KB/s`) | GPU(s) |
|---|---:|---:|---:|---:|---|
| `bpe64k_shortconv` | 124.5M (+0.0%) | 68.5 | 512.6 | 619.1 KB/s | NVIDIA GeForce RTX 5090 |
| `hnet_dynamic` | 89.6M (-28.0%) | 59.3 | 1223.7 | 289.4 KB/s | NVIDIA GB10, NVIDIA GeForce RTX 5090 |
| `hnet_space` | 89.3M (-28.2%) | 49.2 | 864.5 | 126.3 KB/s | NVIDIA GB10 |
| `hnet_pool` | 89.3M (-28.2%) | 51.9 | 965.7 | 614.3 KB/s | NVIDIA GeForce RTX 5090 |

## 4. Key Takeaways & Caveats

- **Parameter & Embedding Efficiency:** Removing the `64,000 × 768` BPE embedding/`lm_head` table (`49.15M` params) and replacing it with `vocab=256` + `4+4` `GatedShortConv` byte layers (`14.0M` params) cuts total model size by **`-28.0%`** (`89.6M` vs `124.5M`) while keeping the exact same `12L-768d` (`75.5M`) main reasoning backbone.
- **Clean vs Corrupted Romanian:** Compare both absolute Clean RO `bpb` and the corruption deltas (`Δbpb` on `Plain ASCII`, `Legacy Cedilla ş/ţ`, and `5% Char-Swap Typos`) in Section 1 above before deciding between BPE-64k (with mandatory NFC + cedilla normalizer) and 1-stage/2-stage H-Net at larger scale (`> 30B` bytes where `H-Net`, `arXiv:2507.07955` observes crossover). See `results/hnet_2stage/HNET_2STAGE_PREHOOK_REPORT.md` for our deterministic byte pre-normalizer (`cedilla Δbpb -> +0.0000`) and live `NVIDIA GB10` `2-Stage (3,3)-DC` `c=16` decode crossover (`+41.0%` RO words/s over BPE-64k).
- **Scope Caveat:** This is a controlled `~90M–125M` proxy study on `~444M` UTF-8 bytes of Romanian Wikipedia (`1-stage` H-Net; `2-stage (3,3)-DC` verification lives in `results/hnet_2stage/HNET_2STAGE_PREHOOK_REPORT.md`). No `.pt`/`.bin` weights are committed to Git.
