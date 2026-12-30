# Tokenizer-Free H-Net (`arXiv:2507.07955`) Byte-Level Ablation on Romanian

## Summary

This ablation compares a standard Romanian BPE model against three tokenizer-free 1-stage byte-level `H-Net` variants (`vocab=256`) trained on the same `~444.0M` UTF-8 bytes of Romanian Wikipedia (`rowiki-20251229`). All four models share the identical `12L x 768d` Full-GQA inner backbone (`75.5M` params); replacing the `64k x 768` tied BPE embedding table (`49.15M`) with `4+4` `GatedShortConv` byte layers (`14.0M`) cuts total parameters by `28%` (`89.6M` vs `124.5M`).

Parity status: **VERIFIED EXACT BYTE PARITY (Δ = 0 bytes across all 4 conditions)**. Numeric metrics use the simple arithmetic mean across seeds (sample stdev ddof=1 when n_seeds > 1); qualitative examples in Section 2 come from a single seed (`seed=42`).

Models compared:
1. `bpe64k_shortconv` (`124.5M`): `2:1 Hybrid-ShortConv` baseline with `bpe-64k-ro70` ([THIRD_PARTY.md](../../THIRD_PARTY.md)).
2. `hnet_dynamic` (`89.6M`): learned cosine boundary router, ratio loss (`N=6`), causal EMA scan, and STE upsampler (`2` seeds).
3. `hnet_space` (`89.3M`): deterministic whitespace/punctuation chunking control.
4. `hnet_pool` (`89.3M`): fixed `k=6` byte stride control.

Checkpoints (CC BY-SA 4.0, SHA-256 verified): https://huggingface.co/ursuciprian/rai-hnet-ro-byte-ablation. Test dynamic byte chunking and generation locally with `python3 overnight/hnet_byte_ablation.py --inspect-hnet-ckpt hnet_dynamic_s42_best.safetensors --chunk-mode dynamic`. Real autoregressive serving with dynamic routing and incremental KV updates remains open (`ADR 0004`).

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

## 4. Key Takeaways & Open Items

- Parameter footprint: removing the `64,000 x 768` BPE embedding table (`49.15M` params) and replacing it with `vocab=256` plus `4+4` `GatedShortConv` byte layers (`14.0M` params) cuts total model size by `28.0%` (`89.6M` vs `124.5M`) for the same `12L x 768d` (`75.5M`) main backbone.
- Clean vs noisy Romanian: `hnet_dynamic` degrades slightly less under `5%` char-swap typos (`+0.1464` vs `+0.1739` delta), while `bpe64k_shortconv` keeps lower absolute loss (`1.1681` vs `1.3135 bpb`) at `444M` bytes. See `results/hnet_2stage/HNET_2STAGE_PREHOOK_REPORT.md` for the deterministic byte pre-normalizer (`cedilla Delta bpb -> +0.0000` on a `26.18M` 2-stage model) and the separate `GB10` simulated step microbenchmark (`498.36 ms` vs `702.75 ms` at `c=16`, random inputs, no text generated).
- Closed vs open items: exact `Delta = 0 B` 200-passage parity, direct BPE mid-UTF8 split measurement, and public `.safetensors` checkpoints (`https://huggingface.co/ursuciprian/rai-hnet-ro-byte-ablation`, CC BY-SA 4.0) are closed; real autoregressive serving with dynamic routing and incremental KV updates remains open. Zero `.pt`/`.bin`/`.safetensors` weights are committed to Git.
