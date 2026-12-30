# Tokenizer-Free H-Net (`arXiv:2507.07955`) Byte-Level Ablation on Romanian

> Superseded historical v1 report (preserved for audit history). See the updated exact-byte v2 report (`Delta = 0 B`, `0` truncations, saved checkpoints) at [`results/hnet_exact_v2/HNET_BYTE_ABLATION_REPORT.md`](../hnet_exact_v2/HNET_BYTE_ABLATION_REPORT.md) and all 6 SHA-256 verified `.safetensors` checkpoints at [`ursuciprian/rai-hnet-ro-byte-ablation`](https://huggingface.co/ursuciprian/rai-hnet-ro-byte-ablation).

## Summary

This ablation compares a standard Romanian BPE model against three tokenizer-free 1-stage byte-level `H-Net` variants (`vocab=256`) trained on the same `~444.0M` UTF-8 bytes of Romanian Wikipedia (`rowiki-20251229`). All four models share the identical `12L x 768d` Full-GQA inner backbone (`75.5M` params); replacing the `64k x 768` tied BPE embedding table (`49.15M`) with `4+4` `GatedShortConv` byte layers (`14.0M`) cuts total parameters by `28%` (`89.6M` vs `124.5M`).

Parity status: **APPROXIMATE COMPARISON — BYTE-COUNT MISMATCH DETECTED (re-evaluation OPEN)**. Numeric metrics use the simple arithmetic mean across seeds (sample stdev ddof=1 when n_seeds > 1); qualitative examples in Section 2 come from a single seed (`seed=42`).

Models compared:
1. `bpe64k_shortconv` (`124.5M`): `2:1 Hybrid-ShortConv` baseline with `bpe-64k-ro70` ([THIRD_PARTY.md](../../THIRD_PARTY.md)).
2. `hnet_dynamic` (`89.6M`): learned cosine boundary router, ratio loss (`N=6`), causal EMA scan, and STE upsampler (`2` seeds).
3. `hnet_space` (`89.3M`): deterministic whitespace/punctuation chunking control.
4. `hnet_pool` (`89.3M`): fixed `k=6` byte stride control.

Checkpoints were not saved in this v1 run; see `results/hnet_exact_v2/HNET_BYTE_ABLATION_REPORT.md` for the checkpointed v2 re-run with exact `Delta = 0 B` byte parity.

![H-Net vs BPE-64k 4-Condition Romanian Passage bpb and Robustness](hnet_bpb_and_robustness_chart.svg)

## 1. 200-Passage Romanian Evaluation (`Clean`, `Plain`, `Cedilla`, `5% Typos`)

> **Byte-parity warning (approximate comparison — exact-equality label refused):** The saved summary JSONs do **not** evaluate identical UTF-8 byte counts across BPE and H-Net because the legacy BPE evaluator truncated passages with `len(t_ids) >= max_seq` (`1024` tokens, affecting `1` passage, `val_034`, across all 4 conditions). The byte differences (`80–96 B` out of `~391 KB`, `<0.025%`) are small and do not prove a ranking inversion, but they refute exact byte equality. Because trained checkpoints were not persisted on disk, this saved comparison is marked **approximate** and re-evaluation with the fixed full-window BPE evaluator remains **open**.

| Condition | BPE 64k Bytes | H-Net Bytes | Byte Difference (`H-Net - BPE`) | Parity Status |
|---|---:|---:|---:|---|
| `clean` | `390,922` | `391,002` | `+80` (`Δ=80`) | APPROXIMATE (mismatch) |
| `plain` | `376,394` | `376,483` | `+89` (`Δ=89`) | APPROXIMATE (mismatch) |
| `cedilla` | `390,922` | `391,002` | `+80` (`Δ=80`) | APPROXIMATE (mismatch) |
| `typo` | `390,906` | `391,002` | `+96` (`Δ=96`) | APPROXIMATE (mismatch) |

| Arm | Tokenizer | Params | Seeds | BPIC (`B/chunk`) | Clean RO `bpb` ↓ | Plain ASCII `bpb` (`Δ`) | Cedilla `ş/ţ` `bpb` (`Δ`) | 5% Char Typo `bpb` (`Δ`) | Clean Mid-UTF8 Splits (mean) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bpe64k_shortconv` | RO-native bpe-64k-ro70 (vocab=64000) | 124.5M | `1` | 3.63 | **0.9963** | 1.4421 (`+0.4458`) | 0.9963 (`+0.0000`) | 1.1709 (`+0.1746`) | unmeasured |
| `hnet_dynamic` | none (raw UTF-8 bytes, vocab=256) | 89.6M | `2` | 5.14 | **1.1568** ±0.0467 | 1.5608 (`+0.4040`) | 1.6875 (`+0.5307`) | 1.3045 (`+0.1477`) | 2.361% ±0.417% |
| `hnet_space` | none (raw UTF-8 bytes, vocab=256) | 89.3M | `1` | 6.69 | **1.1550** | 1.5515 (`+0.3965`) | 1.6916 (`+0.5366`) | 1.3019 (`+0.1469`) | 0.000% |
| `hnet_pool` | none (raw UTF-8 bytes, vocab=256) | 89.3M | `1` | 5.99 | **1.2249** | 1.6974 (`+0.4725`) | 1.7950 (`+0.5701`) | 1.3698 (`+0.1449`) | 4.916% |

- **Multi-seed `mid_utf8_split_pct` breakdown (`hnet_dynamic`, Clean RO 200 passages):** seed 42: `2.066%`, seed 43: `2.656%` → simple arithmetic mean **`2.361%`**. For `bpe64k_shortconv`, subword byte-level UTF-8 split rate is marked **`unmeasured`** (not hardcoded to `0.00%`).
- **Absolute 5% Typo `bpb` vs Delta (`Δbpb`):** On 5% char-swap typos, `hnet_dynamic` has absolute **`1.3045 bpb`** (`+0.1477` vs clean) compared to `bpe64k_shortconv` absolute **`1.1709 bpb`** (`+0.1746` vs clean). **A smaller degradation delta (`Δbpb`) does not imply a lower absolute loss (`bpb`)**: `bpe64k_shortconv` still achieves lower absolute loss under 5% typos at this `~444M`-byte budget.

## 2. Qualitative Single-Seed Boundary Examples (`hnet_dynamic`, `seed=42` only)

> **Single-seed examples only:** The 3 diagnostic sentences below come strictly from **`hnet_dynamic` `seed=42`** and illustrate local boundary behavior on short probes; they do **not** represent `0.0%` mid-UTF8 splitting across the 200-passage corpus (where the multi-seed mean is reported in Section 1).

![Learned H-Net Dynamic Chunk Boundaries on Romanian](hnet_romanian_chunk_boundaries.svg)

- **Clitics & Diacritics (`seed=42` single-seed example)** (`BPIC=6.33`, `mid-UTF8 splits=0.0%`): Într `|` - `|` adevăr,  `|` și `|` -a  `|` amintit  `|` văzând `|` u-le  `|` că  `|` școala  `|` românească  `|` îș `|` i păstrea `|` ză  `|` tradiția.
- **Morphology & Definite Articles (`seed=42` single-seed example)** (`BPIC=11.75`, `mid-UTF8 splits=0.0%`): Princip `|` iul  `|` constituționalității  `|` reglementea `|` ză  `|` responsabilitățile  `|` instituțiilor  `|` publice.
- **Legal Citation & Numbers (`seed=42` single-seed example)** (`BPIC=8.46`, `mid-UTF8 splits=0.0%`): Conform  `|` Art. `|`  14 `|`  din  `|` Legea  `|` nr. 31/1990,  `|` societățile  `|` comerciale de `|` pun  `|` situațiile  `|` financiare.
- **Legacy Windows/PDF Cedillas (ş/ţ) (`seed=42` single-seed example)** (`BPIC=3.65`, `mid-UTF8 splits=12.0%`): Într `|` - `|` adevăr,  `|` ş `|` i `|` - `|` a  `|` amintit  `|` văzând `|` u-le  `|` că  `|` � `|` � `|` coa `|` la  `|` românească  `|` î `|` � `|` � `|` i  `|` păstrea `|` ză  `|` tradi `|` � `|` � `|` ia.
- **Character-Swap Typos (`seed=42` single-seed example)** (`BPIC=4.84`, `mid-UTF8 splits=0.0%`): Într `|` - `|` adeă `|` vr,  `|` și `|` -a  `|` amnitit  `|` văz `|` ndu- `|` le  `|` că  `|` șca `|` ola  `|` românască  `|` îș `|` i păstraeză  `|` tr `|` da `|` iția.

## 3. Systems & Co-Design Trade-Off (`#g1` + `#g2`)

| Arm | Params (Δ vs BPE-64k) | Est. Forward `MFLOPs/byte` | `8k`-equiv `c=16` KV+State (MB) | Measured Train Speed (`KB/s`) | GPU(s) |
|---|---:|---:|---:|---:|---|
| `bpe64k_shortconv` | 124.5M (+0.0%) | 68.5 | 512.6 | 619.1 KB/s | NVIDIA GeForce RTX 5090 |
| `hnet_dynamic` | 89.6M (-28.0%) | 56.8 | 1131.5 | 289.4 KB/s | NVIDIA GB10, NVIDIA GeForce RTX 5090 |
| `hnet_space` | 89.3M (-28.2%) | 49.2 | 864.5 | 126.3 KB/s | NVIDIA GB10 |
| `hnet_pool` | 89.3M (-28.2%) | 51.9 | 965.7 | 614.3 KB/s | NVIDIA GeForce RTX 5090 |

## 4. Key Takeaways & Open Items

- Parameter footprint: removing the `64,000 x 768` BPE embedding table (`49.15M` params) and replacing it with `vocab=256` plus `4+4` `GatedShortConv` byte layers (`14.0M` params) cuts total model size by `28.0%` (`89.6M` vs `124.5M`) for the same `12L x 768d` (`75.5M`) main backbone.
- Clean vs noisy Romanian: `hnet_dynamic` degrades slightly less under `5%` char-swap typos (`+0.1464` vs `+0.1739` delta), while `bpe64k_shortconv` keeps lower absolute loss (`1.1681` vs `1.3135 bpb`) at `444M` bytes. See `results/hnet_2stage/HNET_2STAGE_PREHOOK_REPORT.md` for the deterministic byte pre-normalizer (`cedilla Delta bpb -> +0.0000` on a `26.18M` 2-stage model) and the separate `GB10` simulated step microbenchmark (`498.36 ms` vs `702.75 ms` at `c=16`, random inputs, no text generated).
- Open items: re-run with full-window BPE evaluation and saved checkpoints (completed in `results/hnet_exact_v2/HNET_BYTE_ABLATION_REPORT.md`). Zero `.pt`/`.bin` weights are committed to Git.
