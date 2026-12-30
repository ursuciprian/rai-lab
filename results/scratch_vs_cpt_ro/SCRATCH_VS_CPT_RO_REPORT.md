# Matched-Compute Ablation: From-Scratch RO-BPE vs. Continued Pretraining (CPT)

## Research Question & Experimental Controls

Under an identical GPU training wall-clock budget (`420s` pure training time on `NVIDIA GeForce RTX 5090`) and identical tokenizer-independent Romanian test bytes (`391,002` clean / `376,483` plain UTF-8 bytes across `200` held-out passages, `0` truncations), this ablation compares training a RO-native `bpe-64k-ro70` model from scratch against continued pretraining (CPT) from open Apache-2.0 checkpoints.

Arms compared: (1) `From-Scratch 125M` (`bpe-64k-ro70`), (2) `SmolLM2-135M` (Apache-2.0, iso-parameter + iso-compute CPT vs Zero-Shot), and (3) `Qwen2.5-0.5B` (Apache-2.0, `4x` larger checkpoint at the same training wall-clock budget vs Zero-Shot).

![Matched-Compute From-Scratch vs Continued Pretraining on Romanian](scratch_vs_cpt_ro_chart.svg)

## 1. Results Table (Exact Tokenizer-Independent UTF-8 `bpb` & G4 Minimal Pairs)

| Arm | Params | Train Time | Tokens Seen | RO Fertility (`tok/w`) | Clean RO `bpb` ↓ | Plain `bpb` ↓ | 5% Typo `bpb` ↓ | G4 RO Minimal Pairs (`sum` / `byte`) ↑ | Train Speed (`RO words/s`) ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **From-Scratch 125M (bpe-64k-ro70)** | `124.5M` | `420s` | `75,071,488` | `1.783` | **1.0449** | 1.4885 | 1.2157 | **18/24 (`75.00%`)** / 18/24 (`75.00%`) | 100,195 |
| **SmolLM2-135M (Zero-Shot 0s)** | `134.5M` | `0s` | `0` | `2.827` | **2.0233** | 2.0672 | 2.1121 | **11/24 (`45.83%`)** / 12/24 (`50.00%`) | n/a |
| **SmolLM2-135M (CPT 420s)** | `134.5M` | `420s` | `36,732,928` | `2.827` | **1.0873** | 1.4842 | 1.2434 | **19/24 (`79.17%`)** / 20/24 (`83.33%`) | 30,909 |
| **Qwen2.5-0.5B (Zero-Shot 0s)** | `494.0M` | `0s` | `0` | `2.386` | **1.4884** | 1.6309 | 1.6034 | **15/24 (`62.50%`)** / 15/24 (`62.50%`) | n/a |
| **Qwen2.5-0.5B (CPT 420s)** | `494.0M` | `421s` | `9,240,576` | `2.386` | **0.9633** | 1.2822 | 1.1119 | **21/24 (`87.50%`)** / 17/24 (`70.83%`) | 9,201 |

## Methodological Notes

- All arms train with FP32 master weights and `bf16` autocast using explicit next-token cross-entropy (`x[t] -> y[t] = arr[t+1]`) for the same `420s` wall-clock budget, and evaluate on identical `200`-passage UTF-8 source byte denominators (`391,002 B` clean/cedilla/typo, `376,483 B` plain, `0` truncations).
- `bpe-64k-ro70` internally normalizes legacy cedillas (`ş/ţ -> ș/ț`) on `198/200` `cedilla` passages; equal source byte length does not imply identical processed text under tokenizer normalization.
- The `24` G4 Romanian minimal pairs come from `12` counterbalanced `2x2` families (`seed=42`, single run) and serve as a directional grammar diagnostic rather than a statistical equivalence proof.

## Reproducibility

- Regenerate strictly from saved JSON (zero live training/inference):
  ```bash
  python3 overnight/scratch_vs_cpt_ro_ablation.py --aggregate --in-json results/scratch_vs_cpt_ro/rtx5090_scratch_vs_cpt.json --out-dir results/scratch_vs_cpt_ro
  ```
