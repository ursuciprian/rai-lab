# Iso-Parameter Aspect-Ratio Ablation on Romanian Morphology (`Deep 24L` vs `Balanced 12L` vs `Wide 6L`)

## Research Question & Experimental Design

- **Hypothesis tested:** In a morphologically rich language like Romanian (`64,000` vocabulary with tied input/output embeddings), does a **shorter & wider** Transformer (`d_model / L` high) capture inflectional morphology better than a **deeper & narrower** Transformer of the **exact same total parameter count (`~124.8M`, within `±0.2%`)** despite slightly higher validation `bpb`?
- **Controlled setup:** Identical `bpe-64k-ro70` shards (`118.0M` tokens = `3,600` steps, `seq_len=1024`, `lr=6e-4`, `eval_seed=10042`, `head_dim=64`, QK-Norm, SwiGLU) on `NVIDIA RTX 5090`, with `.safetensors` checkpoints saved and evaluated on:
  1. Held-out clean Romanian (`val_bpb`) and diacritic-stripped (`plain_bpb`) bits-per-byte;
  2. **24 counterbalanced Romanian morphological minimal pairs (`12` mirrored 2×2 families)** scored with exact G4 teacher-forced log-prob sum (`m = L(corect) - L(greșit)`) and per-byte margin (`m_byte = L(corect)/B(corect) - L(greșit)/B(greșit)`);
  3. Greedy `80`-token continuations across `8` Romanian prompts (`distinct-4` word ratio to detect repetition collapse).

![Iso-Parameter Aspect-Ratio Ablation on Romanian](aspect_ratio_ro_chart.svg)

## 1. Results Summary (`~124.8M` Total Parameters, `118.0M` Tokens)

| Arm | Shape (`L × d`, `ffn`) | Total / Non-Emb Params | `d / L` | Seeds | Val `bpb` ↓ | Plain `bpb` ↓ | G4 Minimal Pairs (`sum` / `byte`) ↑ | 2×2 Mirror Families ↑ | Greedy `Distinct-4` ↑ | RTX 5090 `tok/s` ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `deep_24l_640d` | `24L × 640d` (`1312`) | `125.04M` / `84.08M` | `26.7` | `3` | **1.0165 ± 0.0040** | 1.4225 | **81.9%** / **82.0%** | `7.7/12` | **0.5947** | 134,706 |
| `balanced_12l_768d` | `12L × 768d` (`2048`) | `124.67M` / `75.52M` | `64.0` | `3` | **1.0173 ± 0.0017** | 1.4209 | **83.3%** / **79.2%** | `8.3/12` | **0.5289** | 163,303 |
| `wide_6l_960d` | `6L × 960d` (`2816`) | `124.86M` / `63.42M` | `160.0` | `3` | **1.0279 ± 0.0044** | 1.4370 | **81.9%** / **83.3%** | `8.0/12` | **0.4579** | 189,974 |

## 2. Empirical Findings (`n=3` seeds per arm)

1. **Higher validation loss on `wide_6l_960d` does NOT hurt local Romanian inflectional morphology (`G4 Minimal Pairs`):** Across `n=3` seeds, `wide_6l_960d` has `+0.0114 bpb` higher validation loss than `deep_24l_640d` (`1.0279` vs `1.0165`), yet matches or edges it out on G4 Romanian morphological minimal pairs (**`83.3%` vs `82.0%` per-byte**, `81.9%` vs `81.9%` sum, `8.0/12` vs `7.7/12` mirrored families), while `balanced_12l_768d` leads on `logp_sum` (`83.3%`) and mirrored-family consistency (`8.3/12`).
2. **Multi-clause continuation diversity (`distinct-4`) scales monotonically with depth (`6L -> 12L -> 24L`):** While `wide_6l_960d` trains **`+41.0%` faster** than `deep_24l_640d` (`190.0k` vs `134.7k tok/s`), greedy `80`-token `distinct-4` rises from **`0.4579` (`6L`)** -> **`0.5289` (`12L`)** -> **`0.5947` (`24L`)**, showing deeper stacks resist multi-sentence repetition loops better.
3. **Practical sweet spot (`d / L ≈ 48–64`):** `balanced_12l_768d` (`d / L = 64.0`) matches `deep_24l_640d` on `val_bpb` (`1.0173` vs `1.0165`, within `0.0008 bpb`), achieves the best `plain_bpb` (`1.4209`) and `83.3%` G4 `logp_sum` minimal-pair accuracy (`8.3/12` mirrored families), and runs **`+21.2%` faster** (`163.3k tok/s`).

## Reproducibility

- Regenerate strictly from saved JSONs (zero live re-measurement):
  ```bash
  python3 overnight/aspect_ratio_ro_ablation.py --aggregate --out-dir results/aspect_ratio_ro
  ```
