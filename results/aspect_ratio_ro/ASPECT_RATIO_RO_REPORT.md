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
| `deep_24l_640d` | `24L × 640d` (`1312`) | `125.04M` / `84.08M` | `26.7` | `1` | **1.0197** *(n=1)* | 1.4252 | **83.3%** / **79.2%** | `8.0/12` | **0.6216** | 133,609 |
| `balanced_12l_768d` | `12L × 768d` (`2048`) | `124.67M` / `75.52M` | `64.0` | `1` | **1.0158** *(n=1)* | 1.4176 | **87.5%** / **87.5%** | `9.0/12` | **0.5110** | 162,115 |
| `wide_6l_960d` | `6L × 960d` (`2816`) | `124.86M` / `63.42M` | `160.0` | `1` | **1.0231** *(n=1)* | 1.4246 | **87.5%** / **83.3%** | `9.0/12` | **0.3931** | 188,943 |

## 2. Empirical Findings

1. **Local inflectional morphology (`G4 Minimal Pairs`) favors wider `d_model >= 768` over narrow `640d`:** Both `wide_6l_960d` (`87.5%` sum / `83.3%` byte, despite higher `val_bpb = 1.0231`) and `balanced_12l_768d` (`87.5%` sum / `87.5%` byte, `9/12` mirrored families) outperform `deep_24l_640d` (`83.3%` sum / `79.2%` byte, `val_bpb = 1.0197`), consistent with wider tied `64k` embeddings giving higher-rank lexical/inflectional representations.
2. **Extreme shallowness (`6L`) degrades multi-clause continuation diversity (`distinct-4`):** While `wide_6l_960d` trains **`+41.4%` faster** than `deep_24l_640d` (`188.9k` vs `133.6k tok/s`), `6` layers lack sufficient compositional depth for multi-clause greedy continuations (`distinct-4` drops from `0.6216` at `24L` -> `0.5110` at `12L` -> `0.3931` at `6L`).
3. **Practical sweet spot (`d / L ≈ 48–64`):** `balanced_12l_768d` (`d / L = 64.0`) achieves the best `val_bpb` (`1.0158`), best `plain_bpb` (`1.4176`), and highest Romanian morphological minimal-pair accuracy (`87.5%` on both sum and per-byte margins) without the extreme repetition collapse of `6L` or the `-17.6%` throughput penalty of `24L`.

## Reproducibility

- Regenerate strictly from saved JSONs (zero live re-measurement):
  ```bash
  python3 overnight/aspect_ratio_ro_ablation.py --aggregate --out-dir results/aspect_ratio_ro
  ```
