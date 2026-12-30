# Iso-Parameter Aspect-Ratio Ablation on Romanian Morphology (`Deep 24L` vs `Balanced 12L` vs `d/L=128 8L` vs `Wide 6L`)

## Research Question & Experimental Design

- **Hypothesis tested:** Under a fixed **total** parameter budget (`~124.3M–125.0M`, within `±0.35%`) with a `64,000`-token tied embedding table, how do deeper/narrower vs shorter/wider Transformer shapes compare on Romanian held-out `bpb`, inflectional minimal pairs, greedy continuation diversity, and RTX 5090 training throughput?
- **Non-embedding parameter confounding (explicit design caveat):** Holding **total** tied-embedding parameters fixed while widening `d_model` (`640 → 768 → 960 → 1024`) shifts a larger share of parameters into the `64k × d_model` embedding matrix (`40.96M → 49.15M → 61.44M → 65.54M`), leaving fewer **non-embedding backbone parameters** (`84.08M` for `24L×640d`, `75.51M` for `12L×768d`, `63.42M` for `6L×960d`, and `58.74M` for `8L×1024d`). Consequently, observed differences reflect **both depth/width aspect ratio (`L`, `d/L`) and non-embedding backbone capacity**, not depth alone.
- **Controlled setup:** Identical `bpe-64k-ro70` shards (`118.0M` tokens = `3,600` steps, `seq_len=1024`, `lr=6e-4`, `eval_seed=10042`, `head_dim=64`, QK-Norm, SwiGLU) on `NVIDIA RTX 5090`, with `.safetensors` checkpoints saved and evaluated on:
  1. Held-out clean Romanian (`val_bpb`) and diacritic-stripped (`plain_bpb`) bits-per-byte;
  2. **24 counterbalanced Romanian morphological minimal pairs (`12` mirrored 2×2 families)** scored with exact G4 teacher-forced log-prob sum (`m = L(corect) - L(greșit)`) and per-byte margin (`m_byte = L(corect)/B(corect) - L(greșit)/B(greșit)`), aggregated from raw numerator sums before rounding;
  3. Greedy `80`-token continuations across `8` Romanian prompts (`distinct-4` word ratio to detect repetition collapse).

![Iso-Parameter Aspect-Ratio Ablation on Romanian](aspect_ratio_ro_chart.svg)

## 1. Results Summary (`~124.7M` Total Parameters, `118.0M` Tokens)

| Arm | Shape (`L × d`, `ffn`) | Total / Non-Emb Params | `d / L` | Seeds | Val `bpb` ↓ | Plain `bpb` ↓ | G4 Minimal Pairs (`sum` / `byte`, exact counts) ↑ | 2×2 Mirror Families ↑ | Greedy `Distinct-4` ↑ | RTX 5090 `tok/s` ↑ |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `deep_24l_640d` | `24L × 640d` (`1312`) | `125.04M` / `84.08M` | `26.7` | `3` | **1.0165 ± 0.0040** | 1.4225 | **59/72 (`81.94%`)** / **59/72 (`81.94%`)** | `23/36` (7.67/12) | **0.5947** | 134,706 |
| `balanced_12l_768d` | `12L × 768d` (`2048`) | `124.67M` / `75.52M` | `64.0` | `3` | **1.0173 ± 0.0017** | 1.4209 | **60/72 (`83.33%`)** / **57/72 (`79.17%`)** | `25/36` (8.33/12) | **0.5289** | 163,303 |
| `aspect128_8l_1024d` | `8L × 1024d` (`1536`) | `124.27M` / `58.74M` | `128.0` | `3` | **1.0257 ± 0.0023** | 1.4295 | **61/72 (`84.72%`)** / **59/72 (`81.94%`)** | `25/36` (8.33/12) | **0.5638** | 176,403 |
| `wide_6l_960d` | `6L × 960d` (`2816`) | `124.86M` / `63.42M` | `160.0` | `3` | **1.0279 ± 0.0044** | 1.4370 | **59/72 (`81.94%`)** / **60/72 (`83.33%`)** | `24/36` (8.00/12) | **0.4579** | 189,974 |

## 2. Empirical Observations (`n=3` seeds per arm)

1. G4 Romanian Minimal Pairs (no equivalence claim): aggregating raw numerators before rounding across `n=3` seeds (`72` total evaluations from 12 repeated `2x2` families), `deep_24l_640d` scores `59/72` (`81.94%`) sum / `59/72` (`81.94%`) per-byte, `balanced_12l_768d` scores `60/72` (`83.33%`) sum / `57/72` (`79.17%`) per-byte, and `wide_6l_960d` scores `59/72` (`81.94%`) sum / `60/72` (`83.33%`) per-byte, while `aspect128_8l_1024d` scores `61/72` (`84.72%`) sum / `59/72` (`81.94%`) per-byte. Across all arms, totals fall inside `57-61/72`, and a single arm (`8L x 1024d`) varies from `18/24` to `23/24` across seeds. Because the same 12 families repeat across seeds and within-arm seed spread exceeds inter-arm gaps, this spread does not demonstrate statistical equivalence or order the arms on morphology.
2. Validation `bpb` ordering and architectural confounds: observed mean `val_bpb` rank order (best to worst) is `deep_24l_640d` (`1.0165`, non-emb `84.08M`) < `balanced_12l_768d` (`1.0173`, non-emb `75.52M`) < `aspect128_8l_1024d` (`1.0257`, non-emb `58.74M`) < `wide_6l_960d` (`1.0279`, non-emb `63.42M`). Mean `val_bpb` decreases monotonically with layer depth `L`. Mean `val_bpb` is non-monotonic in non-embedding parameter count as well. The `~0.01 bpb` gap between `24L/12L` (`1.0165 / 1.0173`) and `8L/6L` (`1.0257 / 1.0279`) is comparable to within-arm seed range (up to `0.0086` on `wide_6l_960d`), so it is a directional tendency rather than a confirmed separation. Two confounds vary alongside `d/L` under fixed total tied-embedding parameters (`64k` vocab): non-embedding parameters drop from `84.08M` (`24L x 640d`) to `63.42M` (`6L x 960d`) and `58.74M` (`8L x 1024d`), and the `FFN/d` ratio shifts across arms (`2.67x` on `24L` and `12L`, `1.50x` on `8L`, `2.93x` on `6L`). Isolating `d/L` requires an iso-non-embedding, fixed-`FFN/d` control.
3. Greedy `distinct-4` variance and training throughput: ordered by `L`, greedy `80`-token `distinct-4` means are `6L`: `0.4579` → `8L`: `0.5638` → `12L`: `0.5289` → `24L`: `0.5947` (non-monotonic in `L` on sample means), but within-arm per-seed `distinct-4` spans up to `0.24` (for example `0.37` to `0.61` on `wide_6l_960d`), which exceeds inter-arm mean differences and prevents ordering arms by lexical diversity. Training throughput separates cleanly above seed noise on `RTX 5090`: `6L`: `190.0k tok/s` → `8L`: `176.4k tok/s` → `12L`: `163.3k tok/s` → `24L`: `134.7k tok/s` (fewer layers train faster).

## Reproducibility

- Regenerate strictly from saved JSONs (zero live re-measurement):
  ```bash
  python3 overnight/aspect_ratio_ro_ablation.py --aggregate --out-dir results/aspect_ratio_ro
  ```
