# RAI Overnight Pretraining & Ablations Report

## What Is Tested, Experimental Scope & What This Fixes

- **Task:** End-to-end from-scratch Romanian base-model pretraining baselines (`RAI-42M`, `RAI-100M`, `RAI-300M` on Wikipedia-only `rowiki-20251229`, no SFT / chat alignment) plus controlled iso-article tokenizer ablation and WSD cooldown annealing checks.
- **Why these small base models are run first:** Validates the entire pretraining stack (corpus filtering, `BPE-32k` training, `bf16` + `torch.compile`, WSD schedule, `safetensors` export, multi-seed variance tracking) on homelab Blackwell GPUs before committing cluster hours to `1B–3B`.
- **What this fixes:** Establishes a strict statistical discipline (multi-seed spread checks using the `2× max seed spread` rule; every single-seed run labeled as an observation) and observes that a raw Wikipedia-only base model hallucinates core Romanian facts before controlled WSD cooldown annealing (`results/anneal_dosage_bpe64k_ro70/ANNEAL_DOSAGE_REPORT.md`).

> **CI & Review Status (`AGY_PLAN.md` §2.7):** Automated unit and verifier tests run locally (`tests/` + `evals/rai_eval_sec/`) and via `.github/workflows/ci.yml`. **Status: `unreviewed` — training results await human group review.** `RAI-100M` (as well as `RAI-42M` and `RAI-300M`, trained with the same pipeline) retains the **`unreviewed`** designation.
>
> **Technical Code Review Follow-Up (29 Dec 2026):** An independent technical code review verified parameter counts (`41.95M` / `100.68M` / `304.14M`), token budgets, and loss-to-`nats/byte` arithmetic across all 102 logged checkpoints (plus CPU round-trip and causal invariance on tiny models), while identifying pipeline bugs in `prepare_rowiki.py`, `train_rai100m.py`, and `anneal_rai100m.py` (cache source SHA-256 & missing-source validation, anneal checkpoint selection consistency, pre-write `batch_size`/destination-overwrite validation, exact ByteLevel raw-byte evaluation without `U+FFFD` decoding & explicit EOS semantics, small-batch mix validation, sampler & plain-shard final-window off-by-one, and lexical fact-probe matching). All code issues are patched and covered by offline unit tests for future runs; the historical runs reported below were executed before those patches and remain **`unreviewed`**. Open items: (1) human review of the training pipeline and historical runs, (2) exact raw-byte re-evaluation on saved checkpoints, and (3) multi-seed verification for `RAI-100M` / `RAI-300M`.


![RAI-100M Training Curve](results/overnight/train_curve.svg)
![RAI-300M Training Curve](results/overnight/rai300m_train_curve.svg)
![Iso-Article Tokenizer Ablation](results/overnight/tokenizer_ablation_chart.svg)
![DGX-02 Optimization Graph](results/overnight/dgx02_opt_graph/graph.svg)

---

## 1. Romanian Wikipedia Corpus & Custom Rust BPE-32k (`rowiki-20251229`, CC BY-SA 4.0)

> **Dump date verification:** `results/overnight/rowiki_manifest.json` records `https://dumps.wikimedia.org/other/cirrussearch/20251229/rowiki-20251229-cirrussearch-content.json.gz`. Direct inspection of `https://dumps.wikimedia.org/other/cirrussearch/` confirmed that `20251229/` is the newest CirrusSearch snapshot published at that URL (no 2026 CirrusSearch snapshots are listed there).

| Metric | Observed Value (`results/overnight/rowiki_manifest.json`) |
| --- | ---: |
| Raw articles scanned | `537,900` |
| Dropped (`< 400` chars / `< 1.5%` diacritics) | `90,227` / `69,262` |
| Kept clean Romanian articles | `378,411` (`1.16 GB` UTF-8, `168.0M` words, `40.19M` diacritics) |
| Custom Rust ByteLevel `BPE-32k` train time (5% diacritic-stripped aug) | `40.58 s` (`vocab_size = 32,768`) |
| Held-out Romanian fertility (with diacritics) | `1.625` tokens/word (`4.240` bytes/token) |
| Held-out Romanian fertility (diacritics stripped) | `1.698` tokens/word (`3.916` bytes/token; `+4.51%` delta) |
| Encoded splits (`uint16`) | `train.bin`: `269,796,194` tok (`ce2de509...`) · `val.bin`: `2,964,377` tok (`899ee160...`) · `val_plain.bin`: `3,098,006` tok |

---

## 2. `RAI-100M` Pretraining Summary (`results/overnight/summary.json`, **`unreviewed`**)

| Metric | Observed Value |
| --- | --- |
| Code review status (`AGY_PLAN.md` §2.7) | **`unreviewed`** *(training code not independently reviewed: `train_rai100m.py`, `prepare_rowiki.py`, and `anneal_rai100m.py`)* |
| Model architecture | `12L / 768d / 12Q / 4KV` GQA + Pre-RMSNorm + QK-Norm + RoPE + SwiGLU + Z-loss + weight tying |
| Parameter count | `100,684,032` (`best_model.safetensors`, zero pickle, excluded from Git) |
| Hardware & setup | `dgx-01` (`NVIDIA GB10`), `bf16`, `torch.compile`, `WSD` (`lr=6e-4`), `32,768` tok/step |
| Tokens seen / Steps | `983,040,000` tokens (`30,000` steps ≈ `3.64` epochs) in `5.75 hrs` (`20,714.24 s`) |
| End-to-end average throughput | `47,457` tokens/sec (`983,040,000 / 20,714.24 s`) |
| Final training window throughput | `48,189` tokens/sec *(last logged training window in `summary.json`, excludes earlier ramp/eval overhead)* |
| Pre-cooldown val loss (`step 25,000`, `819.2M` tok) | `0.59328` nats/byte (`val_plain = 0.84556`) |
| Post-cooldown val loss (`step 30,000`, `983.0M` tok) | `0.54861` nats/byte (`0.7915` bits/byte; `val_plain = 0.79078`) |
| Checkpoint SHA-256 (local on `dgx-01`, not in Git) | `cc99dd4143c58c072a459a573e787bf18e50189f15485585e95ab35e99c8db8f` |

- **Sample generations (`results/overnight/samples.jsonl`, step 29k–30k):** fluent Romanian syntax, but factually hallucinates Romania's capital (`New York` / `Bruxelles`) before annealing.

---

## 3. Standardized Scaling Comparison: `42M` vs `100M` vs `300M`

All runs below share the exact same tokenized dataset (`rowiki-20251229`, `BPE-32k`), the exact same validation set (`val.bin`, `2,964,377` tokens), and the exact same effective batch (`8 micro × 4 grad_accum × 1024 seq_len = 32,768 tok/step`). Every point is explicitly labeled **`pre-cooldown`** or **`post-cooldown`**, and compared at **equal token counts**:

| Run | Params | Tok/Step | Batch (`micro×accum×seq`) | Schedule (Peak LR) | Total Tokens (Runtime) | `val_npb` @ `81.92M` tok | `val_npb` @ `524.29M` tok | `val_npb` @ `557.06M` tok | Final Post-Cooldown `val_npb` (`val_plain_npb`) | Committed File |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---|
| `RAI-42M` (`t1-baseline-wsd-lr8e4`, `dgx-02`) | `41.95M` | `32,768` | `8×4×1024` | `WSD` (`8e-4`) | `81.92M` (`2,500` steps) | `0.70590` *(post-cooldown)* | — | — | `0.70590` (`1.01537`) | `results/overnight/dgx02_opt_graph/ledger.jsonl` |
| `RAI-100M` (`dgx-01`, GB10) | `100.68M` | `32,768` | `8×4×1024` | `WSD` (`6e-4`) | `983.04M` (`30,000` steps, `5.75 h`) | `0.70875` *(pre-cooldown)* | `0.60479` *(pre-cooldown)* | `0.60236` *(pre-cooldown)* | `0.54861` (`0.79078`, `0.7915` bpb) | `results/overnight/metrics.jsonl` |
| `RAI-300M` (`gen-ai-rtx-01`, RTX 5090) | `304.14M` | `32,768` | `8×4×1024` | `WSD` (`4e-4`) | `655.36M` (`20,000` steps, `2.77 h`) | `0.68936` *(pre-cooldown)* | `0.57533` *(pre-cooldown)* | `0.57250` *(pre-cooldown)* | **`0.53453`** (`0.77531`, `0.7712` bpb) | `results/overnight/rai300m_summary.json` |

> **Observations (single seed, unequal final token budgets):**
> - **Matched-budget comparison (`step 17,000` = `557.06M` tok, pre-cooldown for both):** immediately before `RAI-300M` begins WSD decay, `RAI-300M` (`0.57250`) is `-0.02986` nats/byte lower than `RAI-100M` (`0.60236`).
> - **Final post-cooldown checkpoints (unequal budgets — do not treat as iso-token):** `RAI-300M` (`0.53453` nats/byte at `655.36M` tok / `20,000` steps, `2.77 h`, SHA-256 `7dd2e02d...`, `results/overnight/rai300m_train_curve.svg`) vs `RAI-100M` (`0.54861` at `983.04M` tok / `30,000` steps, `5.75 h`) differ in both parameter count (`3.0×`) and final token budget (`33%` fewer tokens on `300M`). Both `100M` and `300M` runs are single-seed observations and use split-average `bytes_per_token` rather than post-patch exact raw-byte evaluation (`evaluate_split_exact_bytes`).

---

## 4. `dgx-02` Architecture & Schedule Ablations + 3-Seed Baseline Spread

Raw files committed: `results/overnight/dgx02_opt_graph/ledger.jsonl` (`8/8` trials), `baseline_3seed_spread.json` (`seeds = 42, 43, 44`), `best.json`, and `graph.svg`.

### 3-Seed Baseline Spread (`t1-baseline-wsd-lr8e4`, `41.95M` params, `81.92M` tokens)

| Seed | `val_npb` (post-cooldown) | `val_plain_npb` | Runtime | Checkpoint SHA-256 (local) |
|---:|---:|---:|---:|---|
| `42` | `0.70590` | `1.01537` | `887.89 s` | `fd1c6632...` |
| `43` | `0.70583` | `1.01379` | `891.33 s` | `9a449095...` |
| `44` | `0.72342` | `1.00077` | `872.04 s` | `efc0b5c7...` |
| **Summary** | **Mean `0.71172`** (`min 0.70583` – `max 0.72342`) | **Mean `1.00998`** (`spread 0.01460`) | — | **`spread = 0.01759` · `2 × spread = 0.03518`** |

> **Verdict (statistical gate):** Across `3` seeds, baseline `val_npb` spread is **`0.01759`** (`2 × spread = 0.03518`). **Every single iso-parameter `41.95M` trial below (`T2`, `T3`, `T4`, `T7`) differs from the 3-seed baseline mean by `<= 0.01144` — strictly inside `2 × spread`.** Consequently, **all four single-seed recipe claims (`WSD vs Cosine`, `LR 1.2e-3 vs 8e-4`, `QK-Norm vs none`, `ctx 1024 vs 2048`) are formally dropped as unvalidated at this scale.** Trials with larger parameter counts (`54.5M`, `56.4M`, `100.7M`) and token budgets (`131.1M` tok) are separated below and are **not** iso-parameter recipe wins.
> **Validation-seed caveat:** These historical `dgx-02` and `tokenizer_ablation` runs drew `25 × 8 × 1024 = 204.8k` validation tokens using `seed + 100`, which mixes a small validation-subsample component into the reported seed spread. `train_rai100m.py` (`--eval-seed 10042`) and `tokenizer_ablation_rtx.py` now decouple validation sampling from `--seed` for all future runs.

### Iso-Parameter `41.95M` Trials (`81.92M` tokens, compared against 3-seed baseline mean `0.71172`, `2 × spread = 0.03518`)

| Trial | Label | Params | `seq_len` | Schedule | LR | QK-Norm | `val_npb` (post-cooldown) | `Δ` vs 3-Seed Mean | Exceeds `2 × spread`? |
|---:|---|---:|---:|---|---:|---|---:|---:|---|
| T1 (3-seed) | `t1-baseline-wsd-lr8e4` | `41.95M` | `1024` | `wsd` | `8e-4` | `true` | `0.71172` *(range `0.70583–0.72342`)* | `0.00000` | baseline |
| T2 | `t2-cosine-lr8e4` | `41.95M` | `1024` | `cosine` | `8e-4` | `true` | `0.72132` | `+0.00960` | **No** *(within noise)* |
| T3 | `t3-wsd-lr12e4` | `41.95M` | `1024` | `wsd` | `1.2e-3` | `true` | `0.70028` | `-0.01144` | **No** *(within noise)* |
| T4 | `t4-no-qknorm-ablation` | `41.95M` | `1024` | `wsd` | `8e-4` | `false` | `0.70991` | `-0.00181` | **No** *(within noise)* |
| T7 | `t7-ctx2048-wsd` | `41.95M` | `2048` | `wsd` | `8e-4` | `true` | `0.71226` | `+0.00054` | **No** *(within noise)* |

### Larger Parameter-Count Trials (`54.5M–56.4M`, `81.92M` tokens, NOT iso-parameter)

| Trial | Label | Params | Architecture | Schedule | LR | `val_npb` (post-cooldown) | `val_plain_npb` |
|---:|---|---:|---|---|---:|---:|---:|
| T5 | `t5-deep12L-narrow512` | `54.54M` | `12L / 512d` | `wsd` | `7e-4` | `0.69653` | `1.00449` |
| T6 | `t6-wide640-8L` | `56.37M` | `8L / 640d` | `wsd` | `7e-4` | `0.69710` | `1.00863` |

### Larger Parameter-Count & Longer-Budget Trial (`100.68M` params, `131.07M` tokens, NOT comparable to T1–T7)

| Trial | Label | Params | Architecture | Tokens (`steps`) | Schedule (`wd`) | LR | `val_npb` (post-cooldown) | `val_plain_npb` |
|---:|---|---:|---|---:|---|---:|---:|---:|
| T8 | `t8-rai100m-long-wd015` | `100.68M` | `12L / 768d` | `131.07M` (`4,000`) | `wsd` (`0.15`) | `6e-4` | `0.64108` | `0.92063` |

---

## 5. Iso-Article Tokenizer Ablation + 3-Seed Top-2 Check

Raw files committed: `results/overnight/tokenizer_ablation_report.json` and `results/overnight/tokenizer_ablation_chart.svg` (`gen-ai-rtx-01`, `RTX 5090`, `overnight/tokenizer_ablation_rtx.py`).

- **Protocol (confound fixed):** All `4` tokenizers were trained on the **exact same `60,000` Romanian Wikipedia articles** (`4,000` held-out validation articles), fixing the earlier `374,411 vs 60,000` corpus mismatch. Downstream runs train `1,200` steps (`39.32M` tokens, identical `25.18M` non-embedding body). The top `2` candidates on `seed=42` (`bpe_64k_aug5`, `bpe_32k_noaug`) were repeated across **`3` seeds (`42, 43, 44`)**.

| Candidate | Vocab | Total Params *(Body)* | Held-Out Fertility (`tok/word`) | Strip Penalty | Seeds | `val_npb` Mean (`min–max`, `spread`) | `val_plain_npb` Mean | Speed (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bpe_64k_aug5` | `64,512` | **`58.21M`** *(`25.18M`)* | **`1.519`** (`4.535` B/tok) | **`+4.00%`** | `3` | `0.78373` (`0.77939–0.78803`, `spread 0.00864`) | `1.10802` | `282.6k` |
| `bpe_32k_noaug` | `32,768` | `41.95M` *(`25.18M`)* | `1.626` (`4.237` B/tok) | `+7.61%` | `3` | `0.79132` (`0.77833–0.80568`, `spread 0.02735`) | `1.10701` | `386.6k` |
| `bpe_32k_aug5` | `32,768` | `41.95M` *(`25.18M`)* | `1.627` (`4.234` B/tok) | `+4.62%` | `1` | `0.79368` *(single-seed observation)* | `1.11983` | `318.7k` |
| `unigram_32k_aug5` | `32,768` | `41.95M` *(`25.18M`)* | `1.612` (`4.273` B/tok) | `+5.32%` | `1` | `0.80454` *(single-seed observation)* | `1.11565` | `386.7k` |

- **Verdict (statistical gate):**
  1. **Confound removed:** Once trained on the identical `60,000` articles, `bpe_32k_aug5` (`0.79368`) no longer leads `bpe_32k_noaug` (`0.78994` on `seed=42`), confirming the earlier lead came from the `374k vs 60k` training-corpus mismatch.
  2. **No validated downstream loss winner between top-2:** `|mean(bpe_64k_aug5) - mean(bpe_32k_noaug)| = 0.00759` nats/byte, which is **strictly inside `2 × max_seed_spread = 0.05470`** (`gap_exceeds_2x_spread = false`). Note also that `bpe_64k_aug5` carries **`+16.25M` extra embedding parameters** (`58.21M` vs `41.95M` total) and runs ~27% slower at `42M–58M` scale (`283k` vs `387k tok/s`).
  3. **Deterministic intrinsic differences:** `bpe_64k_aug5` compresses Romanian to `1.519` tok/word (`4.535` bytes/tok vs `4.237` for `32k`), and `5%` diacritic-stripped augmentation lowers the diacritic-stripping fertility penalty from `+7.61%` (`bpe_32k_noaug`) to `+4.62%` (`bpe_32k_aug5`) / `+4.00%` (`bpe_64k_aug5`).

---

## 6. WSD Annealing & 61-Fact Held-Out Evaluation

![RAI-100M WSD Annealing Curve](results/overnight/anneal_curve.svg)

- Raw file committed: `results/overnight/anneal_report.json` (`800` steps / `26.21M` tokens mixing `62.5%` general `train.bin`, `25%` diacritic-stripped `train.bin`, and `12.5%` `81` Romanian Wikipedia core articles with `0` overlap against `val.bin`).
- **Validation loss observation (single seed):**
  - `val_plain_nats_per_byte`: `0.79078 -> 0.66062` (`-0.13016`)
  - `val_nats_per_byte`: `0.54861 -> 0.55226` (`+0.00365`)
- **Factual probes — *after fine-tuning on these facts*:** The 16 factual completion probes in `results/overnight/anneal_report.json` (including Romania's capital `București`) can be answered directly from the 81 Wikipedia articles included in the annealing mix (`București`, `România`, `Banca Națională a României`, `112`, etc.). Accordingly, the `9/16 -> 10/16` change is **not** reported as a generalization improvement.
- **Strictly held-out Romanian factual check (`overnight/eval_anneal_heldout.py`, `results/overnight/anneal_heldout_report.json`):**
  - Scanned all `81` annealing articles against `108` candidate Romanian factual prompts (monasteries, fortresses, caves, dams, mountain peaks, literary authors, scientists, artists, battles). `47` candidates with any article-level co-occurrence were excluded, leaving **`61` strictly disjoint facts (`122` probes: `61` with diacritics + `61` plain)** with **zero article-level co-occurrence** across all `81` annealing articles.
  - Result on `RAI-100M` (`before SHA-256 cc99dd41...` → `after SHA-256 e886d0f0...`): **`BEFORE 21/122 (ro 11/61, plain 10/61)` → `AFTER 21/122 (ro 12/61, plain 9/61)`** — zero net catastrophic forgetting on unseen facts and zero generalization gain to facts outside the annealing mix.

---

## 7. GraphRAG Status (Internal Self-Check Only)

- Committed script & output: `kg/eval_graphrag.py` and `results/ro_kg/graphrag_eval_results.json` (all `17` 2-hop items).
- Because the 17 questions and gold answers were generated from the same original 36-node KG authored in this repository, this run (`3/17` no-RAG vs `17/17` with KG context, `16/17` plain) is kept strictly as an **internal retrieval sanity-check** and is **not** presented as a benchmark result or showcase claim.

---

## 8. Committed Artifacts Under `results/overnight/`
- `results/overnight/summary.json`, `metrics.jsonl`, `samples.jsonl`, `train_curve.svg`, `rowiki_manifest.json`
- `results/overnight/rai300m_summary.json`, `rai300m_metrics_snapshot.jsonl`, `rai300m_samples.jsonl`, `rai300m_train_curve.svg`
- `results/overnight/anneal_report.json`, `anneal_metrics.jsonl`, `anneal_curve.svg`, `anneal_heldout_report.json`
- `results/overnight/dgx02_opt_graph/ledger.jsonl`, `best.json`, `graph.svg`, `baseline_3seed_spread.json`
- `results/overnight/tokenizer_ablation_report.json`, `tokenizer_ablation_chart.svg`
