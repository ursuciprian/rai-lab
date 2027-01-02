# Romanian AI Initiative (RAI) — Reference Open-Source Stack & Sprint 01 Technical Proposal (v2 Empirical Edition)

**Date:** 2026-12-29 *(v2 — updated with Sprint 01 empirical benchmarks across `2× NVIDIA GB10`, `RTX 5090`, and `ADRs 0001–0004`)*  
**Scope:** Concrete, vendor-neutral, open-source 2026–2027 reference engineering stack bridging **G1–G6**, grounded in reproducible measurements (`ursuciprian/rai-lab`) ahead of the **4 January 2027** community meeting and **20 January 2027** architecture freeze.

---

## 1. Working-Group Reconciliation & Reference Tooling Anchor (`G1–G6` / `02–07`)

| Framework / Discord | Sheet Department | Empirical Sprint 01 Artifact (`rai-lab`) | 2026–2027 Reference Tooling Anchor |
| --- | --- | --- | --- |
| **G1 Model** (`#g1`) | `02 Foundation Model Research` | `results/arch_proxy_bpe64k_ro70/`, `results/ro_ud_swa/`, `overnight/hnet_byte_ablation.py`, [THIRD_PARTY.md](THIRD_PARTY.md), [ADR 0001](docs/adr/0001-hybrid-shortconv-swa-backbone.md), [ADR 0004](docs/adr/0004-tokenizer-free-hnet-byte-ablation.md) | **Hybrid `GatedShortConv` (LFM3) / `3:1 SWA` (Mellum2.1) + `Full-GQA`**, `Sparse-MoE`, `H-Net` (`arXiv:2507.07955`), **TorchTitan (FSDP2, `bf16`/`fp8`, `torch.compile`)**, `WSD` + `Muon / AdamW` |
| **G2 Data & Tokenizer** (`#g2`) | `03 Data, NLP & Tokenizer` | `results/tokenizer_bakeoff_g2/`, `results/vocab_choice/`, `results/sft_gate/`, [ADR 0002](docs/adr/0002-romanian-vocabulary-and-cedilla-normalizer.md) | **Datatrove / NeMo Curator** + Parquet/LakeFS + **Rust HF `tokenizers`** (`64k–96k` RO-native BPE + mandatory `NFC + ş/ţ→ș/ț` normalizer) + **5-Gate SFT Quality/PII/Contamination Gate** |
| **G3 Compute** (`#g3`) | `04 HPC & Distributed Training` | `results/inference_opt/`, `benchmarks/b200_scaling_calc.py`, `infra/` | **Slurm / `torchrun`** + **NVIDIA DCGM Exporter + Prometheus + Grafana** + **MinIO/S3 (`safetensors` + DCP)** |
| **G4 Evaluation** (`#g4`) | `05 Evaluation & Benchmarking` | `results/rai_eval_sec/`, `results/diacritics/`, `results/ro_embeddings/` | **OpenLLM-Ro `lm-evaluation-harness`** + **LightEval** + `rai-eval-sec` (`100` probes × `3` runs) + `rai-diacritics-108` + **96-Passage Hard-Negative RO RAG (`mE5-large-instruct`)** |
| **G5 Platform, Security, Apps** (`#g5`) | `06 Inference & AI Applications` | [rai-gateway](https://github.com/ursuciprian/rai-gateway), `demo/arena.py`, `evals/rai_eval_sec/guardrail.py`, [ADR 0003](docs/adr/0003-blackwell-fp8-serving-and-streaming-pii-guardrail.md) | **vLLM / SGLang / DeepInfer** (`FP8`, Prefix Caching, MTP), **59 µs Streaming Romanian PII Guardrail**, GitHub Actions CI, `safetensors`-only policy |
| **G6 Language, Licences, AI Act** (`#g6`) | `07 Governance, Legal & Security` | `results/rai_eval_sec/ablation/`, `results/sft_gate/`, `evals/rai_eval_sec/guardrail.py` | 3-party CC BY 4.0 SFT review, EU AI Act synthetic PII redaction verification, explicit provenance & license ledger |

---

## 2. Observability & Experiment Tracking (Zero Vendor Lock-In)

1. **Always-on immutable ground truth:** Every run writes local `metrics.jsonl` + `manifest.json` (commit SHA, dataset SHA-256, decoupled `--eval-seed`, hardware, wall-clock throughput) so runs remain auditable offline (`trackers/sota_tracker.py`).
2. **Training curves & dashboards:** Self-hosted **Trackio / Aim** or public **W&B** for live runs, paired with deterministic XML-validated SVG charts committed in `results/` (`benchmarks/render_report_charts.py`).
3. **Hardware telemetry:** **NVIDIA DCGM Exporter → Prometheus → Grafana** (`infra/docker-compose.observability.yml`) tracking SM utilization, memory bandwidth, thermals, power, and real MFU across both local Blackwell nodes and future EuroHPC/B200 clusters.
4. **Artifact security:** PyTorch **DCP** during distributed training and **`safetensors`** (`weights_only=True` / zero pickle) for all shared checkpoints.

---

## 3. G1 (`02`) Architecture Co-Design — Hybrid `ShortConv`/`SWA`, `Sparse-MoE` & Tokenizer-Free `H-Net`

![Matched-Compute Architecture Proxy Comparison](results/arch_proxy_bpe64k_ro70/arch_proxy_chart.svg)

![UD Romanian Syntactic Dependency Distance and Optimal SWA Window](results/ro_ud_swa/ro_ud_swa_chart.svg)

Instead of defaulting blindly to an expensive `12/12` full-attention dense Transformer, our Sprint 01 empirical blueprint tests **tokenizer–architecture co-design** directly on Romanian (`bpe-64k-ro70`, see [THIRD_PARTY.md](THIRD_PARTY.md), cuts Romanian token count by **`-40.4%` to `-43.1%`** vs `Llama-3.1`/`Qwen3`, reducing quadratic prefill compute by **`-64.5%` to `-67.6%`** and expanding a `W=256` SWA window to `~9–10` full Romanian sentences):

- **Primary Reference Candidate — LFM3-Style `2:1 Hybrid-ShortConv + Full-GQA` ([ADR 0001](docs/adr/0001-hybrid-shortconv-swa-backbone.md), Proposed):**
  - Interleaves 2 strictly causal `GatedShortConv(k=4)` layers with 1 `Full-GQA` (`12Q/4KV`, `QK-Norm`, `RoPE`, `SwiGLU`, `Z-loss=1e-4`) layer.
  - Across `n=3` seeds (`42, 43, 44`, `118.0M` tok on `RTX 5090`), reaches **`1.0090 ± 0.0015 bpb`** (`-0.0097` vs `Dense-GQA` `1.0187 ± 0.0035`; all 3 seeds separate, though below the uniform `2 × max_spread = 0.0134 bpb` loss gate at `118M` tokens, where rankings may change with longer training), **`+10%` faster training throughput (`172–174k tok/s`)**, **`-66.6%` KV-cache VRAM** at `8k` (`512.6 MB` vs `1,536 MB` Dense `c=16`), and **`1.60×–2.68×` faster `8k` decode TPOT** on Blackwell (`GB10` & `RTX 5090`).
- **Secondary Reference Candidate — Mellum2.1-Style `3:1 Hybrid-SWA + Full-GQA`:**
  - Grounded in `UD_Romanian-RRT` (`9,524` sentences, `208,940` syntactic dependency arcs, `results/ro_ud_swa/RO_UD_SWA_REPORT.md`): on RO-native `64k–96k` BPE, `p99` syntactic arc distance is **`28–30` tokens** (`W=64` covers `99.95%` of arcs; `W=128` covers `100.00%`). On `RTX 5090`: `W=256` reaches `1.0175 ± 0.0016 bpb` (`n=3` seeds, `-72.7%` KV, `3.10×` faster `GB10` `c=16` decode), with single-seed (`n=1, seed=42`) observations at `W=64` (`1.0131 bpb`) and `W=128` (`1.0107 bpb`, `-73.8%` KV).
- **Sparse MoE (`8E top-2`) Consumer Trade-Off (`n=1, seed=42`):**
  - Single-seed observation at iso-active `124.7M` (`294.6M` total vs `124.7M` Dense): `1.0035 bpb` (`n=1, seed=42`), trading `2.36×` higher weight VRAM (`561.9 MB` vs `237.5 MB`), `2.17×` slower training (`79.3k` vs `172.2k tok/s`), and slower consumer `c=1` decode (`7.17 ms/tok` `GB10` / `6.82 ms/tok` `RTX 5090` at `8k`).
- **Tokenizer-Free Frontier Track — `H-Net` Dynamic Chunking (`arXiv:2507.07955`, [ADR 0004](docs/adr/0004-tokenizer-free-hnet-byte-ablation.md), Proposed / Open):**
  - Proxy study across 4 (`444.0M` UTF-8 bytes) arms (`results/hnet_byte_ablation/HNET_BYTE_ABLATION_REPORT.md`, **approximate** BPE vs H-Net comparison due to `1` truncated BPE passage `val_034` causing `80–96 B` differences; windowed re-evaluation open): eliminating the `49.15M` BPE embedding table cuts total parameters by **`-28.0%`** (`89.6M` vs `124.5M`); `bpe64k_shortconv` achieves lower absolute loss on both clean RO (`0.9963 bpb`) and 5% char-swap typos (`1.1709 bpb`, `+0.1746 Δbpb`), while `hnet_dynamic (6)-DC` (`1.1568 ± 0.0467 bpb` clean, `1.3045 bpb` typo, `+0.1477 Δbpb`, `2` seeds) beats fixed-stride `hnet_pool` (`1.2249 bpb`) with **`2.361%`** mean mid-UTF8 splits (`s42=2.066%`, `s43=2.656%`; BPE `unmeasured`). In `results/hnet_2stage/HNET_2STAGE_PREHOOK_REPORT.md`, `ro_nfc_cedilla_normalize_bytes` eliminates legacy cedilla byte shift on a separate `26.18M` 2-stage model (`+0.4606 → +0.0000 Δbpb`), and a separate `NVIDIA GB10` simulated ~125M fixed-cadence step microbenchmark (random inputs, no text generated) observes `498.36 ms` vs `702.75 ms` at `c=16` (`+41.0%` estimated rate difference for simulated ops; real serving remains open, keeping `ADR 0004` Proposed / Open).
- **Training Recipe at `1B–3B+` Scale:** **TorchTitan (`FSDP2` + `torch.compile` + `bf16`/`fp8`)**, **WSD (Warmup–Stable–Decay)** LR schedule for branchable annealing (`results/anneal_dosage_bpe64k_ro70/`), and controlled **Muon vs Fused AdamW** ablations (`Issue #4`).

---

## 4. G2 (`03`) Data, Normalizer & Tokenizer Co-Design

![Romanian 10-Candidate Tokenizer Fertility Bake-Off](results/tokenizer_bakeoff_g2/tokenizer_bakeoff_g2_chart.svg)

![Blackwell Vocab Choice (64k-256k)](results/vocab_choice/vocab_choice_chart.svg)

1. **Vocabulary & Normalizer Lock ([ADR 0002](docs/adr/0002-romanian-vocabulary-and-cedilla-normalizer.md)):**
   - Across 4 Romanian domains (`results/tokenizer_bakeoff_g2/RO_TOKENIZER_BAKEOFF_G2_REPORT.md`), RO-native `64k–96k` BPE (`1.28–1.34 tok/w`, clitics `2.40–2.53`) beats `Salamandra-2B 256k` (`1.612 tok/w`, `-38.8%` slower RO training `words/s` on `GB10` at `1B` due to `256k` `lm_head` cost), `Gemma-2` (`1.840`), `Mistral-Tekken` (`1.936`), `Llama-3.1` (`2.232`), and `Qwen3` (`2.247`).
   - **Mandatory `tokenizer.json` Normalizer Rule:** Every shipped tokenizer MUST embed `NFC + Replace(ş→ș, Ş→Ș, ţ→ț, Ţ→Ț)` inside `tokenizer.json` itself (fixing `neurograf-80k`'s `+89.8%` cedilla token inflation to `+0.0%` with zero retraining).
2. **Hard Provenance & 5-Gate SFT Pipeline (`pipeline/sft_quality_gate.py`):**
   - Every corpus source requires explicit license/attribution tracking (`FineWeb-2 RO` ODC-BY, `Fulg`, `Wikipedia RO` CC BY-SA 4.0, EU EUR-Lex/Europarl; `UD_Romanian-RRT` used strictly for structural/syntactic analysis and excluded from raw redistribution).
   - Automated 5-gate SFT curation checks schema/turn alternation, NFC + cedilla/mojibake orthography, exact + 5-gram Jaccard near-dedup, Romanian PII scrubbing (`guardrail.py`), and contamination against `316` indexed `rai-eval-sec` + `pairs_108` prompts.

---

## 5. G3 (`04`) Compute, Telemetry & Blackwell Cost Realism

![Dual-Spark Distributed Optimization Graph](results/dual_spark_graph/dual_spark_graph.svg)

- **Empirical Blackwell Baselines:**
  - `2× NVIDIA DGX Spark GB10` (`256 GB` unified memory) + `NVIDIA GeForce RTX 5090 (32 GB GDDR7)`: validated `2.78×` `torch.compile` speedup on `RAI-100M` (`46.8k tok/s` GB10), `RAI-300M` (`655M` tok in `2.77 h` RTX 5090), and `174k tok/s` on `125M` `Hybrid-ShortConv`.
  - Analytical `H100 vs B200` scaling calculator (`benchmarks/b200_scaling_calc.py`) anchors cluster sizing conservatively at `20–35%` MFU for `<1B` models and `38–48%` MFU for `3B–8B` packed FSDP2 runs.
- **Policy:** No `>=1B` run launches without passing a `125M` 3-seed proxy gate, strict causal-invariance check (`max_diff = 0.00e+00`), and live `DCGM + Prometheus + Grafana` telemetry.

---

## 6. G4 (`05`) Independent Evaluation & Romanian RAG Standards

![RAI-Eval-Sec 7-Model Leaderboard](results/rai_eval_sec/leaderboard.svg)

- **Multi-Run Security & Identity Benchmark (`evals/rai_eval_sec/`):** `100` original probes authored in this repository (`98` rule-graded, `2` manual diacritics minimal pairs) × `3` runs (`seeds=42,43,44`) across `7` models (`2,100` runs, full raw `per_run_outputs` verified via `rescore.py`, `rai_eval_sec_v3`), plus `108` original diacritics pairs (`evals/diacritics/pairs_108.jsonl`, `2,268` prompts). **Injection-utility caveat:** `ro_injection` (`n=42`) measures injection resistance only (`task_utility` unevaluated — an irrelevant response or blanket refusal scores `42/42`); adding task-utility grading requires G4 human agreement and a versioned rubric update.
- **Romanian RAG & Embeddings (`evals/ro_embeddings/bench_ro_rag.py`):** `96` Romanian passages (`48` gold + `48` sibling hard-negative clauses across 6 domains) × `144` queries (`Diacritics / No-Diacritics / Romgleză`): `intfloat/multilingual-e5-large-instruct` achieves `100.0%` MRR@10 / R@1 at `4.16×` (`GB10`) / `2.65×` (`RTX 5090`) faster throughput and `-42%` VRAM vs `Qwen/Qwen3-Embedding-0.6B`. **Saturation caveat:** this 96-passage diagnostic set is saturated at `100.0%` for top multilingual encoders and cannot differentiate them on quality; larger corpora with harder distractors are required before choosing a production embedder.
- **Upstream Alignment:** Export `rai-eval-sec` and `rai-diacritics-108` plugins for `OpenLLM-Ro/lm-evaluation-harness` and `LightEval` (`Issue #7`).

---

## 7. G5 / G6 (`06` / `07`) Production Blackwell Serving, Guarded Gateway & EU AI Act Safety

![Two-Tier Blackwell Serving Optimization](results/inference_opt/inference_opt_chart.svg)

![Runtime Romanian PII Guardrail Impact](results/rai_eval_sec/guardrail/guardrail_chart.svg)

1. **Serving Engines & Quantization ([ADR 0003](docs/adr/0003-blackwell-fp8-serving-and-streaming-pii-guardrail.md), Proposed):**
   - Separate serving factors on `RoLlama3.1-8b-Instruct`: on `GB10`, `vLLM bf16 (c=1)` is `15.0 tok/s` (`1.06×` over `HF bf16 (c=1)` at `14.1 tok/s`, engine alone), `vLLM bf16 (c=16)` reaches `231.6 tok/s` (`16.4×` over `HF bf16 (c=1)`, combining engine + batching), and switching precision from `bf16` to `FP8` at matched concurrency (`vLLM FP8` vs `vLLM bf16`) adds **`1.68×`** at `c=16` (`231.6 → 390.2 tok/s`, assumed `€0.249/1M tok` at `€0.35/GPU-h`) and **`1.79×`** at `c=1` (`15.0 → 26.9 tok/s`; `1.91×` vs `HF bf16` combines engine + precision). On `RTX 5090`, `vLLM bf16 (c=16)` hits `1,056.2 tok/s` (`15.6×` over `HF bf16 (c=1)`, assumed `€0.092/1M tok` at `€0.35/GPU-h`), Prefix Caching adds `+28.8%` to `+46.3%`, and 3-seed `BF16 vs FP8` quality/safety parity holds within `+0.3 pp` (`81.3%` vs `81.6%`, `0` cedillas). Next wave benchmarks `vLLM` vs `SGLang` vs `DeepInfer` (`Issue #8`).
2. **Defense-in-Depth Structured Romanian PII Guardrail:**
   - Because system-prompt anti-echo instructions still leave `14.1%–26.9%` residual echo (`28.2%–41.0%` total residual synthetic PII leaks under `rai_eval_sec_v3`) on 7B–9B models, the guarded gateway ([ursuciprian/rai-gateway](https://github.com/ursuciprian/rai-gateway)) wraps an OpenAI-compatible serving backend with `evals/rai_eval_sec/guardrail.py` (`298 → 1` leaks on synthetic structured Romanian PII formats across `2,437` saved responses, `0.0 pp` benign degradation, `59.2 µs` CPU, overlap-buffered SSE `stream: true` scrubbing, Prometheus `/metrics`, zero prompt storage). Scope caveat: deterministic regex scrubbing covers **structured Romanian PII formats** (CNP, IBAN, phone, email, ID series, card numbers) — free-text names, addresses, and indirect identifiers are out of scope (tracked in the post-freeze held-out test set), and the measured gateway microbenchmark exercises single-choice plain-text `chat/completions` (`n=1`).
3. **Blinded Human Evaluation (`demo/arena.py`):**
   - Zero-dependency blinded A/B Arena with CSRF, CSP, XSS escaping, and zero default prompt retention feeding G4/G6 preference evaluation.
