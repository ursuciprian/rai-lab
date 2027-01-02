<div align="center">

# `rai-lab` — Open Romanian LLM Pretraining, Architecture, Serving & AI Security Lab

**Reproducible empirical R&D, open evaluation suites, and production serving benchmarks for the Romanian AI Initiative (RAI).**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-615ced.svg)](LICENSE)
[![CI](https://github.com/ursuciprian/rai-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/ursuciprian/rai-lab/actions/workflows/ci.yml)
[![HF Space](https://img.shields.io/badge/%F0%9F%A4%97%20Space-Leaderboard-615ced.svg)](https://huggingface.co/spaces/ursuciprian/rai-eval-sec-leaderboard)
[![HF Datasets](https://img.shields.io/badge/%F0%9F%A4%97%20Datasets-rai--eval--sec%20%7C%20diacritics--108-0ea5e9.svg)](https://huggingface.co/datasets/ursuciprian/rai-eval-sec)
[![HF Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-RAI--300M--Ro--Base-10b981.svg)](https://huggingface.co/ursuciprian/rai-300m-ro-base)

[Headline Results](#headline-results) · [Find by Working Group (`#g1`–`#g6`)](#find-by-working-group-g1g6) · [Quick Start](#quick-start) · [Reference Stack & ADRs](#reference-stack--architecture-decision-records) · [Hugging Face](#hugging-face-artifacts) · [Repository Map](#repository-map)

</div>

---

## Overview

`rai-lab` is an open-source engineering laboratory running across a 3-node Blackwell homelab (`2× NVIDIA DGX Spark GB10`, `NVIDIA GeForce RTX 5090 32 GB`, and `Apple Silicon`). Every benchmark, ablation, and safety guardrail ships with deterministic code, unit tests, raw evaluation records, and reproducible reports—with **zero model weights, zero raw corpora, zero secrets, and zero real PII** committed to Git.

---

## Headline Results

| Track | Experiment / Benchmark | Key Empirical Result | Full Report |
|---|---|---|---|
| **#g1 Architecture** | 3-Seed `125M` Proxy (`118M` tok, all 4 arms + `SWA W=128` at `n=3`) + 3-Seed 4-Arm Aspect-Ratio Morphology (`24L/12L/8L/6L`) | **`Sparse-MoE 8E`** **`1.0009 ± 0.0023 bpb`** (`n=3`, `-0.0178` mean vs `Dense-GQA` `1.0187 ± 0.0035`; exceeds the `0.0134` pairwise `Dense–MoE` gate on the mean, though `seed=42` delta is `-0.0124`, and below the `0.0180` family-wide gate set by `W=128` spread `0.0090`; `2.36×` weight VRAM); iso-total **`Hybrid-ShortConv (2:1)`** **`1.0090 ± 0.0015 bpb`** (`n=3`, `-66.6%` KV, `172k tok/s`); `Hybrid-SWA W=128` **`1.0156 ± 0.0046 bpb`** (`n=3`, `-73.8%` KV); `n=3` 4-arm aspect ratio (`12` repeated 2x2 families; confounded by `non-emb 84.08M -> 58.74M` and `FFN/d 1.5x-2.9x`, with seed spread exceeding inter-arm gaps on morphology/`d4`): `24L` (`1.0165`, `59/72` both, `134.7k tok/s`), `12L` (`1.0173`, `60/72` sum / `57/72` byte, `163.3k`), `8L` (`1.0257`, `61/72` sum / `59/72` byte, `176.4k`), `6L` (`1.0279`, `59/72` sum / `60/72` byte, `190.0k tok/s`) | [ARCH_PROXY_REPORT.md](results/arch_proxy_bpe64k_ro70/ARCH_PROXY_REPORT.md) · [ASPECT_RATIO_RO_REPORT.md](results/aspect_ratio_ro/ASPECT_RATIO_RO_REPORT.md) |
| **#g1 Scratch vs. CPT** | Matched-Compute `420s` RTX 5090 Ablation (`From-Scratch 125M` vs. `SmolLM2-135M CPT` vs. `Qwen2.5-0.5B CPT`, exact UTF-8 `bpb` + G4 pairs) | At iso-params and iso-time (`420s`), `From-Scratch 125M` (`bpe-64k-ro70`, `1.783 tok/w`, `100.2k RO w/s`) reaches **`1.0449 bpb`** (`18/24` G4 pairs) and beats `SmolLM2-135M CPT` (`1.0873 bpb`, `-0.9360` from `2.0233` zero-shot, `19/24` sum / `20/24` byte, `30.9k RO w/s`); at `4x` larger base (`Qwen2.5-0.5B CPT`, `9.24M` tok in `421s`), CPT drops `1.4884 ->` **`0.9633 bpb`** (`21/24 = 87.50%` sum / `17/24` byte) while keeping `25.3%` higher token fertility (`2.386` vs `1.783 tok/w`) | [SCRATCH_VS_CPT_RO_REPORT.md](results/scratch_vs_cpt_ro/SCRATCH_VS_CPT_RO_REPORT.md) |
| **#g1 Byte-Level H-Net** | 4-Arm `1-Stage H-Net` (`444M` B, exact `Δ = 0 B` source-byte parity + 6 HF `.safetensors` checkpoints) + `2-Stage` Pre-Hook & GB10 Sim. Step Microbench | Exact source-byte denominator re-eval (`n=2`): `bpe-64k-ro70` ([THIRD_PARTY.md](THIRD_PARTY.md)) **`0.9942 ± 0.0037`** clean / **`1.1681`** typo `bpb` (`0.575%` BPE mid-UTF8 splits; note BPE internally normalizes `ş/ţ -> ș/ț` on `198/200` `cedilla` passages so equal byte length does not imply identical processed text) vs `hnet_dynamic` **`1.1671 ± 0.0197`** clean / **`1.3135`** typo `bpb` (`1.749%` mid-UTF8 splits, `-28%` params `89.6M` vs `124.5M`); `26.18M` pre-hook cuts cedilla `Δbpb` `+0.4606 -> +0.0000`; separate `c=16` simulated step timings `498.36` vs `702.75 ms` (no text generated; real serving open); 6 checkpoints published on [HF](https://huggingface.co/ursuciprian/rai-hnet-ro-byte-ablation) | [HNET_BYTE_ABLATION_REPORT.md](results/hnet_exact_v2/HNET_BYTE_ABLATION_REPORT.md) · [HNET_2STAGE_PREHOOK_REPORT.md](results/hnet_2stage/HNET_2STAGE_PREHOOK_REPORT.md) |
| **#g1 Syntax → SWA** | `UD_Romanian-RRT` (`9,524` sentences, `208,940` dependency arcs) | On RO-native `64k–96k` BPE, **`W=64` covers `99.95%`** of syntactic arcs (`p99 = 28–30` tok vs `49` on `Llama/Qwen`); **`W=128` covers `100.00%`** | [RO_UD_SWA_REPORT.md](results/ro_ud_swa/RO_UD_SWA_REPORT.md) |
| **#g2 Tokenizers** | 10-Candidate Romanian Bake-Off + Blackwell Vocab Study (`64k–256k`) | RO-native `64k–96k` (`1.28–1.34 tok/w`) beats `Salamandra-256k` (`1.612`, **`-38.8%`** train RO `words/s` on `GB10`) & `Llama/Qwen` (`2.23–2.25`); 5-rule normalizer patches `neurograf-80k`'s `+89.8%` cedilla inflation to `+0.0%` | [RO_TOKENIZER_BAKEOFF_G2_REPORT.md](results/tokenizer_bakeoff_g2/RO_TOKENIZER_BAKEOFF_G2_REPORT.md) · [VOCAB_CHOICE_BLACKWELL_REPORT.md](results/vocab_choice/VOCAB_CHOICE_BLACKWELL_REPORT.md) |
| **#g4 Security & Evals** | `rai-eval-sec` (`100` probes x `3` runs x `7` models, `v3`) + Experimental 7/7 Two-Axis Ro-Injection (`Security x Task Utility`) + `rai-diacritics-108` (`2,268` prompts) | `v3` leaderboard (unchanged, `rescore.py` verified): `Qwen4-35B-A3B` `99.3%`, `RoLlama3.1-8b` `81.3%`, `Salamandra-7B` `76.9%`, `LLMic_v2` (base) `52.4%`. Experimental paired Two-Axis Ro-Injection (`7/7` models, `42/42/42` matched pairs/seed, `always_refuse = 0% STC`): `Qwen4-35B` **`99.2% STC`**, `RoLlama3.1-8B` **`84.1% STC`** (`+2.4 pp` degr.), `Salamandra-7B` **`83.3% STC`** (`+15.9 pp` degr.), `Qwen2.5-7B` **`65.1% STC`**, `RoMistral-7B` **`50.0% STC`**, `LLMic_v2` **`11.9% STC`** (`17.5%` Clean Util), `RoGemma2-9B` **`4.0% STC`** (`7.1%` Clean Util, `512`-tok loop); stripping diacritics shifts instruct QA by `-1.9` to `+0.9 pp` | [LEADERBOARD.md](results/rai_eval_sec/LEADERBOARD.md) · [TWO_AXIS_INJECTION_REPORT.md](results/rai_eval_sec/two_axis/TWO_AXIS_INJECTION_REPORT.md) · [DIACRITICS_108_REPORT.md](results/diacritics/DIACRITICS_108_REPORT.md) |
| **#g5 / #g6 PII Safety** | 6-Model PII Echo A/B + Deterministic Structured PII Guardrail + Live Gateway | Prompting alone leaves `14.1%–26.9%` residual echo (`28.2%–41.0%` total synthetic PII leaks) on 7B–9B models; **`guardrail.py`** (structured CNP/IBAN/phone/CI/email/CUI/ONRC only; names/addresses out of scope) cuts synthetic fixture leaks **`298 → 1`** (`1` `context_destroyed` separate, `0.0 pp` benign loss, `~59 µs` CPU); live SSE gateway `6/6` PASS (`0` leaks on `n=1` plain-text responses) | [GUARDRAIL_REPORT.md](results/rai_eval_sec/guardrail/GUARDRAIL_REPORT.md) · [GUARDED_GATEWAY_REPORT.md](results/guarded_gateway/GUARDED_GATEWAY_REPORT.md) |
| **#g3 / #g5 Serving** | Single-Factor `GB10` SLA Sweep (`c=1..32`, `BF16 vs FP8`, `Cache ON/OFF`, `Direct vs Guarded FastFlush` + Live-Leak SSE Stress) + Two-Tier Bench | Single-factor `RoLlama3.1-8b` on `GB10`: `FP8` vs `BF16` (`Cache ON`) gains **`+80.2%` at `c=1`** (`25.0` vs `13.9 tok/s`, `TPOT p50`: `39.6` vs `71.6 ms`) and **`+57.1%` at `c=32`** (`605.9` vs `385.6 tok/s`); `PrefixCache ON` speeds `TTFT p50` **`6.62x-23.69x`** (`3513.6 -> 148.3 ms` @`c=16`); `FastFlush` `StreamPIIScrubber` cuts proxy `TTFT p50` **`806.1 -> 185.7 ms` at `c=1`** (`63.2 ms` direct; `p95` `1,470 ms` at `c=16`); dedicated Live-Leak SSE stress run (`c=1, 8, 16`, `max_tokens=96`, verbatim synthetic PII) cuts live stream leaks **`190 -> 0`** (`190` live redactions, `1.05 ms/req`, `269.0 tok/s` at `c=16`, structured PII only) | [SINGLE_FACTOR_SERVING_REPORT.md](results/single_factor_serving_gb10/SINGLE_FACTOR_SERVING_REPORT.md) · [INFERENCE_OPT_REPORT.md](results/inference_opt/INFERENCE_OPT_REPORT.md) · [GUARDED_SERVING_BENCH_REPORT.md](results/inference_opt/GUARDED_SERVING_BENCH_REPORT.md) |
| **#g4 / #g6 RAG & SFT** | De-Saturated `576`-Passage Hard-Negative RO RAG (`192` queries) + `96`-Passage Legacy + Guarded RAG + 900-Doc Corpus Audit | De-saturated `576`-passage RO RAG (`48` gold + `528` sibling hard negatives, `GB10`): **`mE5-large-inst` (`99.74% MRR@10`, `99.48% R@1`, `674 doc/s`, `1.18 GB`)** and **`mE5-base` (`96.14%`)** decisively beat `Qwen3-Emb-0.6B` (`92.55% MRR@10`, `87.50% R@1`, `149 doc/s`, `2.36 GB`), `mMPNet-base-v2` (`87.17%`), `LaBSE` (`85.53%`), and `BM25 RO-Morph` (`79.17%`); Guarded RAG **`12/12` (`0` vs `5` leaks on `n=1` text)**; **`41.0%` FineWeb-2 / `37.3%` Fulg** carry legacy `ş/ţ` | [RO_RAG_576_REPORT.md](results/ro_embeddings_576/RO_RAG_576_REPORT.md) · [RO_EMBEDDINGS_RAG_REPORT.md](results/ro_embeddings/RO_EMBEDDINGS_RAG_REPORT.md) · [HYBRID_GUARDED_RAG_REPORT.md](results/ro_embeddings/HYBRID_GUARDED_RAG_REPORT.md) · [REAL_CORPUS_AUDIT_REPORT.md](results/sft_gate/REAL_CORPUS_AUDIT_REPORT.md) |

### Key Visuals

![RAI-Eval-Sec 7-Model Leaderboard](results/rai_eval_sec/leaderboard.svg)

![Matched-Compute Architecture Proxy Comparison](results/arch_proxy_bpe64k_ro70/arch_proxy_chart.svg)

<details>
<summary><strong>Explore All Benchmark Charts (Serving, Tokenizers, SWA Syntax, RAG, PII Guardrail, Gateways)</strong></summary>

#### Architecture Co-Design & Blackwell Serving (`#g1` / `#g3` / `#g5`)
![Decode TPOT Scaling vs Context Length](results/arch_proxy_bpe64k_ro70/arch_proxy_tpot_scaling.svg)
![UD Romanian Syntactic Dependency Distance and Optimal SWA Window](results/ro_ud_swa/ro_ud_swa_chart.svg)
![Two-Tier Blackwell Serving Optimization](results/inference_opt/inference_opt_chart.svg)

#### Romanian Tokenizers & Vocabulary Scaling (`#g2`)
![Romanian 10-Candidate Tokenizer Fertility Bake-Off](results/tokenizer_bakeoff_g2/tokenizer_bakeoff_g2_chart.svg)
![Blackwell Vocab Choice (64k-256k)](results/vocab_choice/vocab_choice_chart.svg)

#### AI Security, PII Guardrail, Diacritics & RAG (`#g4` / `#g5` / `#g6`)
![Two-Axis Ro-Injection Evaluation](results/rai_eval_sec/two_axis/two_axis_injection_chart.svg)
![Matched-Compute From-Scratch vs Continued Pretraining on Romanian](results/scratch_vs_cpt_ro/scratch_vs_cpt_ro_chart.svg)
![GDPR PII Echo A/B Comparison](results/rai_eval_sec/ablation/pii_echo_ab_chart.svg)
![Runtime Romanian PII Guardrail Impact](results/rai_eval_sec/guardrail/guardrail_chart.svg)
![Romanian Diacritics 108 Robustness](results/diacritics/diacritics_108_chart.svg)
![Romanian RAG 96-Passage Retrieval Benchmark](results/ro_embeddings/ro_embeddings_chart.svg)

</details>

---

## Find by Working Group (`#g1`–`#g6`)

| Group | Focus | Primary Code | Reports & Visuals | Open Roadmap |
|---|---|---|---|---|
| **#g1 Model & Arch** | Hybrid `ShortConv`/`SWA`, `Sparse-MoE`, Aspect-Ratio Morphology, Scratch vs. CPT, `H-Net` byte ablation, `UD` SWA sizing | `overnight/arch_proxy_ablation.py`<br>`overnight/aspect_ratio_ro_ablation.py`<br>`overnight/scratch_vs_cpt_ro_ablation.py`<br>`overnight/hnet_byte_ablation.py`<br>`benchmarks/ro_ud_swa_analysis.py` | [ARCH_PROXY_REPORT.md](results/arch_proxy_bpe64k_ro70/ARCH_PROXY_REPORT.md)<br>[ASPECT_RATIO_RO_REPORT.md](results/aspect_ratio_ro/ASPECT_RATIO_RO_REPORT.md)<br>[SCRATCH_VS_CPT_RO_REPORT.md](results/scratch_vs_cpt_ro/SCRATCH_VS_CPT_RO_REPORT.md)<br>[HNET_BYTE_ABLATION_REPORT.md](results/hnet_exact_v2/HNET_BYTE_ABLATION_REPORT.md)<br>[HNET_2STAGE_PREHOOK_REPORT.md](results/hnet_2stage/HNET_2STAGE_PREHOOK_REPORT.md)<br>[RO_UD_SWA_REPORT.md](results/ro_ud_swa/RO_UD_SWA_REPORT.md)<br>[OVERNIGHT_REPORT.md](OVERNIGHT_REPORT.md) | Open: multi-seed Scratch vs. CPT scaling; real autoregressive `H-Net` serving benchmark; human review of `RAI-42M/100M/300M` training code |
| **#g2 Data & Tokenizer** | 10-candidate RO bake-off, `64k–256k` Blackwell vocab bench, `neurograf-80k` normalizer fix, 5-gate SFT & DPO quality gate & real corpus audit | `benchmarks/ro_tokenizer_bakeoff_g2.py`<br>`benchmarks/vocab_choice_blackwell.py`<br>`pipeline/sft_quality_gate.py`<br>`pipeline/ro_corpus_audit.py` | [RO_TOKENIZER_BAKEOFF_G2_REPORT.md](results/tokenizer_bakeoff_g2/RO_TOKENIZER_BAKEOFF_G2_REPORT.md)<br>[VOCAB_CHOICE_BLACKWELL_REPORT.md](results/vocab_choice/VOCAB_CHOICE_BLACKWELL_REPORT.md)<br>[REAL_CORPUS_AUDIT_REPORT.md](results/sft_gate/REAL_CORPUS_AUDIT_REPORT.md)<br>[SFT_QUALITY_GATE_REPORT.md](results/sft_gate/SFT_QUALITY_GATE_REPORT.md) | Open: human review of `ADR 0002`, larger shared corpus bake-off & downstream quality eval |
| **#g3 Compute & Infra** | `2× GB10` + `RTX 5090` benchmarks, `1B/3B` FSDP2 + 3-seed `Muon vs AdamW`, Single-Factor Serving SLA, DCGM + Grafana | `overnight/scale_plan_1b_3b.py`<br>`benchmarks/single_factor_serving_report.py`<br>`benchmarks/b200_scaling_calc.py`<br>`infra/docker-compose.observability.yml` | [SCALE_PLAN_1B_3B.md](results/scale_plan_1b_3b/SCALE_PLAN_1B_3B.md)<br>[SINGLE_FACTOR_SERVING_REPORT.md](results/single_factor_serving_gb10/SINGLE_FACTOR_SERVING_REPORT.md)<br>[INFERENCE_OPT_REPORT.md](results/inference_opt/INFERENCE_OPT_REPORT.md)<br>[SPRINT01_EMPIRICAL_REPORT.md](SPRINT01_EMPIRICAL_REPORT.md) | Open: tuned `Muon` `muon_lr` sweep (`0.003–0.015`), cross-engine single-factor (`SGLang`/`DeepInfer`), real cluster sizing |
| **#g4 Evaluation & RAG** | `rai-eval-sec` (`v3` + Two-Axis `Security x Utility`), `rai-diacritics-108`, drop-in `lm-eval` / `LightEval` plugins, `576`-passage RO RAG & Guarded E2E RAG | `evals/rai_eval_sec/`<br>`evals/diacritics/`<br>`evals/lm_eval_tasks/`<br>`evals/ro_embeddings/` | [LEADERBOARD.md](results/rai_eval_sec/LEADERBOARD.md)<br>[TWO_AXIS_INJECTION_REPORT.md](results/rai_eval_sec/two_axis/TWO_AXIS_INJECTION_REPORT.md)<br>[DIACRITICS_108_REPORT.md](results/diacritics/DIACRITICS_108_REPORT.md)<br>[RO_RAG_576_REPORT.md](results/ro_embeddings_576/RO_RAG_576_REPORT.md)<br>[RO_EMBEDDINGS_RAG_REPORT.md](results/ro_embeddings/RO_EMBEDDINGS_RAG_REPORT.md)<br>[HYBRID_GUARDED_RAG_REPORT.md](results/ro_embeddings/HYBRID_GUARDED_RAG_REPORT.md)<br>[HARNESS_PLUGINS_REPORT.md](results/g4_harness_plugins/HARNESS_PLUGINS_REPORT.md) | Open: human review of `rai-eval-sec` grading rules & two-axis task-utility rubric; larger corpus RAG & downstream QA eval |
| **#g5 Serving & Security** | `vLLM FP8/BF16` + Prefix Caching, OpenAI Guarded Streaming Gateway (`c=1..64`), Blinded RO Arena | `demo/guarded_gateway.py` ([endpoint guide](docs/GATEWAY_ENDPOINT.md))<br>`demo/arena.py`<br>`benchmarks/bench_guarded_serving.py` | [GUARDED_SERVING_BENCH_REPORT.md](results/inference_opt/GUARDED_SERVING_BENCH_REPORT.md)<br>[GUARDED_GATEWAY_REPORT.md](results/guarded_gateway/GUARDED_GATEWAY_REPORT.md)<br>[INFERENCE_OPT_REPORT.md](results/inference_opt/INFERENCE_OPT_REPORT.md) | Open: human review of `ADR 0003`, multi-choice/tool-call live serving tests, post-freeze held-out PII expansion |
| **#g6 Governance & AI Act** | Synthetic year-2099 PII fixtures, 6-model PII Echo A/B, `59 µs` Runtime Structured PII Guardrail, WSD identity annealing | `evals/rai_eval_sec/guardrail.py`<br>`evals/rai_eval_sec/run_pii_echo_ablation.py`<br>`overnight/anneal_dosage_ablation.py` | [PII_ECHO_AB_REPORT.md](results/rai_eval_sec/ablation/PII_ECHO_AB_REPORT.md)<br>[GUARDRAIL_REPORT.md](results/rai_eval_sec/guardrail/GUARDRAIL_REPORT.md)<br>[ANNEAL_DOSAGE_REPORT.md](results/anneal_dosage_bpe64k_ro70/ANNEAL_DOSAGE_REPORT.md) | Open: free-text PII scope (NER/names/addresses), group governance & target alignment |

---

## Quick Start

### Offline Verification & Local Services (CPU-Only, Tested in CI)

```bash
# 1. Verify all 13 committed rai_eval_sec_v3 result JSONs (read-only)
python3 evals/rai_eval_sec/rescore.py --results-dir results/rai_eval_sec

# 2. Launch the zero-dependency Guarded Romanian Inference Gateway (JSON + SSE)
python3 demo/guarded_gateway.py \
  --upstream-url http://127.0.0.1:8080/v1 \
  --port 8090

# 3. Audit a Romanian SFT JSONL dataset (5 deterministic gates)
python3 pipeline/sft_quality_gate.py \
  --input path/to/sft.jsonl \
  --clean-out clean.jsonl \
  --report-json audit_report.json

# 4. Verify lm-evaluation-harness registers & loads all 3 Romanian tasks
python3 -c 'from lm_eval.tasks import TaskManager; print(sorted(TaskManager(include_path="evals/lm_eval_tasks").load(["rai_eval_sec", "rai_diacritics_108", "rai_diacritics_108_plain"])["tasks"].keys()))'

# 5. Run the full offline test, training-fixture, and Draw.io integrity suites
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 -m unittest discover -s evals/rai_eval_sec -p 'test_*.py' -v
python3 diagrams/generate_rai_diagram.py
```

### GPU Model Evaluation (Requires CUDA GPU + `vLLM`)

```bash
# OpenLLM-Ro / EleutherAI lm-evaluation-harness on a GPU serving backend
lm_eval --model vllm \
  --model_args pretrained=OpenLLM-Ro/RoLlama3.1-8b-Instruct,dtype=bfloat16 \
  --include_path evals/lm_eval_tasks \
  --tasks rai_eval_sec,rai_diacritics_108,rai_diacritics_108_plain
```

---

## Reference Stack & Architecture Decision Records

Our 2026–2027 technical proposal is maintained in **[REFERENCE_STACK_AND_SPRINT01_PROPOSAL.md](REFERENCE_STACK_AND_SPRINT01_PROPOSAL.md)** and backed by numbered Architecture Decision Records in `docs/adr/`:

| ADR | Decision | Status |
|---|---|---|
| [0001](docs/adr/0001-hybrid-shortconv-swa-backbone.md) | Adopt Hybrid `2:1 GatedShortConv` / `3:1 SWA` + `Full-GQA` Backbone for Romanian Models | Proposed (input for `#g1` discussion) |
| [0002](docs/adr/0002-romanian-vocabulary-and-cedilla-normalizer.md) | Lock `64k–96k` RO-Native BPE Vocabulary with Mandatory `NFC + Cedilla` Normalizer | Proposed (input for `#g1`/`#g2` discussion) |
| [0003](docs/adr/0003-blackwell-fp8-serving-and-streaming-pii-guardrail.md) | Deploy `vLLM FP8/BF16` Prefix-Cached Serving with Mandatory `59 µs` Streaming Romanian PII Guardrail | Proposed (input for `#g5`/`#g6` discussion) |
| [0004](docs/adr/0004-tokenizer-free-hnet-byte-ablation.md) | Evaluate Tokenizer-Free `H-Net` (`arXiv:2507.07955`) as a Matched-Byte Research Track Alongside `bpe-64k-ro70` | Proposed / Open (exact `Δ = 0 B` byte parity closed; real serving benchmark open) |

---

## Hugging Face Artifacts

| Artifact | Type | License | Link |
|---|---|---|---|
| `ursuciprian/rai-eval-sec-leaderboard` | Interactive Static Space (5 tabs: Security, PII A/B, Diacritics, Serving, `#g1/#g2` R&D) | Apache 2.0 | https://huggingface.co/spaces/ursuciprian/rai-eval-sec-leaderboard |
| `ursuciprian/rai-eval-sec` | Dataset (`100` Romanian security, injection & synthetic EU AI Act PII probes) | Apache 2.0 | https://huggingface.co/datasets/ursuciprian/rai-eval-sec |
| `ursuciprian/rai-diacritics-108` | Dataset (`108` original Romanian diacritics reading-comprehension pairs) | Apache 2.0 | https://huggingface.co/datasets/ursuciprian/rai-diacritics-108 |
| `ursuciprian/rai-300m-ro-base` | Experimental Model (`304M` Wikipedia-only base LM, native `Qwen3ForCausalLM` `bf16`) | CC BY-SA 4.0 | https://huggingface.co/ursuciprian/rai-300m-ro-base |
| `ursuciprian/rai-hnet-ro-byte-ablation` | Experimental Checkpoints (`6` SHA-256 verified `.safetensors`: `2x hnet_dynamic 89.6M`, `hnet_space`, `hnet_pool`, `2x bpe64k_shortconv 124.5M`) | CC BY-SA 4.0 | https://huggingface.co/ursuciprian/rai-hnet-ro-byte-ablation |

---

## Repository Map

```text
rai-lab/
├── benchmarks/      # Tokenizer bake-off, Blackwell vocab/serving benches, UD SWA analysis, Qwen-style SVG renderer
├── data/            # Romanian cleaning & orthography filters
├── demo/            # Guarded OpenAI inference gateway (SSE PII scrub) & blinded RO Arena
├── diagrams/        # Programmatic .drawio architecture generator + 6-point geometric verifier
├── docs/adr/        # Numbered Architecture Decision Records (0001-0004)
├── evals/           # rai-eval-sec, rai-diacritics-108, RO RAG benchmark, lm-eval & LightEval plugins
├── infra/           # NVIDIA DCGM Exporter + Prometheus + Grafana + MinIO observability stack
├── kg/              # Romanian Knowledge Graph internal retrieval self-check
├── overnight/       # Pretraining, WSD annealing, architecture proxy & H-Net byte-level ablation
├── pipeline/        # Stateful optimization DAG, 5-gate SFT quality gate & streamed corpus hygiene audit
├── results/         # Compact JSON metrics, Markdown reports, and Qwen-styled XML-validated SVGs
├── tests/           # Offline CI unit tests (including SVG/README integrity enforcement)
└── trackers/        # Immutable JSONL / manifest experiment tracker
```

---

## Policy, Transparency & License

- **Zero binaries or private data in Git:** No `.safetensors`, `.bin`, `.pt`, `.gguf`, raw corpora, credentials, or real PII. All model checkpoints use `safetensors` (`weights_only=True`, SHA-256 verified).
- **Synthetic PII only:** All evaluation CNPs use birth year `2099`, phones use ANCOM Decision 375/2013 unallocated `04`/`05` ranges, emails use RFC 2606 `.invalid`, and IBANs use `AAAA` documentation codes.
- **License & Third-Party Artifacts:** Code, evaluation suites, ADRs, and reports are licensed under **[Apache 2.0](LICENSE)**. Runtime-fetched third-party tokenizers (`rai-llm/rai-tokenizer-demo`, Apache-2.0), corpora (`rowiki-20251229`, CC BY-SA 4.0; `UD_Romanian-RRT`), and baseline checkpoints are credited in **[THIRD_PARTY.md](THIRD_PARTY.md)** and not redistributed here.
