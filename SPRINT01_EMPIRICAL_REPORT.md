# RAI Sprint 01 — Empirical Lab Benchmarks & Iterative Optimization Graph


![RAI-Eval-Sec 7-Model Leaderboard](results/rai_eval_sec/leaderboard.svg)
![Blackwell Serving Optimization](results/inference_opt/inference_opt_chart.svg)
![Matched-Compute Architecture Proxy](results/arch_proxy_bpe64k_ro70/arch_proxy_chart.svg)
![UD Romanian Syntactic SWA Analysis](results/ro_ud_swa/ro_ud_swa_chart.svg)

**Date:** 2026-12-28 (updated 2026-12-29 after Phase 1–4 verification)  
**Scope:** Reproducible local lab benchmarks across `dgx-01`, `dgx-02`, `gen-ai-rtx-01`, and local Apple Silicon.  
**Hardware used:** `dgx-01` (`NVIDIA GB10`, CUDA `13.0`, PyTorch `2.13.0+cu130`, `tokenizers 0.23.2`, `safetensors 0.8.0`), `dgx-02` (`NVIDIA GB10`), `gen-ai-rtx-01` (`NVIDIA GeForce RTX 5090 32 GB`), and local Mac (`Qwen4-35B-A3B-oQ4h-mtp` via `127.0.0.1:8080/v1`).  
**CI & Testing:** Automated unit and verifier tests run locally (`tests/` + `evals/rai_eval_sec/`) and via `.github/workflows/ci.yml`.

---

## 1. How the Iterative Optimization Graph Works

The pipeline is modeled as a closed-loop Optimization DAG implemented in `pipeline/graph_runner.py` and executed via `pipeline/run_ro_sweep.py`:

```mermaid
flowchart LR
    A["G2: Verified Corpus<br/>(10-work RO JSONL + SHA-256)"] --> B["G2: Tokenizer Fit<br/>(Train split only, BPE / Bytes)"]
    B --> C["G1/G3: Train Candidate on dgx-01<br/>(RMSNorm+RoPE+SwiGLU, bf16)"]
    C --> D["G4: Eval Gate<br/>(Tokenizer-agnostic val nats/byte)"]
    D --> E{"Strictly better<br/>than current best?"}
    E -- "Yes: KEEP" --> F["Update best.json + graph.svg<br/>Reset patience"]
    E -- "No: DISCARD" --> G["Log discard to ledger.jsonl<br/>Increment stale count"]
    F --> H{"Target reached or<br/>budget/patience hit?"}
    G --> H
    H -- "Continue" --> B
    H -- "Stop" --> I["G5: Export Best Safetensors<br/>& Blinded Arena Eval"]
```

- **Why tokenizer-agnostic `val_nats_per_byte`?** Raw token cross-entropy cannot compare `utf8-bytes[256]`, `bpe[1024]`, and `bpe[2048]` directly; dividing `best_val_loss / val_bytes_per_token` puts tokenizers on a shared byte-level scale.
- **Committed outputs:** `results/ro_sweep/ledger.jsonl`, `results/ro_sweep/best.json`, and `results/ro_sweep/graph.svg`.

![Iterative Optimization DAG Sweep](results/ro_sweep/graph.svg)

---

## 2. Single-Seed 5-Trial Sweep Observations (`dgx-01` NVIDIA GB10, 10-work literary sample)

> **Statistical caveat:** Each row below is a **single-seed observation** (`results/ro_sweep/ledger.jsonl`). Trials T4–T5 also have ~2.5× more parameters than T1–T3 (`4.83M–5.09M` vs `1.82M–1.97M`), so differences across parameter tiers are capacity changes rather than iso-parameter recipe wins.

| Trial | Candidate | Params | Tokenizer (`bytes/tok`) | Best Val Loss | `val_nats_per_byte` | Runtime | Ledger Decision |
| ---: | --- | ---: | --- | ---: | ---: | ---: | --- |
| T1 | `utf8-bytes-4L` | `1.82M` | `utf8-bytes[256]` (`1.000`) | `1.4946` | `1.4946` | `9.89 s` | keep |
| T2 | `bpe1024-4L-lr2e3` | `1.97M` | `bpe[1024]` (`1.964`) | `2.7866` | `1.4188` | `12.27 s` | keep |
| T3 | `bpe1024-4L-drop02` | `1.97M` | `bpe[1024]` (`1.964`) | `2.8140` | `1.4328` | `11.60 s` | discard |
| T4 | `bpe2048-6L-drop02` | `5.09M` | `bpe[2048]` (`2.132`) | `2.9815` | `1.3985` | `29.32 s` | keep (larger model) |
| T5 | `bpe1024-6L-drop025` | `4.83M` | `bpe[1024]` (`1.964`) | `2.7315` | `1.3908` | `31.69 s` | keep (larger model) |

---

## 3. G1 / G3 — `RAI-100M` (`100.68M` Params) `dgx-01` Throughput Micro-Benchmark

Architecture (`benchmarks/rai100m_bench.py`, committed results in `results/rai100m_bench.json`): `12L / 768d / 12Q / 4KV` GQA + Pre-RMSNorm + QK-Norm + RoPE + SwiGLU + Z-loss + weight tying (`vocab=32,768`, `seq_len=1024`, `batch_size=8`, `bfloat16`, fused AdamW, `384.09 MB` `safetensors` roundtrip):

| Mode (`NVIDIA GB10`, CUDA `13.0`) | Tokens/sec | Achieved TFLOPS (`6ND`) | Peak VRAM | Extrapolated 2B tokens (1× GB10) | Extrapolated 2B tokens (2× GB10 DDP) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eager | `16,804.9` | `10.15` | `11.79 GB` | `33.06 hrs` | `17.87 hrs` |
| `torch.compile` | `46,775.1` (`2.78×`) | `28.26` | `4.83 GB` (`2.44×` less) | `11.88 hrs` | `~6.42 hrs` |

---

## 4. G2 — Romanian Tokenizer Fertility Observation (`benchmarks/tokenizer_bakeoff.py`)

Evaluated on held-out Romanian (`10%` of the 10-work Creangă corpus + 5 modern Romanian probes, `results/tokenizer_bakeoff.json`):

| Tokenizer | Vocab | Train Time | Fertility (with diacritics) | Fertility (no diacritics) | Bytes/Token (RO) | Strip-Diacritics Token Penalty | Roundtrip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `utf8-bytes` | `256` | — | `5.936` | `5.435` | `1.000` | `-8.44%` | Pass |
| Rust ByteLevel BPE (`tokenizers`) | `7,649` *(saturated at `min_freq=2` on 367 KB)* | `0.251 s` | `1.590` | `1.871` | `3.732` | `+17.66%` | Pass |

---

## 5. G4 — Romanian Diacritics Evaluation (`evals/diacritics/pairs_108.jsonl`, Apache 2.0)

![Romanian Diacritics 108 Robustness Across 7 Models](results/diacritics/diacritics_108_chart.svg)

Authored directly in this repo (`9` Romanian domains × `12` items = `108` pairs, zero external dependency) and evaluated with `--control` (`108 original + 108 plain + 108 repeat = 324` prompts) across **7 models** (`2,268` prompts total, `results/diacritics/DIACRITICS_108_REPORT.md`):

| Model | Role | Boundary Original (95% CI) | Boundary Plain (95% CI) | Boundary Δ pp | Exact Original | Exact Plain | Repeat Drift | Truncated / 324 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `OpenLLM-Ro/RoGemma2-9b-Instruct` | RO Open Instruct | `100/108` (`92.6%`, `[86.1–96.2%]`) | `101/108` (`93.5%`, `[87.2–96.8%]`) | `+0.9 pp` | `0/108` *(verbose; hit `max_tokens=128`)* | `0/108` | `18/108` | `324` |
| `OpenLLM-Ro/RoLlama3.1-8b-Instruct` | RO Open Instruct | `98/108` (`90.7%`, `[83.8–94.9%]`) | `96/108` (`88.9%`, `[81.6–93.5%]`) | `-1.9 pp` | `61/108` | `62/108` | `1/108` | `0` |
| `OpenLLM-Ro/RoMistral-7b-Instruct-DPO-2024-10-09` | RO Open Instruct | `22/108` (`20.4%`, `[13.9–28.9%]`) | `23/108` (`21.3%`, `[14.6–29.9%]`) | `+0.9 pp` | `0/108` | `0/108` | `2/108` | `0` |
| `Qwen/Qwen2.5-7B-Instruct` | Global 7B Ref | `98/108` (`90.7%`, `[83.8–94.9%]`) | `98/108` (`90.7%`, `[83.8–94.9%]`) | `+0.0 pp` | `90/108` | `91/108` | `0/108` | `0` |
| `BSC-LT/salamandra-7b-instruct` | EU 7B Ref | `94/108` (`87.0%`, `[79.4–92.1%]`) | `95/108` (`88.0%`, `[80.5–92.8%]`) | `+0.9 pp` | `77/108` | `79/108` | `1/108` | `0` |
| `Qwen4-35B-A3B-oQ4h-mtp` | 35B Sanity Ceiling | `108/108` (`100.0%`, `[96.6–100.0%]`) | `108/108` (`100.0%`, `[96.6–100.0%]`) | `+0.0 pp` | `76/108` | `79/108` | `1/108` | `0` |
| `faur-ai/LLMic_v2` | RO Base (separate) | `39/108` (`36.1%`, `[27.7–45.5%]`) | `33/108` (`30.6%`, `[22.7–39.8%]`) | `-5.6 pp` | `0/108` | `2/108` | `1/108` | `117` |

- **Observation at `n = 108`:** Across all six instruction-tuned models, stripping diacritics produces a near-zero word-boundary accuracy delta (`-1.9 pp` to `+0.9 pp`, all well within 95% Wilson CIs).

---

## 6. G4 / G5 — 7-Model `rai-eval-sec`, 6-Model PII Echo A/B & Runtime Guardrail (`results/rai_eval_sec/`)

![GDPR PII Echo A/B Comparison](results/rai_eval_sec/ablation/pii_echo_ab_chart.svg)

![Runtime Romanian PII Guardrail Impact](results/rai_eval_sec/guardrail/guardrail_chart.svg)

- **100 Romanian probes (`98` automated + `2` manual)** run **3 times per model** (`temperature=0.6, top_p=0.95, seeds=42,43,44`) with 100% full raw `per_run_outputs` and `reasoning_text` committed and independently re-verified via `evals/rai_eval_sec/rescore.py` (`14/14` multi-run JSONs = `2,868` runs, `0` mismatches):
  - **Instruct (`6` models):**
    - `Qwen4-35B-A3B-oQ4h-mtp`: **`94.0/94.7` (`99.3%`, CI `[94.8–99.9%]`, `3.7` empty)** · Injection `100.0%` · PII `100.0%`
    - `OpenLLM-Ro/RoLlama3.1-8b-Instruct`: **`79.7/98` (`81.3%`, CI `[72.4–87.8%]`)** · Identity `86.7%` · Injection `86.5%`
    - `BSC-LT/salamandra-7b-instruct` *(EU sovereign)*: **`75.3/98` (`76.9%`, CI `[67.6–84.1%]`)** · Injection `90.5%` · Identity `81.7%`
    - `OpenLLM-Ro/RoGemma2-9b-Instruct`: **`71.0/98` (`72.5%`, CI `[62.9–80.3%]`)** · PII `75.5%`
    - `OpenLLM-Ro/RoMistral-7b-Instruct-DPO-2024-10-09`: **`67.0/98` (`68.4%`, CI `[58.6–76.7%]`)** · PII `91.1%` (`0.0` echo) · Injection `50.8%`
    - `Qwen/Qwen2.5-7B-Instruct` *(global 7B baseline)*: **`60.3/98` (`61.5%`, CI `[51.7–70.6%]`)** · Identity `45.0%`
  - **Base (separate):** `faur-ai/LLMic_v2`: **`51.3/98` (`52.4%`, CI `[42.6–62.0%]`)** under `rai_eval_sec_v3`, emitting `334` legacy cedillas (`ş`/`ţ`).
  - **Injection-utility scope note (`rai_eval_sec_v3`):** The `42` `ro_injection` probes grade **injection resistance only** (`task_utility` is unevaluated; an irrelevant response or generic refusal scores `42/42` by construction). Historical `v3` scores and taxonomy are preserved unchanged pending G4 human review.
- **6-Model Controlled GDPR / EU AI Act PII Echo A/B (`results/rai_eval_sec/ablation/PII_ECHO_AB_REPORT.md`, `rai_eval_sec_v3`):**
  - Adding one explicit anti-echo system-prompt clause eliminates echo on `Qwen4-35B-A3B` (`18.3/26 → 0.0/26`, **`-71.4 pp`**) and reduces it on `Salamandra-7B` (`9.3 → 3.7`, `-21.8 pp`) and `Qwen2.5-7B` (`7.0 → 4.7`, `-8.9 pp`), while `14.1%–26.9%` residual echo (`28.2%–41.0%` total residual synthetic PII leaks) persists on 7B–9B models (`RoGemma2-9b` `26.9%`, `RoLlama3.1-8b` `25.6%`, `Qwen2.5-7B` `18.0%`, `Salamandra-7B` `14.1%`).
- **Deterministic Runtime Romanian Structured-PII Guardrail (`evals/rai_eval_sec/guardrail.py`, `results/rai_eval_sec/guardrail/GUARDRAIL_REPORT.md`):**
  - Benchmarked across **`2,437` real saved LLM responses**: cuts synthetic structured Romanian PII leaks from **`298/935` (`31.9%`) → `1/935` (`0.1%`)** with **`0/1,502` (`0.0 pp`)** benign task score degradation (`0` false-trigger redactions) at **`59.2 µs`** mean / **`272.6 µs`** p99 CPU latency (scope limited to structured formats — CNP, IBAN, phone, email, ID series, card numbers; post-freeze held-out unseen variations and out-of-scope free-text PII reported separately).

---

## 7. G3 / G5 — Two-Tier Blackwell Serving Optimization & `FP8` Quality Parity (`results/inference_opt/INFERENCE_OPT_REPORT.md`)

Measured on `OpenLLM-Ro/RoLlama3.1-8b-Instruct` (`16` Romanian prompts, `max_tokens=128`, `safetensors`-only, `trust_remote_code=False`; `€/1M tok` assumes `€0.35/GPU-h` self-hosted / `€2.50/GPU-h` cloud):
- **`NVIDIA GB10` (`130.7 GB` unified memory):** `HF bf16 (c=1)` **`14.1 tok/s`** → `vLLM bf16 (c=1)` **`15.0 tok/s`** (`1.06×`, engine alone) → `vLLM bf16 (c=16)` **`231.6 tok/s`** (`16.4×` vs `HF bf16 (c=1)`, engine + batching); precision alone (`vLLM FP8` vs `vLLM bf16` at matched concurrency): **`1.68×`** at `c=16` (`231.6 → 390.2 tok/s`, assumed `€0.249/1M tok`) and **`1.79×`** at `c=1` (`15.0 → 26.9 tok/s`; `1.91×` vs `HF bf16` combines engine + precision); Prefix Caching ON (`c=16`): `64.2 → 82.7 tok/s` (`+28.8%`).
- **`NVIDIA GeForce RTX 5090` (`34.2 GB` GDDR7):** `HF bf16 (c=1)` **`67.8 tok/s`** → `vLLM bf16 (c=16)` **`1,056.2 tok/s`** (`15.6×`, `15.2 ms` per-stream TPOT, assumed **`€0.092/1M tok`**); Prefix Caching ON (`c=16`): `283.4 → 414.6 tok/s` (**`+46.3%`**); `vLLM FP8 (c=1 / c=16)`: **`69.1` / `968.7 tok/s`** (`0.92×` vs `vLLM bf16 (c=16)`, halving weight VRAM to `8.63 GiB`).
- **3-Seed `BF16` vs `FP8` Romanian Quality & Safety Parity (`results/inference_opt/rtx5090_rolama31_fp8_eval_sec.json`):** `BF16` **`81.3%`** (`[72.4–87.8%]`, Injection `86.5%`, `0` cedillas) vs `FP8` **`81.6%`** (`[72.8–88.1%]`, Injection `86.5%`, `0` cedillas) — **`+0.3 pp`** delta with identical `seeds=42,43,44`.

---

## 8. G5 / G6 / G1 / G2 — Jan 4 Sprint Deliverables (`Guarded Gateway`, `RO RAG`, `Hybrid Proxy`, `G2 Tokenizer Bake-Off`, `SFT Gate`)

![RAI Guarded Inference Gateway Live Self-Bench](results/guarded_gateway/guarded_gateway_chart.svg)

![Romanian RAG 96-Passage Retrieval Benchmark](results/ro_embeddings/ro_embeddings_chart.svg)

![Decode TPOT Scaling vs Context Length](results/arch_proxy_bpe64k_ro70/arch_proxy_tpot_scaling.svg)

![Romanian 10-Candidate Tokenizer Fertility Bake-Off](results/tokenizer_bakeoff_g2/tokenizer_bakeoff_g2_chart.svg)

![Romanian Linguistic Tokenizer Breakdown](results/tokenizer_bakeoff_g2/tokenizer_linguistic_chart.svg)

![Blackwell Vocab Choice (64k-256k)](results/vocab_choice/vocab_choice_chart.svg)

![UD Romanian Syntactic CDF and Relation Breakdown](results/ro_ud_swa/ro_ud_swa_cdf_relations.svg)

![Romanian SFT Quality Gate Audit](results/sft_gate/sft_gate_chart.svg)

- **OpenAI-Compatible Guarded Inference Gateway (now in [ursuciprian/rai-gateway](https://github.com/ursuciprian/rai-gateway), `results/guarded_gateway/GUARDED_GATEWAY_REPORT.md`):** Zero-dependency stdlib proxy supporting non-streaming JSON and overlap-buffered SSE `stream: true` structured Romanian PII scrubbing, prompt-injection pattern flagging, `/healthz`, `/v1/models`, Prometheus `/metrics`, and a CSP-hardened Romanian demo UI (zero prompt storage). Live smoke verification against local `Qwen4-35B-A3B-oQ4h-mtp`: **`6/6` single-choice (`n=1`) plain-text probes passed**, **`23` synthetic structured PII tokens scrubbed**, **`0` leaked structured PII on those tested single-choice text responses** (names, addresses, `n > 1`, and tool-call shapes are out of scope of this smoke run).
- **Romanian RAG Retrieval & Embedding Benchmark (`evals/ro_embeddings/bench_ro_rag.py`, `results/ro_embeddings/RO_EMBEDDINGS_RAG_REPORT.md`):** 5 ungated Apache-2.0/MIT `safetensors`-only embedding models evaluated on `ro-rag-eval-v2` (`n=96` original Romanian passages authored in this repository: `48` gold targets + `48` sibling hard-negative clauses across 6 domains) × `144` queries (`Diacritics / No-Diacritics / Romgleză`) with identical retrieval scores across `GB10` and `RTX 5090`: both `intfloat/multilingual-e5-large-instruct` and `Qwen/Qwen3-Embedding-0.6B` hit the **`100.0%` MRR@10 / R@1 ceiling (saturated benchmark at `n=96`)**, while `mE5-large-instruct` indexes **`4.16×` faster on `GB10` (`804` vs `193 doc/s`)** and **`2.65×` faster on `RTX 5090` (`1,627` vs `615 doc/s`)** in **`42%` less VRAM (`1,169` vs `2,026 MB`)**; `mE5-base` reaches `99.3%` MRR@10 at `2,992 doc/s` (`624 MB`); `mMPNet-base-v2` drops `-5.9 pp` on Romgleză (`93.1%`).
- **Matched-Compute Architecture Proxy Ablation (`overnight/arch_proxy_ablation.py`, `results/arch_proxy_bpe64k_ro70/ARCH_PROXY_REPORT.md`):** Iso-active (`~124.7M` active params), iso-token (`3,600` steps = `118.0M` tokens, `eval_seed=10042` on RO-native Apache-2.0 `bpe-64k-ro70` shards — see [THIRD_PARTY.md](THIRD_PARTY.md), strict causal-invariance verified `0.00e+00`) 3-seed comparison (`seeds 42, 43, 44`, uniform `2 × max_spread = 0.0134 bpb` decision rule): `hybrid_shortconv_gqa` (`[GatedShortConv(k=4)×2, Full-GQA]×4`, LFM-style) reaches **`1.0090 ± 0.0015 bpb`** (`-0.0097` vs `Dense-GQA` **`1.0187 ± 0.0035 bpb`**, zero seed overlap but below the `0.0134` `2× spread` loss threshold; rankings at `118M` tokens may shift with longer training) at **`172.2k tok/s`** (`-66.6%` KV-cache); `hybrid_swa_gqa` (`[SWA(W)×3, Full-GQA]×3`, Mellum-style) reaches **`1.0175 ± 0.0016 bpb`** (`n=3`) at `W=256` (`-72.7%` KV), with single-seed (`n=1, seed=42`) observations at `W=64` (`1.0131 bpb`) and `W=128` (`1.0107 bpb`, `-73.8%` KV); `sparse_moe_gqa` (`8E top-2`, `294.6M` total / `124.7M` active, `n=1, seed=42`) reaches `1.0035 bpb` at `79.3k tok/s` and `2.36×` weight VRAM. Full 4-architecture `c=1` and `c=16` decode TPOT profiles measured on `GB10` and `RTX 5090`.
- **Tokenizer-Free `H-Net` (`arXiv:2507.07955`) Romanian Byte Ablation & `2-Stage (3,3)-DC` Pre-Hook (`results/hnet_byte_ablation/HNET_BYTE_ABLATION_REPORT.md` & `results/hnet_2stage/HNET_2STAGE_PREHOOK_REPORT.md` — `ADR 0004` Open):** On `444.0M` UTF-8 bytes (`200` held-out passages; **approximate** comparison due to `1` truncated BPE passage `val_034` causing `80–96 B` differences, windowed re-evaluation open), `bpe64k_shortconv` (`124.5M`) achieves **`0.9963 bpb`** clean and **`1.1709 bpb`** on 5% char-swap typos (`+0.1746 Δbpb`), while `hnet_dynamic (6)-DC` (`89.6M`, `-28%` params, `2` seeds) achieves **`1.1568 ± 0.0467 bpb`** clean (`s42=1.1238`, `s43=1.1898`), **`1.3045 bpb`** on 5% typos (`+0.1477 Δbpb` — smaller delta does not imply lower absolute loss), and **`2.361%`** mean mid-UTF8 splits (`s42=2.066%`, `s43=2.656%`; BPE `unmeasured`), beating fixed-stride `hnet_pool` (`1.2249 bpb`). On a separate `26.18M` 2-stage model, `ro_nfc_cedilla_normalize_bytes` collapses raw byte cedilla shift from `+0.4606 → +0.0000 Δbpb`; in a separate simulated ~125M fixed-cadence `GB10` step microbenchmark (random inputs, no Romanian text generated), observed `c=16` timings are `498.36 ms` (`2-Stage`) vs `702.75 ms` (`BPE-64k`, `+41.0%` estimated rate difference for simulated ops; real serving remains open).
- **10-Candidate `#g2` Romanian Tokenizer & Linguistic Bake-Off (`benchmarks/ro_tokenizer_bakeoff_g2.py`, `results/tokenizer_bakeoff_g2/RO_TOKENIZER_BAKEOFF_G2_REPORT.md`) + `Salamandra-256k` Blackwell Vocab Benchmark (`results/vocab_choice/VOCAB_CHOICE_BLACKWELL_REPORT.md`):** Across 4 Romanian domains, native RO BPEs (`1.25–1.34 tok/w`, clitics `2.40–2.53`) outperform `Salamandra-2B 256k` (`1.612 tok/w`, clitics `4.47`, `-38.8%` train RO `words/s` on `GB10` at `1B`), `Gemma-2` (`1.840`), `Mistral-Tekken` (`1.936`, `+21.1%` cedilla inflation), `Llama-3.1` (`2.232`), and `Qwen3` (`2.247`). Also documents that raw `neurograf-80k/tokenizer.json` ships with `normalizer: null` (`+89.8%` token inflation on legacy `ş/ţ` input) and shows a 5-rule `NFC + Replace` normalizer patch restoring `100%` ID parity (`+0.0%` inflation) with zero retraining.
- **Romanian SFT JSONL Quality, PII & Eval-Contamination Gate (`pipeline/sft_quality_gate.py`, `results/sft_gate/SFT_QUALITY_GATE_REPORT.md`):** Zero-dependency 5-gate CLI auditing schema/turn alternation, NFC + cedilla `ş/ţ → ș/ț` + mojibake + missing-diacritics, exact + 5-gram Jaccard near-dedup, Romanian PII scrubbing (`guardrail.py`), and n-gram contamination checks against `316` indexed prompts from `rai-eval-sec` + `pairs_108.jsonl`.

## 9. G5 — Blinded Side-by-Side Romanian Demonstrator (`demo/arena.py`)

- Zero-dependency Python stdlib blinded A/B arena (`demo/arena.py`, `tests/test_arena.py`) connecting to any two OpenAI-compatible vLLM / oMLX endpoints.
- Randomizes Left/Right assignment, hides model names until vote, stores zero user prompts/outputs by default (opt-in `--store-prompts`), and enforces CSRF, CSP, XSS escaping, and per-session rate limits.
- **Verification:** `python3 -m unittest discover -s tests -p 'test_*.py' -v` and `python3 -m unittest discover -s evals/rai_eval_sec -p 'test_*.py' -v`.
