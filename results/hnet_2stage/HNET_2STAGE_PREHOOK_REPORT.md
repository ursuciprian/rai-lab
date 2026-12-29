# 2-Stage H-Net `(3,3)-DC` & Romanian UTF-8 Byte Pre-Normalizer

## What Is Tested, Architecture Roles & Engineering Decision

- **Task:** Tests two separate components for tokenizer-free byte-level Romanian modeling (`H-Net`, `arXiv:2507.07955`): (1) a deterministic `NFC + ş/ţ → ș/ț` UTF-8 byte pre-normalizer (`ro_nfc_cedilla_normalize_bytes`), evaluated on a trained `26.18M`-parameter 2-Stage `(3,3)-DC` model (Experiment 4a), and (2) analytical scaling projections (`125M–3B`) plus a **separate** simulated ~125M fixed-cadence step microbenchmark on `NVIDIA GB10` (`bf16`, `4k` context, `c=1` and `c=16`, random inputs, no Romanian text generated — Experiment 4b).
- **Why these baselines are compared:** `BPE-64k Hybrid-ShortConv (2:1)` is the subword baseline (`ADR 0001`/`0002`); `1-Stage (6)-DC` is the flat byte-chunking control; `2-Stage (3,3)-DC` tests nested hierarchical compression and pre-hook cedilla parity.
- **What this verifies vs what stays open:** The deterministic pre-hook eliminates legacy cedilla degradation on the `26.18M` byte model (`Δbpb +0.4606 → +0.0000` on 200 passages at `16.1 MB/s`). In the separate simulated step microbenchmark (`c=16`, `4k` context), observed GPU timings are `702.75 ms` (`BPE-64k`) vs `498.36 ms` (`2-Stage (3,3)-DC`), a **`+41.0%` estimated throughput difference for those simulated fixed-schedule operations** (`c=1`: `190.12 ms` vs `349.19 ms`). **No Romanian text is generated and real serving performance remains open / unmeasured.**

![2-Stage H-Net Scaling & Pre-Hook](hnet_2stage_crossover_chart.svg)

## 1. Deterministic Romanian UTF-8 Byte Pre-Normalizer (`ro_nfc_cedilla_normalize_bytes`)

Raw UTF-8 byte models see unseen byte pairs (`\xc5\x9f`/`\xc5\xa3`) whenever legacy Romanian cedillas (`ş`/`ţ`) or decomposed NFD strings appear in web scrapes (`41.0%` of FineWeb-2 RO, `37.3%` of Fulg). Placing a deterministic 1-pass `NFC + Replace(ş/ţ → ș/ț) + zero-width strip` hook before H-Net byte embedding eliminates cedilla distribution shift while remaining 100% tokenizer-free:

| Input Condition | Throughput (MB/s) | Latency (µs / KB) | Exact Parity vs Canonical Comma-Below UTF-8 |
|---|---:|---:|---|
| Legacy Cedillas (`ş/ţ/Ş/Ţ`) | **16.1** | **63.44** | `True` |
| Decomposed NFD + Cedillas (`-8.65%` bytes) | **16.4** | **62.49** | `True` |
| Pure ASCII Fast Path | **28444.4** | <0.2 | `True` |

## 2. 2-Stage `(3,3)-DC` vs 1-Stage `(6)-DC` vs `BPE-64k Hybrid-ShortConv (2:1)` Scaling

Analytical comparison per **100 KB Romanian document** (`bpe-64k-ro70`, see [THIRD_PARTY.md](../../THIRD_PARTY.md), measured `3.7636 bytes/token` vs `6.0 bytes/chunk` 1-stage vs `9.0 bytes/chunk` 2-stage):

| Scale | Main Seq Len (`BPE` / `1-Stg` / `2-Stg`) | BF16 KV-Cache MB (`BPE 2:1` / `1-Stg` / `2-Stg`) | Vocab Embed Share (`BPE-64k` / `Byte-256`) | Main Attn FLOPs (`2-Stg` vs Dense BPE) |
|---|---|---|---:|---:|
| `125M (Proxy)` | `26,570` / `16,667` / **`11,111`** | `103.8` / `130.2` / **`65.1`** | `40.3%` / **`0.157%`** | **`8.7%`** |
| `300M (Base)` | `26,570` / `16,667` / **`11,111`** | `207.6` / `260.4` / **`130.2`** | `22.4%` / **`0.087%`** | **`8.7%`** |
| `760M (Crossover)` | `26,570` / `16,667` / **`11,111`** | `311.4` / `390.6` / **`195.3`** | `13.2%` / **`0.052%`** | **`8.7%`** |
| `1.3B (Sprint 02)` | `26,570` / `16,667` / **`11,111`** | `415.2` / `520.8` / **`260.4`** | `10.3%` / **`0.040%`** | **`8.7%`** |
| `3.0B (Target)` | `26,570` / `16,667` / **`11,111`** | `1037.9` / `1367.2` / **`694.4`** | `5.6%` / **`0.022%`** | **`8.7%`** |

## 3. PyTorch `HNet2StageByteLM` Verification

- **Strict Byte-Level Causal Invariance (both nested DC stages):** `torch_available=True`, `max_abs_diff=0.0`, `passed=True`.
- **Crossover Roadmap (`H-Net`, `arXiv:2507.07955`):** At `<= 125M` / `444M bytes`, 1-stage `(6)-DC` establishes the proxy baseline; 2-stage `(3,3)-DC` targets the `>= 30B`-byte / `760M–1.3B` crossover regime where `BPE-64k` still spends `7–13%` of parameters on the vocabulary table while `(3,3)-DC` cuts main-backbone attention cost to `8.7%` of dense BPE.

## 4. Separate `NVIDIA GB10` GPU Experiments (Stored in `dgx02_hnet_2stage_gpu_bench.json`)

![NVIDIA GB10 26.18M Pre-Hook & Simulated Step Microbenchmark](hnet_2stage_gpu_bench_chart.svg)

> **Experiment separation:** `dgx02_hnet_2stage_gpu_bench.json` records **two independent measurements**: (4a) a live `26.18M`-parameter 2-Stage `(3,3)-DC` model trained for `600` steps to test `ro_nfc_cedilla_normalize_bytes` on 200 Romanian passages, and (4b) a **synthetic ~125M-shape step microbenchmark** (`_bench_autoregressive_decode_cuda`) using random hidden tensors, fixed-schedule stage invocations, last-slot KV overwrite, and discarded `lm_head` outputs. Experiment 4b generates **no Romanian text** and does not measure end-to-end serving.

### 4a. Trained `26.18M` 2-Stage Model — Raw UTF-8 vs `ro_nfc_cedilla_normalize_bytes` Pre-Hook (200 Passages)

- **Run parameters:** `26,182,400` params, strict causal invariance `max_abs_diff = 0.00e+00` (`PASS`), `600` steps (`19.7M` UTF-8 bytes in `125.8s`), learned hierarchical compression **`N_eff = 7.66×`** (`f1=0.441`, `f2=0.296`).

| Condition | Raw UTF-8 (`bpb`) | Δ vs Clean (Raw) | With RO Pre-Hook (`bpb`) | Δ vs Clean (Pre-Hook) |
|---|---:|---:|---:|---:|
| Clean RO | `1.8926` | `+0.0000` | **`1.8959`** | **`+0.0000`** |
| 5% Char-Swap Typos | `1.9840` | `+0.0914` | **`1.9874`** | **`+0.0915`** |
| Plain ASCII | `2.3438` | `+0.4512` | **`2.3472`** | **`+0.4513`** |
| Legacy Cedillas (`ş/ţ`) | `2.3532` | `+0.4606` | **`1.8959`** | **`+0.0000`** |

### 4b. Simulated ~125M Step Microbenchmark (`bf16`, `4k` Context, Random Inputs, No Text Generated)

- **What `_bench_autoregressive_decode_cuda` actually runs:** random `torch.randn` hidden states (no embeddings or sampling), fixed `kv_cache` buffers updated only at the last slot (`[:, :, -1:, :]`), fixed modulo stage invocations (`si % 3 == 0`, `si % 9 == 0`, not learned dynamic routing), discarded output-projection (`lm_head`) logits, and a single unrepeated CUDA timing pass per `(arch, batch_size)`.
- **Explicit conversion assumptions & units:** `256` simulated byte steps; `BPE-64k` uses `round(256 / 3.7636) = 68` steps (`3.7636 bytes/BPE-token`); `1-Stage` uses `round(256 / 6.0) = 43` main steps; `2-Stage` uses `round(256 / 3.0) = 85` stage-1 and `28` stage-2 main steps (`si % 9 == 0` for `si in 0..255` with `< 29`). Nominal word-equivalent rates divide simulated bytes by **`5.10 bytes/word`** (`256 / 5.10 = 50.196` nominal words); **no Romanian words or text are generated**.

| Batch | Architecture | Sim. Outer / Main Steps | Observed GPU Time (`ms / 256 sim. B`) | Est. Sim. Byte Rate (`sim. B/s`, agg) | Est. Time / Nominal Word (`ms`, `5.10 B/w`) | Est. Nominal Word-Equiv. Rate (`5.10 B/w`, no text) |
|---:|---|---:|---:|---:|---:|---:|
| `c=1` | `bpe64k_hybrid_shortconv` | `68` / `68` | **190.12** | `1,346.5` | `3.788` | `264.0` |
| `c=1` | `hnet_1stage_dc6` | `256` / `43` | **343.58** | `745.1` | `6.845` | `146.1` |
| `c=1` | `hnet_2stage_dc33` | `256` / `28` | **349.19** | `733.1` | `6.957` | `143.7` |
| `c=16` | `bpe64k_hybrid_shortconv` | `68` / `68` | **702.75** | `5,828.6` | `14.000` | `1,142.9` |
| `c=16` | `hnet_1stage_dc6` | `256` / `43` | **939.42** | `4,360.1` | `18.715` | `854.9` |
| `c=16` | `hnet_2stage_dc33` | `256` / `28` | **498.36** | `8,219.0` | `9.928` | `1,611.6` |

- **Delimited observation (simulated operations only):** At `batch=16` (`4k` context), observed GPU timings are **`702.75 ms`** (`bpe64k_hybrid_shortconv`) vs **`498.36 ms`** (`hnet_2stage_dc33`), corresponding to a **`+41.0%` estimated throughput difference for these simulated fixed-schedule operations** (`c=1`: `190.12 ms` vs `349.19 ms`). Because no hardware memory-bandwidth counters were collected and no real decoding took place, this report makes **no claim of serving superiority** and **no causal attribution to memory bandwidth**.
- **Open experiment (required before any serving claim):** To evaluate real serving throughput, run trained checkpoints for both architectures with real dynamic routing, incremental KV-cache append/update, full end-to-end autoregressive decoding on identical Romanian generation tasks, repeated timing trials, and GPU bandwidth/utilization counters. **Status: OPEN.**
