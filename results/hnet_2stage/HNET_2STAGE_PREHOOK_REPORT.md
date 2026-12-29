# 2-Stage H-Net `(3,3)-DC` & Romanian UTF-8 Byte Pre-Normalizer

## What Is Tested, Architecture Roles & Engineering Decision

- **Task:** Tests two engineering upgrades for tokenizer-free byte-level Romanian modeling (`H-Net`, `arXiv:2507.07955`): (1) a deterministic `NFC + ş/ţ → ș/ț` UTF-8 byte pre-normalizer (`ro_nfc_cedilla_normalize_bytes`), and (2) a nested **2-Stage `(3,3)-DC` (`~9×` compression)** architecture benchmarked analytically (`125M–3B`) and live on `NVIDIA GB10` (`bf16` decode at `4k` context, `c=1` vs `c=16`).
- **Why these baselines are compared:** `BPE-64k Hybrid-ShortConv (2:1)` is the subword production baseline (`ADR 0001`/`0002`); `1-Stage (6)-DC` is the flat byte-chunking control; `2-Stage (3,3)-DC` tests whether hierarchical compression closes both the KV-cache and batched decode gap while keeping a `256`-way byte head.
- **What this fixes:** Completely eliminates legacy cedilla degradation on raw byte models (`Δbpb +0.4606 → +0.0000` on 200 passages at `16.2 MB/s`) and reveals the serving crossover: `BPE-64k` stays `1.84×` faster at consumer `c=1`, while `2-Stage (3,3)-DC` overtakes `BPE-64k` by **`+41.0%` (`1,611.6` vs `1,142.9 RO words/s`)** at batched `c=16` (`4k` context).

![2-Stage H-Net Scaling & Pre-Hook](hnet_2stage_crossover_chart.svg)

## 1. Deterministic Romanian UTF-8 Byte Pre-Normalizer (`ro_nfc_cedilla_normalize_bytes`)

Raw UTF-8 byte models see unseen byte pairs (`\xc5\x9f`/`\xc5\xa3`) whenever legacy Romanian cedillas (`ş`/`ţ`) or decomposed NFD strings appear in web scrapes (`41.0%` of FineWeb-2 RO, `37.3%` of Fulg). Placing a deterministic 1-pass `NFC + Replace(ş/ţ → ș/ț) + zero-width strip` hook before H-Net byte embedding eliminates cedilla distribution shift while remaining 100% tokenizer-free:

| Input Condition | Throughput (MB/s) | Latency (µs / KB) | Exact Parity vs Canonical Comma-Below UTF-8 |
|---|---:|---:|---|
| Legacy Cedillas (`ş/ţ/Ş/Ţ`) | **16.1** | **63.44** | `True` |
| Decomposed NFD + Cedillas (`-8.65%` bytes) | **16.4** | **62.49** | `True` |
| Pure ASCII Fast Path | **28444.4** | <0.2 | `True` |

## 2. 2-Stage `(3,3)-DC` vs 1-Stage `(6)-DC` vs `BPE-64k Hybrid-ShortConv (2:1)` Scaling

Analytical comparison per **100 KB Romanian document** (`bpe-64k-ro70` measured `3.7636 bytes/token` vs `6.0 bytes/chunk` 1-stage vs `9.0 bytes/chunk` 2-stage):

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

## 4. Empirical `NVIDIA GB10` GPU Verification (Pre-Hook Parity & Autoregressive Decode Latency)

![NVIDIA GB10 2-Stage H-Net Pre-Hook & Decode Benchmark](hnet_2stage_gpu_bench_chart.svg)

- **Live CUDA `2-Stage (3,3)-DC` Run:** `26,182,400` params, strict causal invariance `max_abs_diff = 0.00e+00` (`PASS`), `600` steps (`19.7M` UTF-8 bytes in `125.8s`), learned hierarchical compression **`N_eff = 7.66×`** (`f1=0.441`, `f2=0.296`).

### 4a. 200-Passage Romanian Evaluation — Raw UTF-8 vs `ro_nfc_cedilla_normalize_bytes` Pre-Hook

| Condition | Raw UTF-8 (`bpb`) | Δ vs Clean (Raw) | With RO Pre-Hook (`bpb`) | Δ vs Clean (Pre-Hook) |
|---|---:|---:|---:|---:|
| Clean RO | `1.8926` | `+0.0000` | **`1.8959`** | **`+0.0000`** |
| 5% Char-Swap Typos | `1.9840` | `+0.0914` | **`1.9874`** | **`+0.0915`** |
| Plain ASCII | `2.3438` | `+0.4512` | **`2.3472`** | **`+0.4513`** |
| Legacy Cedillas (`ş/ţ`) | `2.3532` | `+0.4606` | **`1.8959`** | **`+0.0000`** |

### 4b. Autoregressive Chunk-Adaptive Decode Latency (`bf16`, `4k` Context, `256` UTF-8 Bytes ≈ `50` RO Words)

| Batch | Architecture | Outer / Main Steps | `ms / 256B` | `ms / RO-word` | Agg Throughput (`RO words/s`) |
|---:|---|---:|---:|---:|---:|
| `c=1` | `bpe64k_hybrid_shortconv` | `68` / `68` | 190.12 | **3.788** | **264.0** |
| `c=1` | `hnet_1stage_dc6` | `256` / `43` | 343.58 | **6.845** | **146.1** |
| `c=1` | `hnet_2stage_dc33` | `256` / `28` | 349.19 | **6.957** | **143.7** |
| `c=16` | `bpe64k_hybrid_shortconv` | `68` / `68` | 702.75 | **14.000** | **1,142.9** |
| `c=16` | `hnet_1stage_dc6` | `256` / `43` | 939.42 | **18.715** | **854.9** |
| `c=16` | `hnet_2stage_dc33` | `256` / `28` | 498.36 | **9.928** | **1,611.6** |

- **Key Finding (`c=1` vs `c=16` Crossover):** On consumer single-stream `c=1` decode, `BPE-64k Hybrid-ShortConv` leads (`3.788` vs `6.957 ms/RO-word`, `1.84×` faster) because `c=1` is step-launch / weight-read bound (`68` BPE steps vs `256` byte steps). On **batched institutional serving (`c=16`, `4k` context)**, decode becomes KV-cache bandwidth bound and **`2-Stage (3,3)-DC` H-Net overtakes `BPE-64k Hybrid-ShortConv` (`1,611.6` vs `1,142.9 RO words/s`, `+41.0%`)** by invoking the main GQA backbone only `1/9` of byte steps over a `2.4×` shorter KV cache with a `256`-way byte head.
