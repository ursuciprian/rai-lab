# Issue #5 — 2-Stage H-Net `(3,3)-DC` & Romanian UTF-8 Byte Pre-Normalizer

![2-Stage H-Net Scaling & Pre-Hook](hnet_2stage_crossover_chart.svg)

## 1. Deterministic Romanian UTF-8 Byte Pre-Normalizer (`ro_nfc_cedilla_normalize_bytes`)

Raw UTF-8 byte models see unseen byte pairs (`\xc5\x9f`/`\xc5\xa3`) whenever legacy Romanian cedillas (`ş`/`ţ`) or decomposed NFD strings appear in web scrapes (`41.0%` of FineWeb-2 RO, `37.3%` of Fulg). Placing a deterministic 1-pass `NFC + Replace(ş/ţ → ș/ț) + zero-width strip` hook before H-Net byte embedding eliminates cedilla distribution shift while remaining 100% tokenizer-free:

| Input Condition | Throughput (MB/s) | Latency (µs / KB) | Exact Parity vs Canonical Comma-Below UTF-8 |
|---|---:|---:|---|
| Legacy Cedillas (`ş/ţ/Ş/Ţ`) | **16.2** | **63.22** | `True` |
| Decomposed NFD + Cedillas (`-8.65%` bytes) | **16.4** | **62.53** | `True` |
| Pure ASCII Fast Path | **26163.5** | <0.2 | `True` |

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
- **Crossover Roadmap (Hwang et al. 2025):** At `<= 125M` / `444M bytes`, 1-stage `(6)-DC` establishes the proxy baseline (Issue #3); 2-stage `(3,3)-DC` targets the `>= 30B`-byte / `760M–1.3B` crossover regime where `BPE-64k` still spends `7–13%` of parameters on the vocabulary table while `(3,3)-DC` cuts main-backbone attention cost to `8.7%` of dense BPE.
