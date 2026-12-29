# 0004. Evaluate Tokenizer-Free `H-Net` (`arXiv:2507.07955`) as a Matched-Byte Research Track Alongside `bpe-64k-ro70`

Date: 2026-12-29
Status: Accepted (4-arm matched-byte 1-Stage H-Net ablation & 2-Stage (3,3)-DC GB10 pre-hook/decode verification complete)

![H-Net vs BPE-64k Romanian Passage bpb and Robustness](../../results/hnet_byte_ablation/hnet_bpb_and_robustness_chart.svg)

## Context

Fixed subword tokenizers create three structural failure modes on real-world Romanian: (1) heavy embedding/`lm_head` parameter budgets (`49.15M` params for `64k × 768d`, or `39.4%` of a `125M` model), (2) brittle fragmentation under typos, user slang, and unnormalized cedillas (`ş/ţ`), and (3) inability to adapt boundary granularity across morphologically rich Romanian clitics (`și-a`, `văzându-le`) and suffixes (`constituționalității`). `H-Net` (`arXiv:2507.07955`) replaces fixed BPE with end-to-end learned hierarchical dynamic chunking directly over raw UTF-8 bytes (`vocab=256`).

## Options considered

### Option A: Commit Immediately to Tokenizer-Free `H-Net` for Sprint 01 `1B–3B` Pretraining
- ✅ Eliminates `99.7%` of embedding parameters (`0.13M` vs `49.15M`), learns content-adaptive boundaries, and shows strong character-noise robustness at scale.
- ❌ Paper crossover vs BPE occurs at `>= 30B` bytes (`760M–1.3B` 2-stage H-Net); lacks drop-in `vLLM` / `SGLang` serving support today and risks lower clean-text throughput at `<1B` proxy budgets.

### Option B: Ignore Tokenizer-Free Architectures Completely
- ✅ Zero engineering overhead; stays 100% inside standard BPE Transformer tooling.
- ❌ Misses empirical Romanian evidence on whether learned dynamic chunking avoids mid-UTF8 diacritic splits (`ă/â/î/ș/ț`) and handles Romanian typos/clitics better than fixed BPE.

### Option C: Controlled Matched-Byte 1-Stage `H-Net` Proxy Ablation Alongside `bpe-64k-ro70`
- ✅ Keeps `bpe-64k-ro70` (`ADR 0002`) as the production-ready Sprint 01 path while running a strictly controlled 4-arm matched-byte (`444.1M` UTF-8 bytes) ablation (`hnet_dynamic`, `hnet_space`, `hnet_pool`, `bpe64k_shortconv`) on the exact same `200` held-out Romanian passages under Clean, Plain ASCII, Cedilla, and 5% Char-Swap Typo conditions using exact passage-level `-log2 P(x | '\n') / N_utf8_bytes`.
- ❌ Adds ~1–2 hours of homelab Blackwell compute and maintenance of `overnight/hnet_byte_ablation.py`.

## Decision

Adopt **Option C** (now empirically completed across `results/hnet_byte_ablation/HNET_BYTE_ABLATION_REPORT.md` and `results/hnet_2stage/HNET_2STAGE_PREHOOK_REPORT.md`):
- Keep `bpe-64k-ro70` + mandatory `NFC + ş/ţ → ș/ț` normalizer (`ADR 0002`) as the **primary `1B–3B` pretraining & consumer `c=1` serving track** (`0.9963 bpb` clean vs `1.1568 ± 0.0467 bpb` 1-Stage H-Net at `444M` bytes; `1.84×` faster `c=1` decode).
- Maintain **`2-Stage (3,3)-DC` H-Net + `ro_nfc_cedilla_normalize_bytes`** as the **long-horizon byte-level research track**: `1-Stage H-Net` already shows a `15.4%` smaller char-typo degradation (`+0.1477` vs `+0.1746 Δbpb`) and learns full Romanian morphological units with `0.0%` mid-UTF8 diacritic splits, the byte pre-normalizer completely eliminates legacy cedilla shift (`+0.4606 → +0.0000 Δbpb`), and live `NVIDIA GB10` `bf16` profiling shows `2-Stage (3,3)-DC` overtakes `BPE-64k` by **`+41.0%` (`1,611.6` vs `1,142.9 RO words/s`)** at batched `c=16` (`4k` context).

## Consequences

- Produces apples-to-apples Romanian data on tokenizer-free vs BPE-64k without delaying `Jan 4` / `Jan 20` production serving milestones.
- Enforces strict byte-level causal invariance (`max_diff < 1e-4`) and exact passage-level byte normalization (`0` denominator bias).
- Reversal/promotion cost is low: if 1-stage H-Net demonstrates compelling robustness/quality trade-offs, `Issue #5` promotes it to 2-stage `(3,3)-DC` scaling.
