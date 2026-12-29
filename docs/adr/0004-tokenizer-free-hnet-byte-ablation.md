# 0004. Evaluate Tokenizer-Free `H-Net` (`arXiv:2507.07955`) as a Matched-Byte Research Track Alongside `bpe-64k-ro70`

Date: 2026-12-29
Status: Proposed (Protocol verified & byte shards prepared; 4-arm matched-byte GPU ablation queued in Issue #3)

![Romanian Linguistic Tokenizer Breakdown](../../results/tokenizer_bakeoff_g2/tokenizer_linguistic_chart.svg)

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

Adopt **Option C**: keep `bpe-64k-ro70` as the default Sprint 01 serving-compatible tokenizer while executing the matched-byte 1-stage `H-Net` (`(6)-DC`) Romanian ablation (`Issue #3`) to quantify clean `bpb`, noise robustness (`Δbpb`), UTF-8 diacritic integrity, and learned Romanian chunk boundaries before deciding on a `2-stage (3,3)-DC` scale-up (`Issue #5`).

## Consequences

- Produces apples-to-apples Romanian data on tokenizer-free vs BPE-64k without delaying `Jan 4` / `Jan 20` production serving milestones.
- Enforces strict byte-level causal invariance (`max_diff < 1e-4`) and exact passage-level byte normalization (`0` denominator bias).
- Reversal/promotion cost is low: if 1-stage H-Net demonstrates compelling robustness/quality trade-offs, `Issue #5` promotes it to 2-stage `(3,3)-DC` scaling.
