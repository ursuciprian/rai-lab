# 0004. Evaluate Tokenizer-Free `H-Net` (`arXiv:2507.07955`) as a Matched-Byte Research Track Alongside `bpe-64k-ro70`

Date: 2026-12-29
Status: Proposed / Open (approximate 1-stage comparison & GB10 pre-hook complete; windowed BPE re-evaluation and real serving benchmark remain open)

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
- ✅ Keeps `bpe-64k-ro70` (`ADR 0002`) as the production-ready Sprint 01 path while running a controlled 4-arm matched-byte (`444.1M` UTF-8 bytes) ablation (`hnet_dynamic`, `hnet_space`, `hnet_pool`, `bpe64k_shortconv`) on `200` held-out Romanian passages under Clean, Plain ASCII, Cedilla, and 5% Char-Swap Typo conditions.
- ❌ Adds ~1–2 hours of homelab Blackwell compute and maintenance of `overnight/hnet_byte_ablation.py`.

## Decision

Keep **Option C** as **Proposed / Open** while preserving the current proxy findings (`results/hnet_byte_ablation/HNET_BYTE_ABLATION_REPORT.md` and `results/hnet_2stage/HNET_2STAGE_PREHOOK_REPORT.md`) with explicit caveats:
- Keep `bpe-64k-ro70` ([THIRD_PARTY.md](../../THIRD_PARTY.md)) + mandatory `NFC + ş/ţ → ș/ț` normalizer (`ADR 0002`, Proposed) as the **primary `1B–3B` pretraining track**: in the saved proxy run (`~444M` bytes, **approximate** BPE vs H-Net byte comparison due to `1` truncated passage `val_034` causing `80–96 B` differences out of `~391 KB`), `bpe64k_shortconv` reaches `0.9963 bpb` clean and **`1.1709 bpb`** under 5% char-swap typos (`+0.1746 Δbpb`), vs `hnet_dynamic` **`1.1568 ± 0.0467 bpb`** clean and **`1.3045 bpb`** under 5% typos (`+0.1477 Δbpb` — smaller delta does not imply lower absolute loss).
- Maintain **`2-Stage (3,3)-DC` H-Net + `ro_nfc_cedilla_normalize_bytes`** as an **open byte-level research track**:
  - Across the 200 clean Romanian passages, `hnet_dynamic`'s mid-UTF-8 split rate is **`2.361%`** (simple arithmetic mean of `seed=42`: `2.066%` and `seed=43`: `2.656%`; `bpe64k_shortconv` is **`unmeasured`**). Single-seed diagnostic probes (`seed=42`) do not generalize to `0.0%` corpus-wide.
  - On the separate `26.18M`-parameter `NVIDIA GB10` 2-stage model, `ro_nfc_cedilla_normalize_bytes` eliminates legacy cedilla shift (`+0.4606 → +0.0000 Δbpb`).
  - On the separate synthetic ~125M fixed-cadence step microbenchmark (`bf16`, `4k` context, random inputs, last-slot KV overwrite, discarded `lm_head`, no Romanian text generated), observed GPU timings at `batch=16` are `702.75 ms` (`BPE-64k`) vs `498.36 ms` (`2-Stage (3,3)-DC`), a **`+41.0%` estimated throughput difference for those simulated operations** (`c=1`: `190.12 ms` vs `349.19 ms`). No serving superiority or memory-bandwidth attribution is claimed.

## Consequences & Open Criteria to Close ADR 0004

- Produces directional Romanian data on tokenizer-free vs BPE-64k without delaying `Jan 4` / `Jan 20` milestones, while refusing premature closure.
- **Open item 1 (exact byte parity):** Re-run the BPE vs H-Net 200-passage comparison with persisted checkpoints and the fixed full-window BPE evaluator (`Δ = 0 B`, `0` truncations across all 4 conditions) and measure BPE UTF-8 split behavior directly.
- **Open item 2 (real serving benchmark):** Evaluate trained checkpoints with real dynamic routing, incremental KV-cache updates, full autoregressive Romanian text generation on identical tasks, repeated timing trials, and hardware counters before making any serving claim.
