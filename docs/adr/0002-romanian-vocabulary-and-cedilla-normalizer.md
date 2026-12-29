# 0002. Lock `64k–96k` RO-Native BPE Vocabulary with Mandatory `NFC + Cedilla` Normalizer

Date: 2026-12-29
Status: Proposed (input for #g1 / #g2 working-group discussion)

![Blackwell Vocab Choice (64k-256k)](../../results/vocab_choice/vocab_choice_chart.svg)

![Romanian 10-Candidate Tokenizer Fertility Bake-Off](../../results/tokenizer_bakeoff_g2/tokenizer_bakeoff_g2_chart.svg)

## Context

In `#g1` and `#g2`, contributors proposed reusing existing multilingual tokenizers (`Llama-3.1 128k`, `Qwen3 152k`, `BSC-LT/salamandra-2b 256k`), adopting `neurograf-80k`, or training a Romanian-native `64k–96k` BPE from scratch. Tokenizer choice directly determines effective Romanian words/sec during training, `lm_head` decode latency on Blackwell GPUs, KV-cache density, and resilience against real-world legacy Windows/PDF cedilla diacritics (`ş/ţ` vs standard comma-below `ș/ț`).

## Options considered

### Option A: Reuse General Multilingual Tokenizer (`Llama-3.1` / `Qwen3` / `Gemma-2`)
- ✅ Zero tokenizer training effort; seamless weight initialization from English-centric base checkpoints.
- ❌ Severe Romanian token inflation (`1.84–2.25 tok/w` vs `1.28–1.34` native, `+67%` to `+76%` more tokens), inflating quadratic prefill FLOPs by `2.8×` and shrinking SWA linguistic coverage by `-40%`.

### Option B: Reuse EU Sovereign `BSC-LT/salamandra-2b` (`256k` vocab, 35 EU languages)
- ✅ Better Romanian compression (`1.612 tok/w`) than general multilingual tokenizers and strong pan-EU coverage.
- ❌ Still `+21%` to `+26%` higher fertility than RO-native `64k–96k` (clitics `4.47` vs `2.40–2.53`) and suffers a **`-38.8%` effective Romanian training throughput penalty (`2,106` vs `3,444 words/s` on `GB10` at `1B`)** because its `256k` `lm_head` consumes `27.1%` of single-stream decode time.

### Option C: Reuse Raw `neurograf-80k` As-Is
- ✅ Excellent clean Romanian fertility (`1.250 tok/w`) and strong clitic/inflection preservation.
- ❌ Ships with `normalizer: null` in `tokenizer.json`, causing **`+89.8%` token inflation (`0%` ID parity)** on legacy `ş/ţ` documents unless patched.

### Option D: `64k–96k` RO-Native BPE (`bpe-64k/96k-ro70`, see [THIRD_PARTY.md](../../THIRD_PARTY.md), or Patched `neurograf-80k`) with Embedded `NFC + Cedilla` Normalizer
- ✅ Best compute-to-compression Pareto frontier (`1.28–1.34 tok/w`, highest effective Romanian `words/s` on `GB10` & `RTX 5090` across `150M–1B` models) and **`+0.0%` legacy cedilla inflation (`100%` ID parity)** once `NFC + Replace(ş→ș, Ş→Ș, ţ→ț, Ţ→Ț)` is embedded directly in `tokenizer.json`.
- ❌ Requires owning and versioning the tokenizer artifact (or maintaining the 5-rule normalizer patch on `neurograf-80k`).

## Decision

Standardize on a **`64k–96k` Romanian-native BPE vocabulary (Option D)** (`64k` for `<=1B` models, `96k` optional at `>=3B`) and enforce as a hard release gate that **`tokenizer.json` MUST embed the `NFC + Replace(ş/ţ → ș/ț)` normalizer** (never relying solely on offline corpus cleaning).

## Consequences

- Maximizes effective Romanian `words/s` during Blackwell pretraining and cuts KV-cache per Romanian page by `-40%` to `-43%` vs `Llama-3.1`/`Qwen3`.
- Eliminates silent `+89.8%` token-fragmentation regressions on Romanian administrative PDFs and legacy web scrapes.
- Reversal cost is high once `>=1B` pretraining starts (requires retraining embeddings or full run); freeze strictly before `Jan 20, 2027`.
