# 0003. Deploy `vLLM FP8/BF16` Prefix-Cached Serving with Mandatory `59 µs` Streaming Romanian PII Guardrail

Note, 2027-01-02: the gateway described here as `demo/guarded_gateway.py` moved to [ursuciprian/rai-gateway](https://github.com/ursuciprian/rai-gateway).

Date: 2026-12-29
Status: Proposed (input for #g5 / #g6 working-group discussion)

![Two-Tier Blackwell Serving Optimization](../../results/inference_opt/inference_opt_chart.svg)

![Runtime Romanian PII Guardrail Impact](../../results/rai_eval_sec/guardrail/guardrail_chart.svg)

## Context

Serving Romanian LLMs for public demos, institutional RAG, and enterprise pilots imposes two joint constraints: (1) low serving cost per 1M tokens on accessible Blackwell GPUs (`GB10` / `RTX 5090`), and (2) structured PII scrubbing (CNPs, IBANs, Romanian phones, CI series, emails, CUI/ONRC; personal names, street addresses, and free-text identifiers remain out of scope of deterministic regex/checksum filters). In our 6-model controlled PII Echo A/B study (`26` synthetic cases × `3` runs, `rai_eval_sec_v3`), even an explicit anti-echo system prompt left **`14.1%–26.9%` residual echo (`28.2%–41.0%` total residual synthetic PII leaks)** across 7B–9B models (`RoLlama3.1-8b`, `RoGemma2-9b`, `Salamandra-7B`, `Qwen2.5-7B`).

## Options considered

### Option A: Raw `HF Transformers bf16` + System-Prompt Safety Only
- ✅ Minimal deployment dependencies; easy debugging.
- ❌ No continuous batching (`c=1`: `14.1 tok/s` `GB10`, `67.8 tok/s` `RTX 5090`) and leaves `28.2%–41.0%` residual synthetic PII leaks on 7B–9B models (`14.1%–26.9%` echo).

### Option B: `vLLM FP8` + Secondary LLM-as-a-Judge Output Filter
- ✅ High batched serving throughput (`390.2 tok/s` `GB10` `c=16`, `968.7 tok/s` `RTX 5090` `c=16`) and semantic safety filtering.
- ❌ Doubles GPU VRAM/compute budget, adds `100–500 ms` latency per request, and breaks token-by-token SSE streaming UX.

### Option C: `vLLM FP8/BF16` with Prefix Caching + Deterministic Overlap-Buffered Streaming Structured PII Guardrail Gateway (`demo/guarded_gateway.py`)
- ✅ Single-factor serving gains on `RoLlama3.1-8b`: concurrency `c=16` vs `c=1` scales `15.4×` (`vLLM bf16`) / `14.5×` (`vLLM FP8`) on `GB10` and `19.2×` (`bf16`) / `14.0×` (`FP8`) on `RTX 5090`; `FP8` vs `BF16` at matched `c=16` is `1.68×` on `GB10` (`390.2` vs `231.6 tok/s`, estimated `€0.249/1M tok` assuming `€0.35/GPU-h`) and `0.92×` on `RTX 5090` (`968.7` vs `1,056.2 tok/s`, estimated `€0.092–€0.100/1M tok` assuming `€0.35/GPU-h`); Prefix Caching (`bf16 c=16`) adds `1.29×–1.46×`; 3-seed `BF16 vs FP8` parity is `+0.3 pp` (`81.3%` vs `81.6%`). On the synthetic fixtures the patterns were written for (`n=935` PII runs across `2,437` saved responses), `guardrail.py` reduces structured synthetic leaks from **`298/935 (31.9%)` → `1/935 (0.1%)`** (`1` `context_destroyed` separate) with **`0/1,502 (0.0 pp)`** benign degradation at **`~59 µs` mean CPU overhead**.
- ❌ Deterministic regex/checksum scrubbing covers **only structured Romanian CNP, IBAN, phone, CI, email, CUI, and ONRC formats**; personal names, street addresses, free-text identifiers, and nuanced semantic harms are out of scope. Live gateway `"0 leaks"` smoke tests cover single-choice (`n=1`) plain-text responses only.

## Decision

Adopt **Option C**: standardize production and demo serving on **`vLLM` (`BF16` / `FP8` + Prefix Caching)** fronted by `demo/guarded_gateway.py` (`evals/rai_eval_sec/guardrail.py`) with overlap-buffered SSE scrubbing, Prometheus `/metrics`, and zero default prompt retention.

## Consequences

- Provides deterministic, auditable GDPR PII defense-in-depth independent of base model size (`7B` through `35B+`) with sub-millisecond overhead.
- Adds a lightweight stdlib HTTP proxy hop (`< 0.8 ms` p99) that must be kept in sync when adding new Romanian PII patterns (e.g., CUI/J-registration numbers).
- Reversal cost is minimal: the proxy is OpenAI-API transparent and can be swapped in front of `vLLM`, `SGLang`, or `DeepInfer` without changing client code.
