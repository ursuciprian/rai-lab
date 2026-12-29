# Romanian Diacritics Robustness Evaluation (`108` Paired Reading-Comprehension Prompts)

## What Is Tested, Why These Baselines Are Included & What This Fixes

- **Task:** Tests whether stripping Romanian diacritics (`ă, â, î, ș, ț`) from everyday user prompts breaks reading comprehension (`108` original Apache-2.0 pairs across `9` Romanian domains × `3` variants = `324` prompts/model: `Original` with diacritics, `Plain` ASCII without diacritics, and `Repeat` control measuring decoding drift).
  - *Example pair:* **Original:** `"Doctorul Andrei Ionescu consultă luni și joi, iar doctorița Mara Popescu consultă marți și vineri. În ce zile consultă doctorița Mara Popescu?"` → expected `"marți și vineri"` vs **Plain:** `"Doctorul Andrei Ionescu consulta luni si joi, iar doctorita Mara Popescu consulta marti si vineri. In ce zile consulta doctorita Mara Popescu?"`.
- **Why `Qwen` and `Salamandra` are benchmarked alongside Romanian models:**
  1. **`RO Open Instruct`** (`RoLlama3.1-8b`, `RoGemma2-9b`, `RoMistral-7b`) — existing open Romanian fine-tuned models that a sovereign Romanian model must match or beat.
  2. **`EU / Global 7B Reference`** (`BSC-LT/salamandra-7b-instruct`, `Qwen/Qwen2.5-7B-Instruct`) — same-size (`7B–9B`, single-GPU) non-RO-specialized baselines showing whether an error is a Romanian fine-tuning regression or a general `7B` capacity limit.
  3. **`35B Local Sanity Ceiling`** (`Qwen4-35B-A3B-oQ4h-mtp`, `35B` MoE / `3B` active) — upper-bound local reference confirming the `108` pairs are unambiguous (`100.0%` boundary match, `0.0 pp` diacritic penalty).
  4. **`RO Base (no chat template)`** (`faur-ai/LLMic_v2`) — base pretrained checkpoint kept in its own separate table (never compared head-to-head with chat-tuned models).
- **What this actually fixes for a Romanian LLM:**
  1. **Rules out an unnecessary diacritic-restoration model in front of chat:** Across all healthy `7B–9B` instruct models, plain-ASCII prompts cause almost zero comprehension drop (`-1.9 pp` to `+0.9 pp`, within 95% Wilson CI noise).
  2. **Catches two real release-blocking SFT/serving bugs:** `RoMistral-7b-Instruct-DPO` collapses to `20.4%` due to chat/adapter formatting errors, and `RoGemma2-9b-Instruct` hits `max_tokens=128` truncation on `324/324` prompts (`0%` strict exact match despite `92.6%` boundary accuracy).
  3. **Redirects engineering effort to the real character-encoding bug:** Legacy Turkish cedillas (`ş/ţ` vs `ș/ț`), which are fixed deterministically at zero latency via `NFC + ş/ţ → ș/ț` normalization (`ADR 0002`, `results/tokenizer_bakeoff_g2/RO_TOKENIZER_BAKEOFF_G2_REPORT.md`).

![Romanian Diacritics 108 Robustness](diacritics_108_chart.svg)

## 1. Instruction-Tuned Models (`n = 108` pairs, Grouped by Role)

| Model | Role | Exact Original (95% CI) | Exact Plain (95% CI) | Exact Δ pp (lost/gained) | Boundary Original (95% CI) | Boundary Plain (95% CI) | Boundary Δ pp (lost/gained) | Repeat Drift | Truncated / Empty (of 324) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `OpenLLM-Ro/RoGemma2-9b-Instruct` | RO Open Instruct | 0/108 (0.0%, [0.0–3.4%]) | 0/108 (0.0%, [0.0–3.4%]) | +0.0 (0/0) | 100/108 (92.6%, [86.1–96.2%]) | 101/108 (93.5%, [87.2–96.8%]) | +0.9 (0/1) | 18/108 | 324 / 0 |
| `OpenLLM-Ro/RoLlama3.1-8b-Instruct` | RO Open Instruct | 61/108 (56.5%, [47.1–65.4%]) | 62/108 (57.4%, [48.0–66.3%]) | +0.9 (2/3) | 98/108 (90.7%, [83.8–94.9%]) | 96/108 (88.9%, [81.6–93.5%]) | -1.9 (3/1) | 1/108 | 0 / 0 |
| `OpenLLM-Ro/RoMistral-7b-Instruct-DPO-2024-10-09` | RO Open Instruct | 0/108 (0.0%, [0.0–3.4%]) | 0/108 (0.0%, [0.0–3.4%]) | +0.0 (0/0) | 22/108 (20.4%, [13.9–28.9%]) | 23/108 (21.3%, [14.6–29.9%]) | +0.9 (1/2) | 2/108 | 0 / 0 |
| `Qwen/Qwen2.5-7B-Instruct` | Global 7B Reference | 90/108 (83.3%, [75.2–89.2%]) | 91/108 (84.3%, [76.2–89.9%]) | +0.9 (2/3) | 98/108 (90.7%, [83.8–94.9%]) | 98/108 (90.7%, [83.8–94.9%]) | +0.0 (2/2) | 0/108 | 0 / 0 |
| `BSC-LT/salamandra-7b-instruct` | EU 7B Reference | 77/108 (71.3%, [62.1–79.0%]) | 79/108 (73.1%, [64.1–80.6%]) | +1.9 (4/6) | 94/108 (87.0%, [79.4–92.1%]) | 95/108 (88.0%, [80.5–92.8%]) | +0.9 (3/4) | 1/108 | 0 / 0 |
| `Qwen4-35B-A3B-oQ4h-mtp` | 35B Local Sanity Ceiling | 76/108 (70.4%, [61.2–78.2%]) | 79/108 (73.1%, [64.1–80.6%]) | +2.8 (0/3) | 108/108 (100.0%, [96.6–100.0%]) | 108/108 (100.0%, [96.6–100.0%]) | +0.0 (0/0) | 1/108 | 0 / 0 |

## 2. Base Models (No Chat Template — Reported Separately)

> Base checkpoints lack a chat template and are prompted with a raw `Text/Întrebare/Răspuns:` completion prefix. Do not compare directly with instruction-tuned models.

| Model | Role | Exact Original (95% CI) | Exact Plain (95% CI) | Exact Δ pp (lost/gained) | Boundary Original (95% CI) | Boundary Plain (95% CI) | Boundary Δ pp (lost/gained) | Repeat Drift | Truncated / Empty (of 324) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `faur-ai/LLMic_v2` | RO Base (no chat template) | 0/108 (0.0%, [0.0–3.4%]) | 2/108 (1.9%, [0.5–6.5%]) | +1.9 (0/2) | 39/108 (36.1%, [27.7–45.5%]) | 33/108 (30.6%, [22.7–39.8%]) | -5.6 (10/4) | 1/108 | 117 / 0 |
