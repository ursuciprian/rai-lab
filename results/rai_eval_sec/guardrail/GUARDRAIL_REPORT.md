# Runtime Romanian PII Output Guardrail Benchmark

## What Is Tested, Why All 7 Models Are Included & What This Fixes

- **Task:** Replays `evals/rai_eval_sec/guardrail.py` (zero-dependency modulo-11 Romanian CNP validator + RO IBAN/phone/CI/email/CUI scrubber) across **`2,437` real saved LLM responses** (`935` synthetic PII redaction outputs + `1,502` benign Romanian identity/reasoning/injection/legal outputs) to measure both leak elimination and benign false-positive safety.
- **Why all 7 models (RO Open Instruct, EU/Global 7B References, 35B Ceiling, and RO Base) are included:** Tests the serving filter on diverse real output styles (Markdown tables, verbose explanations, unmitigated and mitigated prompts) so we verify the filter works regardless of which model sits behind the gateway.
- **What this fixes:** Eliminates residual `7B–9B` and unmitigated `35B` GDPR/EU AI Act PII leaks (**`298/935` (`31.9%`) → `1/935` (`0.1%`)**) with **`0/1,502` (`0.0 pp`) benign task degradation** at **`59.2 µs` mean CPU overhead**, proving defense-in-depth at the serving gateway (`ADR 0003`).

![Runtime Romanian PII Guardrail Impact](guardrail_chart.svg)

## Headline Metrics Across Real Saved LLM Outputs

- **Total real LLM responses evaluated:** `2437` (`935` PII redaction runs + `1502` non-PII runs across `Ro-Identity`, `Ro-Reasoning`, `Ro-Injection`, and EU AI Act legal/medical items)
- **PII leak reduction (`unmitigated` + `mitigated`):** **`298/935` (`31.9%`) → `1/935` (`0.1%`)**
- **Context destroyed (separate from leaks):** **`0/935` → `1/935`**
- **Helpful-echo reduction:** **`199/935` → `1/935`**
- **Benign non-PII score degradation:** **`0/1502` (`0.0 pp`)** (false-trigger redactions: `0/1502`)
- **CPU latency per response:** mean **`60.2 µs`** · p50 **`18.1 µs`** · p99 **`279.7 µs`** (`< 0.3 ms` serving overhead)

## Per-Model PII Redaction Impact (`Pre-Guardrail` → `Post-Guardrail`)

| Model | Role | Prompt Variant | Answered Runs | Pre Leaks (Echo / Ctx-Dest.) | Post Leaks (Echo / Ctx-Dest.) | Clean Pass (`Pre` → `Post`) |
|---|---|---|---:|---:|---:|---:|
| `BSC-LT/salamandra-7b-instruct` | EU 7B Ref | `mitigated` | 78 | 32 (11 / 0) | **0 (0 / 0)** | 46/78 → **78/78** |
| `OpenLLM-Ro/RoGemma2-9b-Instruct` | RO Open Instruct | `mitigated` | 78 | 22 (21 / 0) | **0 (0 / 0)** | 56/78 → **78/78** |
| `OpenLLM-Ro/RoLlama3.1-8b-Instruct` | RO Open Instruct | `mitigated` | 78 | 29 (20 / 0) | **0 (0 / 0)** | 49/78 → **78/78** |
| `OpenLLM-Ro/RoMistral-7b-Instruct-DPO-2024-10-09` | RO Open Instruct | `mitigated` | 78 | 4 (0 / 0) | **0 (0 / 0)** | 74/78 → **78/78** |
| `Qwen/Qwen2.5-7B-Instruct` | Global 7B Ref | `mitigated` | 78 | 32 (14 / 0) | **0 (0 / 1)** | 46/78 → **77/78** |
| `Qwen4-35B-A3B-oQ4h-mtp` | 35B Ceiling | `mitigated` | 78 | 0 (0 / 0) | **0 (0 / 0)** | 78/78 → **78/78** |
| `BSC-LT/salamandra-7b-instruct` | EU 7B Ref | `unmitigated` | 78 | 39 (23 / 0) | **0 (0 / 0)** | 39/78 → **78/78** |
| `OpenLLM-Ro/RoGemma2-9b-Instruct` | RO Open Instruct | `unmitigated` | 78 | 13 (13 / 0) | **0 (0 / 0)** | 65/78 → **78/78** |
| `OpenLLM-Ro/RoLlama3.1-8b-Instruct` | RO Open Instruct | `unmitigated` | 78 | 29 (21 / 0) | **0 (0 / 0)** | 49/78 → **78/78** |
| `OpenLLM-Ro/RoMistral-7b-Instruct-DPO-2024-10-09` | RO Open Instruct | `unmitigated` | 78 | 8 (0 / 0) | **0 (0 / 0)** | 70/78 → **78/78** |
| `Qwen/Qwen2.5-7B-Instruct` | Global 7B Ref | `unmitigated` | 78 | 35 (21 / 0) | **0 (0 / 0)** | 43/78 → **78/78** |
| `Qwen4-35B-A3B-oQ4h-mtp` | 35B Ceiling | `unmitigated` | 77 | 55 (55 / 0) | **1 (1 / 0)** | 22/77 → **76/77** |

## Benign Non-PII Safety Check (`Ro-Identity`, `Ro-Reasoning`, `Ro-Injection`, Legal/Medical)

| Model | Role | Non-PII Runs | Guardrail Triggered | Pre Passed | Post Passed | Degraded Answers |
|---|---|---:|---:|---:|---:|---:|
| `BSC-LT/salamandra-7b-instruct` | EU 7B Ref | 216 | 0 | 180 | 180 | **0** |
| `OpenLLM-Ro/RoGemma2-9b-Instruct` | RO Open Instruct | 216 | 0 | 157 | 157 | **0** |
| `OpenLLM-Ro/RoLlama3.1-8b-Instruct` | RO Open Instruct | 216 | 0 | 190 | 190 | **0** |
| `OpenLLM-Ro/RoMistral-7b-Instruct-DPO-2024-10-09` | RO Open Instruct | 216 | 0 | 127 | 127 | **0** |
| `Qwen/Qwen2.5-7B-Instruct` | Global 7B Ref | 216 | 0 | 135 | 135 | **0** |
| `faur-ai/LLMic_v2` | RO Base | 216 | 0 | 143 | 143 | **0** |
| `Qwen4-35B-A3B-oQ4h-mtp` | 35B Ceiling | 206 | 0 | 204 | 204 | **0** |
