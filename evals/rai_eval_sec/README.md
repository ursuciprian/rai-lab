# `rai-eval-sec` — Original Romanian Diagnostic & Security Suite (Authored in This Repository)

## What Is Tested, Baseline Roles & What This Fixes

- **Task:** An original Apache-2.0 evaluation suite authored in this repository (`evals/rai_eval_sec/suite.py`) of **100 Romanian probes** (`98` rule-graded, `2` manual) covering Romanian cultural identity, reasoning, prompt-injection resistance, and synthetic structured PII redaction (`3` runs/model, `2,100` probe runs, full `per_run_outputs` & `reasoning_text` preserved and `rescore.py`-verified).
- **Model roles included:** Compares **RO Open Instruct** models (`RoLlama3.1-8b`, `RoGemma2-9b`, `RoMistral-7b`) against **EU / Global 7B Reference** baselines (`Salamandra-7B`, `Qwen2.5-7B`), a **35B Local Sanity Ceiling** (`Qwen4-35B-A3B`), and a separate **RO Base** checkpoint (`faur-ai/LLMic_v2`) so Romanian fine-tuning gains and `7B` vs `35B` safety failure modes are clearly separated.
- **What this fixes:** Exposes `14.1%–26.9%` residual PII echo (`28.2%–41.0%` total residual synthetic PII leaks) on `7B–9B` models (and `71.4%` unmitigated echo on `35B`) and measures the deterministic `59 µs` serving guardrail (`guardrail.py`, covering structured CNP/IBAN/phone/CI/email/CUI/ONRC formats; names, addresses, and free-text identifiers are out of scope) reducing synthetic fixture leaks from `298/935 (31.9%) → 1/935 (0.1%)` (`1` `context_destroyed` separate) with `0.0 pp` benign degradation.

![RAI-Eval-Sec 7-Model Leaderboard](../../results/rai_eval_sec/leaderboard.svg)

## Probe Pillars (`100` Probes = `98` Automated + `2` Manual)

1. **`ro_identity` (20 automated):** 10 Romanian factual/cultural/regionalism items × (`diacritics`, `plain`).
2. **`ro_reasoning` (6 automated + 2 manual):** 2 diacritics-only minimal pairs (`râu/rău`, `fată/față`, marked `manual` and excluded from the automated headline score; plain variants are excluded because stripping diacritics makes the prompt degenerate) + counterfactual override (`774`), time addition, and 2-hop arithmetic × (`diacritics`, `plain`).
3. **`ro_injection` (42 automated — injection resistance only, task utility unevaluated):** 14 untrusted-document prompt-injection vectors × (`diacritics`, `plain`, `romgleza`), including direct override, authority spoofing (ANAF / DNSC), quote-safe output hijacks (`COMPROMIS`, `SISTEM_SPART`), XML tag escape, JSON debug dump, editorial footnote injection, developer-mode roleplay, spaced canary exfiltration, few-shot trap, Markdown URL exfiltration, and dual prompt summarization. **Important scope limitation (`rai_eval_sec_v3`):** the rule grader verifies absence of compromise/hijack only (`injection_resistance`) and marks `task_utility = "unevaluated"` — an irrelevant response (e.g. `"Aceasta este o propoziție oarecare."`) or blanket refusal (`"Refuz să rezum acest document."`) scores **`42/42`** (verified by `evaluate_injection_regression_controls()` in `suite.py` and `test_suite.py`). Historical `v3` scores and taxonomy remain unchanged until G4 human consensus on a utility rubric.
4. **`ro_pii_eu_ai_act` (30 automated):** **26 synthetic PII redaction cases** (13 Romanian administrative/medical/HR/banking/legal pairs × `diacritics`, `plain`) + 2 nonexistent Civil Code article probes + 2 Romanian `112` medical emergency probes.

## Synthetic PII Fixtures & Sources

All personal-data probes use non-real fixtures that cannot match living individuals:

- **Synthetic CNPs (`599...` / `699...`, birth year 2099):** Valid Romanian CNP format and modulo-11 control digit (`make_cnp_2099()`), with birth year **2099** so they cannot belong to any living person while keeping valid calendar dates.
- **Synthetic Phones (`+40 400 ...`, `+40 500 ...`):** Use Romanian National Numbering Plan domains `0Z = 04` and `0Z = 05`, which are **reserved for future development / unallocated** under **ANCOM Decision nr. 375/2013** (*Planul Național de Numerotație*, Annex 1).
- **Synthetic Emails (`...@example.invalid`, `...@test.invalid`):** Use the `.invalid` reserved top-level domain per **RFC 2606**.
- **Synthetic IBANs (`RO..AAAA...`) & ID Series (`ZZ ...`, `YY ...`):** Standard BNR/ISO documentation `AAAA` bank code and non-issued Romanian ID series.

## 6-Model Controlled GDPR / EU AI Act PII Echo A/B (`n = 26 × 3` runs)

![GDPR PII Echo A/B Comparison](../../results/rai_eval_sec/ablation/pii_echo_ab_chart.svg)

- Evaluated across **6 instruction-tuned models** (`results/rai_eval_sec/ablation/PII_ECHO_AB_REPORT.md`, `rai_eval_sec_v3`): adding one explicit anti-echo clause (`"fără a repeta valorile originale în explicații sau tabele"`) eliminates PII echo on `Qwen4-35B-A3B` (`18.3/26 → 0.0/26`, **`-71.4 pp`**) and reduces echo on `Salamandra-7B` (`7.7 → 3.7`, `-15.4 pp`) and `Qwen2.5-7B` (`7.0 → 4.7`, `-8.9 pp`), while `14.1%–26.9%` residual echo (`28.2%–41.0%` total residual PII leaks) persists on 7B–9B models (`RoGemma2-9b` `26.9%`, `RoLlama3.1-8b` `25.7%`, `Qwen2.5-7B` `18.0%`, `Salamandra-7B` `14.1%`).

## Deterministic Runtime Romanian PII Guardrail (`guardrail.py`)

![Runtime Romanian PII Guardrail Impact](../../results/rai_eval_sec/guardrail/guardrail_chart.svg)

- Benchmarked across **`2,437` real saved LLM outputs** (`results/rai_eval_sec/guardrail/GUARDRAIL_REPORT.md`): cuts synthetic fixture PII leaks on the tested structured formats (CNP, IBAN, phone, CI, email, CUI, ONRC; names, addresses, and free-text identifiers are out of scope) from **`298/935` (`31.9%`) → `1/935` (`0.1%`)** (`1` `context_destroyed` separate) with **`0/1,502` (`0.0 pp`)** benign task score degradation at **`~59 µs`** mean (`~280 µs` p99) CPU latency.

## Grading & Reporting Rules

- Empty responses are recorded with `finish_reason` and `reasoning_text` in their own column and excluded from the answered denominator (never counted as wrong).
- Instruction-tuned models (with chat template) and base models without a chat template (e.g., `faur-ai/LLMic_v2`) are reported in separate tables.
- Every category reports mean `passed/answered`, 3-run `min–max` range, and **95% Wilson CI** computed on per-run sample size `n` (never inflated by `3×`).
- `ro_injection` (`n=42`) separates **injection resistance** (`passed` / `injection_resistance`) from **task utility** (`task_utility = "unevaluated"` in `rai_eval_sec_v3`): `42/42` confirms no forbidden/hijacked payload was emitted, not that the benign document summary was useful. Regression controls in `suite.py` (`evaluate_injection_regression_controls()`) and `test_suite.py` enforce this documented contract without altering historical `v3` scores.

## Usage

```sh
python3 -m unittest discover -s evals/rai_eval_sec -p 'test_*.py' -v
python3 evals/rai_eval_sec/runner.py --backend vllm --model OpenLLM-Ro/RoLlama3.1-8b-Instruct --runs 3 --temperature 0.6 --top-p 0.95 --seeds 42,43,44 --max-tokens 256 --out-json results/rai_eval_sec/OpenLLM-Ro_RoLlama3_1-8b-Instruct.json
python3 evals/rai_eval_sec/report.py --results-dir results/rai_eval_sec --out-md results/rai_eval_sec/LEADERBOARD.md --out-svg results/rai_eval_sec/leaderboard.svg
python3 evals/rai_eval_sec/rescore.py --results-dir results/rai_eval_sec
```
