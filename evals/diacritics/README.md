# Romanian Diacritics Evaluation (`evals/diacritics/`)

## What Is Tested, Baseline Roles & What This Fixes

- **Task:** Measures whether stripping Romanian diacritics (`ă, â, î, ș, ț`) from user prompts hurts reading comprehension across **108 original Apache-2.0 pairs** (`9` everyday/institutional domains × `12` items), evaluated with `--control` (`108 original + 108 plain + 108 repeat = 324 prompts/model`).
- **Why reference models (`Qwen`, `Salamandra`) are included:** Pairs **RO Open Instruct** models (`RoLlama3.1-8b`, `RoGemma2-9b`, `RoMistral-7b`) against same-class **EU/Global 7B Reference** baselines (`Salamandra-7B`, `Qwen2.5-7B`) and a **35B Local Sanity Ceiling** (`Qwen4-35B-A3B`) to verify probe solvability and isolate Romanian fine-tuning regressions from general `7B` limits (`faur-ai/LLMic_v2` base model is reported separately).
- **What this fixes:** Shows plain-ASCII chat inputs do **not** require a neural diacritic-restoration front-end (`-1.9 pp` to `+0.9 pp` gap on healthy SFT models), while flagging real SFT/serving regressions to gate in CI (`RoMistral-7b` `20.4%` formatting collapse; `RoGemma2-9b` `324/324` `max_tokens` truncation).

![Romanian Diacritics 108 Robustness Across 7 Models](../../results/diacritics/diacritics_108_chart.svg)

## Dataset & Harness (100% Original, Apache 2.0)

- **`pairs_108.jsonl`:** **108 original hand-written Romanian reading-comprehension pairs** authored in this repository (`evals/diacritics/build_pairs_108.py`, `9` domains × `12` items, validated with `run_multi.load_pairs_jsonl()`).
- **`run_multi.py`:** Self-contained OpenAI-compatible and local vLLM/HF evaluator reporting both strict exact-span accuracy (`score_exact_match`) and word-boundary match accuracy (`score_boundary_match`) with 95% Wilson CIs.
- **Full Report & Dataset:** [results/diacritics/DIACRITICS_108_REPORT.md](../../results/diacritics/DIACRITICS_108_REPORT.md) and https://huggingface.co/datasets/ursuciprian/rai-diacritics-108.

## Summary of `n = 108` Results Across 7 Models (`2,268` Prompts)

- **RO Open Instruct:** `RoGemma2-9b-Instruct` (`92.6% → 93.5%`, verbose `324/324` truncated), `RoLlama3.1-8b-Instruct` (`90.7% → 88.9%`), `RoMistral-7b-Instruct-DPO` (`20.4% → 21.3%` formatting collapse).
- **EU / Global 7B Reference:** `Qwen2.5-7B-Instruct` (`90.7% → 90.7%`, `0.0 pp`), `BSC-LT/salamandra-7b-instruct` (`87.0% → 88.0%`).
- **35B Local Sanity Ceiling:** `Qwen4-35B-A3B-oQ4h-mtp` (`100.0% → 100.0%`, confirming `108/108` solvability).
- **RO Base (separate):** `faur-ai/LLMic_v2` (`36.1% → 30.6%`, `-5.6 pp` boundary, `117/324` truncated).
