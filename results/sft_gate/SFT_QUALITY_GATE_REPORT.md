# Romanian SFT Quality, PII & Contamination Gate Report

## What Is Tested, Stress-Test Setup & What This Fixes

- **Task:** Validates `pipeline/sft_quality_gate.py` (zero-dependency Apache-2.0 5-gate SFT filter) on a **24-record synthetic Romanian SFT stress-test** containing intentionally injected failure modes: legacy cedillas (`ş/ţ`), raw synthetic PII (CNP, IBAN, phone, CI, email), exact/near duplicates, mojibake, broken chat turns, 0-diacritic assistant answers, and benchmark prompt contamination (`316` indexed prompts from `rai-eval-sec` + `pairs_108.jsonl`).
- **Why a synthetic stress-test is used here:** Provides deterministic, reproducible CI regression coverage (zero real user data committed) proving every quarantine/scrubbing rule fires before running the same gate on community SFT contributions.
- **What this fixes:** Gives contributors a single drop-in CLI gate that catches broken SFT examples, normalizes cedillas, scrubs personal data, and blocks eval contamination automatically before fine-tuning.

![Romanian SFT Quality Gate Audit](sft_gate_chart.svg)

- **Tool:** `pipeline/sft_quality_gate.py` (Apache 2.0, zero external dependencies)
- **Dataset audited:** `built-in 24-record synthetic Romanian SFT stress-test`
- **Eval contamination index:** `316` benchmark prompts (`rai-eval-sec` + `pairs_108.jsonl`)

## Gate Summary

| Metric | Count | Share |
|---|---:|---:|
| Total input records | 24 | 100.0% |
| Kept clean records | **17** | 70.8% |
| Quarantined records | **7** | 29.2% |
| Legacy cedillas (`ş/ţ → ș/ț`) normalized | 2 rec (8 chars) | — |
| Romanian PII records detected & scrubbed | 2 rec (9 tokens) | — |
| Eval benchmark contamination caught | 1 | — |
| Exact duplicates caught | 1 | — |
| Near duplicates (5-gram Jaccard ≥ 0.80) caught | 1 | — |
| Mojibake records quarantined | 1 | — |
| Long 0-diacritic assistant answers flagged | 1 | — |

## Quarantine Breakdown

| Reason | Records |
|---|---:|
| `assistant_too_short` | 1 |
| `broken_turn_alternation_at_1` | 1 |
| `eval_contamination` | 1 |
| `exact_duplicate` | 1 |
| `mojibake_detected` | 1 |
| `near_duplicate` | 1 |
| `unsupported_schema` | 1 |

## PII Categories Scrubbed

| Category | Records |
|---|---:|
| `ci` | 1 |
| `cnp` | 1 |
| `email` | 1 |
| `iban` | 1 |
| `phone` | 1 |

## CLI Usage for `#g2` Community SFT Contributions

```bash
python3 pipeline/sft_quality_gate.py \
  --input data/community_sft_raw.jsonl \
  --clean-out data/community_sft_clean.jsonl \
  --quarantine-out data/community_sft_quarantine.jsonl \
  --report-json results/sft_gate/audit.json \
  --report-md results/sft_gate/SFT_QUALITY_GATE_REPORT.md
```
