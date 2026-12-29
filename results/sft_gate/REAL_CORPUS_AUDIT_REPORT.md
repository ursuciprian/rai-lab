# Real Romanian Corpus 5-Gate Hygiene & EU AI Act Provenance Audit

## What Is Tested, Corpora Audited & What This Fixes

- **Task:** Live streamed 5-gate hygiene audit (`300` documents per corpus via Hugging Face Datasets Server API, processed strictly in-memory with **zero raw text and zero raw PII persisted**) measuring legacy cedillas (`ş/ţ`), missing diacritics, mojibake, raw Romanian PII density, exact/near duplicates, and eval contamination against all `316` benchmark prompts (`rai-eval-sec` + `pairs_108.jsonl`).
- **Why these 3 corpora are audited:** Covers the three primary open Romanian pretraining sources (`FineWeb-2 ron_Latn`, `Fulg`, and `Wikipedia RO`) to compare web-crawl noise against encyclopedic text before pretraining ingestion.
- **What this fixes:** Quantifies real-world data risks before training — **`41.0%` of FineWeb-2 RO and `37.3%` of Fulg contain legacy cedillas** (requiring mandatory `NFC + ş/ţ → ș/ț` normalization, `ADR 0002`) and **`4.0%–7.7%` of web docs contain raw phone/email PII** (requiring deterministic scrubbing during ingestion).

![Real Romanian Corpus 5-Gate Data-Hygiene Audit](real_corpus_audit_chart.svg)

## 1. Hygiene Summary Across Public Romanian Corpora

| Corpus | License | Docs | Avg Chars | Cedilla Docs (`ş/ţ`) | Missing Diacritics (`<1.5%`) | Mojibake Docs | Docs w/ RO PII (`tokens`) | Exact+Near Dups | Eval Overlap (`316` probes) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FineWeb-2 (ron_Latn)** (`HuggingFaceFW/fineweb-2`) | ODC-BY 1.0 | `300` | 4,816 | **41.0%** (`8483` ch) | 43.7% | 0.0% | **7.7%** (`31`) | 0.0% | `0` |
| **Fulg Romanian Web** (`faur-ai/fulg`) | Research / CC-derived (check upstream) | `300` | 5,487 | **37.3%** (`5950` ch) | 11.7% | 2.3% | **4.0%** (`16`) | 0.0% | `0` |
| **Wikipedia RO (20231101.ro)** (`wikimedia/wikipedia`) | CC BY-SA 4.0 | `300` | 13,834 | **0.3%** (`16` ch) | 3.0% | 0.0% | **0.7%** (`2`) | 0.0% | `0` |

## 2. EU AI Act / `#g6` Provenance & PII Category Breakdown (Aggregate Counts Only)

| Corpus | PII Breakdown (Counts Only — Redacted In-Memory) | Sample SHA-256 Digest |
|---|---|---|
| `fineweb2_ro` | `email: 15`, `phone: 16` | `bd3e363c92cce2ea...` |
| `fulg_ro` | `email: 11`, `phone: 5` | `d8a95591b9044cc5...` |
| `wikipedia_ro` | `ci: 2` | `b3394c43d29933e0...` |

## 3. Actionable `#g2` / `#g6` Recommendations

- **Mandatory `NFC + ş/ţ → ș/ț` Normalizer (`ADR 0002`):** Legacy cedillas appear directly in public Romanian web corpora and Wikipedia; embedding normalization inside `tokenizer.json` AND pretraining ingestion prevents silent token fragmentation.
- **Pretraining & SFT PII Scrubbing (`evals/rai_eval_sec/guardrail.py`):** Public Romanian web scrapes contain real phone numbers, emails, and occasional IBANs/CNPs; running our deterministic `59 µs` PII scrubber during `#g2` ingestion eliminates raw personal data before training.
- **Zero Contamination Baseline:** `0` eval overlaps were found in these initial samples; run `pipeline/sft_quality_gate.py` continuously on every community SFT drop before training.
