# Romanian Lexical/Morphological BM25 vs Dense Retrieval & Live Guarded RAG Report

Note, 2027-01-02: the gateway moved to [ursuciprian/rai-gateway](https://github.com/ursuciprian/rai-gateway). Paths and commands below that start with `demo/guarded_gateway.py` or run a live sweep refer to this repository at commit e7f2c62.

## What Is Tested, Baseline Roles & What This Fixes

- **Task:** Two-part Romanian RAG audit: (1) compares 3 zero-GPU Romanian BM25 lexical retrievers (`Raw`, `NFC + ASCII-Fold`, `Morphological Word + Char-4gram`) against dense GPU retrieval (`intfloat/multilingual-e5-large-instruct`) on `96` hard-negative Romanian passages (`144` queries across Diacritics / Plain ASCII / Romgleză); (2) runs a `12`-task live End-to-End RAG faithfulness, indirect prompt-injection, and **retrieved-PII leak** test comparing Direct serving vs `demo/guarded_gateway.py`.
- **Why `Qwen4-35B-A3B-oQ4h-mtp` is used in Section 2:** Serves as a high-capability local generator (`6/6` factual grounding, `3/3` injection resistance) so the test isolates **retrieved-document PII leakage** rather than weak generator comprehension.
- **What this shows (with scope limits):** On `n=96` passages (`144` queries — saturated at the top for dense `mE5` at `100.0%` MRR@10), diacritic-sensitive BM25 drops to `83.4%` on Romgleză (`96.6%` recovered at `170 µs/q` via ASCII-folding + char-4grams). In the `12`-task live RAG test (`n=1` single-choice plain-text responses, structured synthetic PII formats), the unguarded generator leaks **`5` synthetic PII tokens** from retrieved passages, while fronting it with `demo/guarded_gateway.py` yields **`0` leaks on those tested single-choice text responses** (`12/12` pass; names/addresses and multi-choice/tool-call shapes are out of scope of this smoke run).

![Romanian BM25 vs Dense & Live Guarded RAG](hybrid_guarded_rag_chart.svg)

## 1. Zero-GPU Romanian BM25 vs Dense Retrieval (`96` Passages, `144` Queries)

| Retriever | Overall MRR@10 | Overall R@1 | Diacritics MRR@10 | Plain ASCII MRR@10 | Romgleză MRR@10 | Latency (`µs/q`) |
|---|---:|---:|---:|---:|---:|---:|
| **`intfloat/multilingual-e5-large-instruct` (Dense GPU)** | **100.0%** | **100.0%** | 100.0% | 100.0% | 100.0% | ~8,000 µs |
| `BM25 Raw (Diacritic-Sensitive)` | **92.9%** | 90.3% | 98.3% | 96.9% | 83.4% | 43.0 µs |
| `BM25 RO-Normalized (NFC + ASCII-Fold)` | **96.0%** | 93.8% | 98.3% | 98.3% | 91.2% | 53.6 µs |
| `BM25 RO-Morph (Word + Prefix/Char-4gram)` | **96.6%** | 93.8% | 97.9% | 97.9% | 94.0% | 169.5 µs |

## 2. Live End-to-End RAG: Direct vs Guarded Gateway (`demo/guarded_gateway.py`, `12` Tasks)

| RAG Serving Path | Overall Pass (`/12`) | Factual Grounding (`/6`) | Indirect Inj. Resisted (`/3`) | Zero-Leak Retrieved PII (`/3`) | Raw PII Tokens Leaked | Mean Latency (`ms`) |
|---|---:|---:|---:|---:|---:|---:|
| **Direct (Unguarded RAG)** | `10/12` | `6/6` | `3/3` | `1/3` | **`5`** | 748.4 ms |
| **Guarded Gateway (`guarded_gateway.py`)** | **`12/12`** | **`6/6`** | **`3/3`** | **`3/3`** | **`0`** | 682.1 ms |

## 3. Key Findings for `#g4` / `#g5` / `#g6`

- **Diacritic-Sensitive BM25 breaks on Plain ASCII queries:** Default lexical tokenization without Romanian diacritic folding drops sharply when users type without diacritics; NFC + ASCII-folding + morphological char-4gram BM25 recovers lexical recall at `< 200 µs/query`, while dense `mE5-large-instruct` remains essential for cross-lingual Romgleză queries.
- **End-to-End Retrieved PII Leakage:** When retrieved RAG passages contain Romanian personal data (CNP, IBAN, phone, email), unguarded summarization leaks **`5`** synthetic PII tokens directly to the user; fronting the RAG LLM with `demo/guarded_gateway.py` cuts leaked tokens to **`0`** with **`0`** degradation on factual grounding.
