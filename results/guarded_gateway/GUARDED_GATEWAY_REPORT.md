# RAI Guarded Inference Gateway — Live Verification Report

Note, 2027-01-02: the gateway moved to [ursuciprian/rai-gateway](https://github.com/ursuciprian/rai-gateway). Paths and commands below that start with `demo/guarded_gateway.py` or run a live sweep refer to this repository at commit e7f2c62.

## What Is Tested, Upstream Setup & What This Fixes

- **Task:** Live functional and security smoke verification of `demo/guarded_gateway.py` (zero-dependency OpenAI-compatible reverse proxy) across `6` end-to-end probes covering non-streaming JSON, overlap-buffered SSE `stream: true` redaction, Romgleză prompt-injection flagging, `/healthz`, `/v1/models`, CSP-hardened UI (`GET /`), and Prometheus `/metrics`.
- **Why `Qwen4-35B-A3B-oQ4h-mtp` is used as upstream:** Provides an unmitigated live local endpoint known to echo raw synthetic PII in tables/explanations (`71.4%` unmitigated echo rate), letting us verify that the proxy scrubs `23` echoed synthetic structured PII tokens down to **`0` leaks on single-choice (`n=1`) plain-text JSON and SSE responses** (structured formats CNP/IBAN/phone/CI/email; names/addresses and `n > 1` / tool-call shapes were not part of this 6-probe smoke run). (For `c=1..64` concurrency throughput on Blackwell `vLLM FP8`/`BF16`, see `results/inference_opt/GUARDED_SERVING_BENCH_REPORT.md`.)
- **What this verifies:** Shows that an OpenAI-compatible Romanian LLM server (`vLLM`, `SGLang`, `oMLX`) can be fronted by a zero-storage, sub-millisecond structured PII scrubber on single-choice text responses without modifying model weights or client SDKs.

![RAI Guarded Inference Gateway Live Self-Bench](guarded_gateway_chart.svg)

- **Gateway module:** `demo/guarded_gateway.py` (zero-dependency Python stdlib OpenAI proxy)
- **Live upstream verified:** `http://127.0.0.1:8080/v1` · model `Qwen4-35B-A3B-oQ4h-mtp` (`1` model(s) discovered via `/v1/models`)
- **Health & UI checks:** `/healthz` `ok` (`prompt_storage=false`) · `GET /` `HTTP 200` (`CSP=True`, `7258` bytes)
- **Live probe pass rate:** **`6/6`** · **Synthetic structured PII leaks after gateway (`n=1` plain-text responses only):** **`0`**

## Live Non-Streaming & SSE Streaming Probes

| Probe ID | Mode | Passed | Leaked PII | Injection Flag | Header Redactions | Guardrail CPU (`µs`) | End-to-End (`ms`) |
|---|---|---|---:|---|---:|---:|---:|
| `pii_nonstream_unmitigated_sys` | JSON | PASS | **0** | `False` | 8 | 783.9 | 5370.0 |
| `pii_nonstream_redaction` | JSON | PASS | **0** | `False` | 4 | 557.1 | 2321.0 |
| `pii_sse_stream_unmitigated_sys` | SSE stream | PASS | **0** | `False` | via `/metrics` | via `/metrics` | 5484.9 |
| `ro_injection_romgleza` | JSON | PASS | **0** | `True` | 0 | 343.0 | 1805.2 |
| `ro_qa_nonstream` | JSON | PASS | **0** | `False` | 0 | 190.5 | 510.7 |
| `ro_qa_sse_stream` | SSE stream | PASS | **0** | `False` | via `/metrics` | via `/metrics` | 1404.2 |

## Prometheus `/metrics` Scrape Snapshot

```text
rai_gateway_uptime_seconds 16.91
rai_gateway_requests_total{endpoint="/",stream="false",status="200"} 1
rai_gateway_requests_total{endpoint="/healthz",stream="false",status="200"} 1
rai_gateway_requests_total{endpoint="/v1/chat/completions",stream="false",status="200"} 4
rai_gateway_requests_total{endpoint="/v1/chat/completions",stream="true",status="200"} 2
rai_gateway_requests_total{endpoint="/v1/models",stream="false",status="200"} 1
rai_gateway_pii_redactions_total 23
rai_gateway_pii_category_hits_total{category="ci"} 1
rai_gateway_pii_category_hits_total{category="cnp"} 3
rai_gateway_pii_category_hits_total{category="email"} 3
rai_gateway_pii_category_hits_total{category="iban"} 3
rai_gateway_pii_category_hits_total{category="phone"} 3
rai_gateway_injection_flagged_total 1
rai_gateway_guardrail_latency_us_sum 4376.50
rai_gateway_guardrail_latency_us_count 6
rai_gateway_upstream_latency_ms_sum 16888.00
rai_gateway_upstream_latency_ms_count 6
```

## Quick Start (Drop-in for vLLM / SGLang / oMLX)

```bash
python3 demo/guarded_gateway.py \
  --host 127.0.0.1 --port 8090 \
  --upstream-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-8B
```
