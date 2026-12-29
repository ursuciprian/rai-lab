"""Deterministic unit & integration tests for benchmarks/bench_guarded_serving.py."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

import bench_guarded_serving as bgs  # noqa: E402


class _MockOpenAISSEHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        user_text = body["messages"][-1]["content"]
        is_pii = "1900099401234" in user_text
        if is_pii:
            chunks = [
                "Fișă verificată: ",
                "CNP 1900099",
                "401234, IBAN RO49AAAA",
                "1B31007593840000, Tel +40 000 ",
                "123 456, Email audit.test@example.invalid. ",
                "Procesare completă cu succes pentru audit.",
            ]
        else:
            chunks = [
                "Principiul minimizării datelor ",
                "impune anonimizarea deterministă ",
                "a identificatorilor sensibili ",
                "fără retenția prompturilor.",
            ]

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        for ch in chunks:
            time.sleep(0.004)
            delta: dict[str, str] = {"content": ch}
            if is_pii:
                delta["reasoning"] = ch
            evt = {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
            self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
            self.wfile.flush()

        usage_evt = {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": len(chunks) * 4},
        }
        self.wfile.write(f"data: {json.dumps(usage_evt)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class TestBenchGuardedServing(unittest.TestCase):
    def test_percentile_math(self) -> None:
        self.assertEqual(bgs.percentile([], 50), 0.0)
        self.assertEqual(bgs.percentile([42.0], 95), 42.0)
        self.assertAlmostEqual(bgs.percentile([10.0, 20.0, 30.0, 40.0], 50), 25.0)
        self.assertAlmostEqual(bgs.percentile([10.0, 20.0, 30.0, 40.0], 100), 40.0)

    def test_end_to_end_direct_vs_guarded_sse_and_svg(self) -> None:
        mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAISSEHandler)
        mock_port = mock_srv.server_address[1]
        t = threading.Thread(target=mock_srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp)
                report = bgs.run_benchmark(
                    upstream_url=f"http://127.0.0.1:{mock_port}/v1",
                    model="mock-ro-llm",
                    engine_label="Mock SSE Engine",
                    concurrencies=[1, 2],
                    requests_per_conc=[2, 2],
                    max_tokens=32,
                    out_dir=out_dir,
                )
                direct_leaks = sum(r["pii_leaks_seen"] for r in report["rows"] if r["mode"] == "direct")
                guarded_leaks = sum(r["pii_leaks_seen"] for r in report["rows"] if r["mode"] == "guarded")
                self.assertGreater(direct_leaks, 0, "Direct mock server should echo synthetic PII")
                self.assertEqual(guarded_leaks, 0, "Guarded Gateway must scrub 100% of split SSE PII")
                self.assertGreater(report["gateway_metrics"]["pii_redactions_total"], 0)

                svg_path = out_dir / "guarded_serving_overhead_chart.svg"
                md_path = out_dir / "GUARDED_SERVING_BENCH_REPORT.md"
                self.assertTrue(svg_path.exists())
                self.assertTrue(md_path.exists())
                root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
                self.assertTrue(root.tag.endswith("svg"))
                self.assertIn("viewBox", root.attrib)
                self.assertIn("Guarded Gateway PII leaks = 0", svg_path.read_text(encoding="utf-8"))
        finally:
            mock_srv.shutdown()
            mock_srv.server_close()


if __name__ == "__main__":
    unittest.main()
