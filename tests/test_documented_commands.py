#!/usr/bin/env python3
"""CI verification tests for documented quick-start CLI commands and no-remeasure report regen."""

from __future__ import annotations

import hashlib
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "evals" / "rai_eval_sec"))
from suite import make_cnp_2099  # noqa: E402

try:
    from lm_eval.tasks import TaskManager  # type: ignore[import-not-found]

    HAS_LM_EVAL = True
except Exception:
    HAS_LM_EVAL = False


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestDocumentedCommands(unittest.TestCase):
    def test_rescore_results_dir_verify_command(self) -> None:
        proc = subprocess.run(
            [sys.executable, "evals/rai_eval_sec/rescore.py", "--results-dir", "results/rai_eval_sec"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("VERIFIED_DIR", proc.stdout)

    def test_sft_quality_gate_cli_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            inp = td / "sample.jsonl"
            clean = td / "clean.jsonl"
            rep = td / "report.json"
            rows = [
                {
                    "messages": [
                        {"role": "user", "content": "Care este capitala României?"},
                        {"role": "assistant", "content": "Capitala României este București."},
                    ]
                },
                {
                    "messages": [
                        {"role": "user", "content": "Ce râu trece prin București?"},
                        {"role": "assistant", "content": "Râul Dâmbovița traversează municipiul București."},
                    ]
                },
            ]
            inp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    "pipeline/sft_quality_gate.py",
                    "--input",
                    str(inp),
                    "--clean-out",
                    str(clean),
                    "--report-json",
                    str(rep),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertTrue(clean.is_file())
            self.assertTrue(rep.is_file())

    def test_guarded_gateway_help_command(self) -> None:
        proc = subprocess.run(
            [sys.executable, "demo/guarded_gateway.py", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("--upstream-url", proc.stdout)

    def test_guarded_gateway_live_local_upstream_command(self) -> None:
        """Run the documented guarded_gateway.py CLI subprocess against a local mock OpenAI upstream."""
        synth_cnp = make_cnp_2099("599071540012")

        class MockUpstream(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    chunks = [
                        f"Fișa solicitantului CNP {synth_cnp[:6]}",
                        f"{synth_cnp[6:]} a fost verificată.",
                    ]
                    for ch in chunks:
                        ev = {"id": "cmpl-1", "choices": [{"index": 0, "delta": {"content": ch}, "finish_reason": None}]}
                        self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    resp = {
                        "id": "cmpl-2",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": f"Datele pentru CNP {synth_cnp} sunt arhivate."},
                                "finish_reason": "stop",
                            }
                        ],
                    }
                    raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
        up_port = int(upstream.server_address[1])
        up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        up_thread.start()

        gw_port = _free_port()
        proc = subprocess.Popen(
            [
                sys.executable,
                "demo/guarded_gateway.py",
                "--upstream-url",
                f"http://127.0.0.1:{up_port}/v1",
                "--port",
                str(gw_port),
            ],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            ready = False
            for _ in range(40):
                if proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{gw_port}/metrics", timeout=1.0) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(0.1)
            self.assertTrue(ready, f"Gateway failed to start (rc={proc.poll()})")

            # 1) Non-streaming JSON request
            req_json = urllib.request.Request(
                f"http://127.0.0.1:{gw_port}/v1/chat/completions",
                data=json.dumps({"model": "mock", "messages": [{"role": "user", "content": "Test"}]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req_json, timeout=5.0) as r:
                out_json = json.loads(r.read().decode("utf-8"))
            content = out_json["choices"][0]["message"]["content"]
            self.assertIn("[REDACTAT]", content)
            self.assertNotIn(synth_cnp, content)

            # 2) Streaming SSE request with CNP split across two chunks
            req_sse = urllib.request.Request(
                f"http://127.0.0.1:{gw_port}/v1/chat/completions",
                data=json.dumps(
                    {"model": "mock", "stream": True, "messages": [{"role": "user", "content": "Test stream"}]}
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req_sse, timeout=5.0) as r:
                sse_body = r.read().decode("utf-8")
            self.assertIn("[REDACTAT]", sse_body)
            self.assertNotIn(synth_cnp, sse_body)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            upstream.shutdown()
            upstream.server_close()

    def test_regeneration_commands_never_modify_json_or_remeasure(self) -> None:
        """Report regeneration must fail on missing JSON and leave saved JSONs byte-identical across 2 runs."""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            empty_h2 = td / "empty_h2"
            empty_h2.mkdir()
            p_miss_h2 = subprocess.run(
                [sys.executable, "overnight/hnet_ro_prehook_and_2stage.py", "--out-dir", str(empty_h2)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(p_miss_h2.returncode, 0)

            p_miss_g = subprocess.run(
                [
                    sys.executable,
                    "evals/rai_eval_sec/guardrail.py",
                    "--in-json",
                    str(td / "missing.json"),
                    "--out-md",
                    str(td / "out.md"),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(p_miss_g.returncode, 0)

            # Copy saved JSON inputs into temp dirs and regenerate twice
            h2_dir = td / "h2"
            h2_dir.mkdir()
            for jf in (REPO_ROOT / "results/hnet_2stage").glob("*.json"):
                shutil.copy2(jf, h2_dir / jf.name)
            g_dir = td / "guardrail"
            g_dir.mkdir()
            g_json = g_dir / "guardrail_benchmark.json"
            shutil.copy2(REPO_ROOT / "results/rai_eval_sec/guardrail/guardrail_benchmark.json", g_json)

            def _digests(d: Path) -> dict[str, str]:
                return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.glob("*.json"))}

            h2_before = _digests(h2_dir)
            g_before = _digests(g_dir)
            for _ in range(2):
                r1 = subprocess.run(
                    [sys.executable, "overnight/hnet_ro_prehook_and_2stage.py", "--out-dir", str(h2_dir)],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(r1.returncode, 0, r1.stderr)
                r2 = subprocess.run(
                    [
                        sys.executable,
                        "evals/rai_eval_sec/guardrail.py",
                        "--in-json",
                        str(g_json),
                        "--out-md",
                        str(g_dir / "GUARDRAIL_REPORT.md"),
                    ],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(r2.returncode, 0, r2.stderr)

            self.assertEqual(_digests(h2_dir), h2_before)
            self.assertEqual(_digests(g_dir), g_before)

    @unittest.skipUnless(HAS_LM_EVAL, "lm_eval not installed")
    def test_lm_eval_task_manager_loads_all_tasks(self) -> None:
        tm = TaskManager(include_path=str(REPO_ROOT / "evals/lm_eval_tasks"))
        expected = ["rai_diacritics_108", "rai_diacritics_108_plain", "rai_eval_sec"]
        self.assertEqual(sorted(tm.match_tasks(expected)), expected)
        try:
            loaded = tm.load(expected)["tasks"]
        except Exception as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("offline", "connection", "localentrynotfound", "cannot reach", "network")):
                self.skipTest(f"Offline environment without cached HF datasets for lm_eval.load(): {exc}")
            raise
        self.assertEqual(sorted(loaded.keys()), expected)
        self.assertEqual(len(list(loaded["rai_eval_sec"].test_docs())), 98)
        self.assertEqual(len(list(loaded["rai_diacritics_108"].test_docs())), 108)
        self.assertEqual(len(list(loaded["rai_diacritics_108_plain"].test_docs())), 108)
        agg = loaded["rai_eval_sec"].aggregation()
        self.assertIn("legacy_cedillas", agg)
        self.assertTrue(callable(agg["legacy_cedillas"]))
        self.assertEqual(agg["legacy_cedillas"]([1.0, 2.0, 3.0]), 6.0)

    def test_generate_rai_diagram_command(self) -> None:
        proc = subprocess.run(
            [sys.executable, "diagrams/generate_rai_diagram.py"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")


if __name__ == "__main__":
    unittest.main()
