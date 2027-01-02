#!/usr/bin/env python3
"""Unit tests for credential handling in the G5 smoke verifier."""

from __future__ import annotations

import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

import smoke_g5_serving  # noqa: E402

AUTH = {"Authorization": "Bearer test", "CF-Access-Client-Id": "id", "CF-Access-Client-Secret": "test"}


class TestSmokeRedirects(unittest.TestCase):
    def _serve(self, location: str | None, code: int, seen: list[str]) -> str:
        class Stub(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _answer(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                seen.append(self.path)
                self.send_response(200 if location is None else code)
                if location is not None:
                    self.send_header("Location", location)
                self.send_header("Content-Length", "0")
                self.end_headers()

            do_GET = do_POST = _answer  # noqa: N815

        server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def test_redirects_fail_and_never_reach_the_other_origin(self) -> None:
        for code in (301, 302, 303, 307, 308):
            target_seen: list[str] = []
            origin_seen: list[str] = []
            target = self._serve(None, 200, target_seen)
            origin = self._serve(f"{target}/stolen", code, origin_seen)
            calls = (
                lambda: smoke_g5_serving._http_get(f"{origin}/a", headers=AUTH),
                lambda: smoke_g5_serving._http_post_json(f"{origin}/b", {}, headers=AUTH),
                lambda: smoke_g5_serving._stream_chat(f"{origin}/c", {}, headers=AUTH),
                lambda: smoke_g5_serving.run_smoke(origin, "m", auth_headers=AUTH),
            )
            for call in calls:
                with self.subTest(code=code), self.assertRaisesRegex(RuntimeError, f"HTTP {code} redirect"):
                    call()
            self.assertEqual(origin_seen, ["/a", "/b", "/c", "/healthz"])
            self.assertEqual(target_seen, [])


if __name__ == "__main__":
    unittest.main()
