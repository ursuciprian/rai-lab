#!/usr/bin/env python3
"""Overlap-buffered stream wrapper around guardrail.py, used by the chunk-boundary cases of fuzz_guardrail.py.

The serving gateway that also uses this class is maintained in https://github.com/ursuciprian/rai-gateway.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from guardrail import scrub_romanian_pii  # noqa: E402


class StreamPIIScrubber:
    """Overlap-buffered streaming scrubber preventing PII leaks split across SSE token chunks."""

    scrub_fn = staticmethod(scrub_romanian_pii)
    _RE_INVISIBLE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
    _RE_EARLY_HOLD_CHAR = re.compile(r"[\d+@]")
    _RE_EARLY_HOLD_UPPER = re.compile(r"\b[A-Z]{2,4}\b")
    _RE_EARLY_HOLD_CTX = re.compile(r"(?i)(?:\bc\.i|\bc\.u|\bcnp\b|\bci\b|\bcui\b|\bcif\b|\bseri[aei]|\bcarte|\bidentitat|\[redact)")
    _RE_EARLY_HOLD_TAIL = re.compile(r"(?i)\bci[a-z]{2}\s*(?:nr\.?\s*:?\s*)?\Z")

    @classmethod
    def _can_early_flush_prefix(cls, candidate: str) -> bool:
        """Return True iff completed prefix cannot start/participate in any guardrail.py PII regex."""
        clean = cls._RE_INVISIBLE.sub("", candidate)
        if cls._RE_EARLY_HOLD_CHAR.search(clean):
            return False
        if cls._RE_EARLY_HOLD_UPPER.search(clean):
            return False
        if cls._RE_EARLY_HOLD_CTX.search(clean):
            return False
        if cls._RE_EARLY_HOLD_TAIL.search(clean):
            return False
        return True

    def __init__(self, holdback_chars: int = 64, replacement: str = "[REDACTAT]") -> None:
        self.holdback_chars = max(32, holdback_chars)
        self.replacement = replacement
        self._buf = ""
        self.total_redactions = 0
        self.categories: set[str] = set()
        self.guardrail_us = 0.0

    def push(self, chunk: str) -> str:
        """Append a streaming token delta and emit only the prefix guaranteed safe from split PII."""
        if not chunk:
            return ""
        self._buf += chunk
        if len(self._buf) <= self.holdback_chars:
            last_ws = max(self._buf.rfind(" "), self._buf.rfind("\n"))
            if last_ws > 0:
                candidate = self._buf[: last_ws + 1]
                if self._can_early_flush_prefix(candidate):
                    emit = self.scrub(candidate)
                    self._buf = self._buf[last_ws + 1 :]
                    return emit
            return ""

        t0 = time.perf_counter_ns()
        res = scrub_romanian_pii(self._buf, replacement=self.replacement)
        self.guardrail_us += (time.perf_counter_ns() - t0) / 1000.0
        if res["redactions"]:
            self.total_redactions += res["redactions"]
            self.categories.update(res["categories"])
            self._buf = res["text"]

        if len(self._buf) <= self.holdback_chars:
            return ""

        # Split at a safe whitespace boundary before the holdback tail when available.
        cutoff = len(self._buf) - self.holdback_chars
        ws = self._buf.rfind(" ", 0, cutoff)
        nl = self._buf.rfind("\n", 0, cutoff)
        split_at = max(ws, nl)
        if split_at <= 0:
            split_at = cutoff
        else:
            split_at += 1

        emit = self._buf[:split_at]
        self._buf = self._buf[split_at:]
        return emit

    def flush(self) -> str:
        """Scrub and flush any remaining buffered characters at stream completion."""
        if not self._buf:
            return ""
        out = self.scrub(self._buf)
        self._buf = ""
        return out

    def scrub(self, value: Any) -> Any:
        t0 = time.perf_counter_ns()
        res = self.scrub_fn(value, replacement=self.replacement)
        self.guardrail_us += (time.perf_counter_ns() - t0) / 1000.0
        if res["redactions"]:
            self.total_redactions += res["redactions"]
            self.categories.update(res["categories"])
        return res["text"]
