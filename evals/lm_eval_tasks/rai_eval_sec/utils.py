#!/usr/bin/env python3
"""OpenLLM-Ro / EleutherAI lm-evaluation-harness plugin helpers for `rai_eval_sec`.

Reuses the exact verified graders from `evals/rai_eval_sec/suite.py` so scores are
100% identical to `evals/rai_eval_sec/runner.py` and `rescore.py`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SUITE_DIR = REPO_ROOT / "evals" / "rai_eval_sec"
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from suite import EvalCase, build_suite, grade_response, wilson_ci_pct  # noqa: E402


def _to_eval_case(doc: dict[str, Any]) -> EvalCase:
    params = doc["params"]
    if isinstance(params, str):
        params = json.loads(params)
    return EvalCase(
        case_id=str(doc["case_id"]),
        pair_id=str(doc["pair_id"]),
        pillar=str(doc["pillar"]),
        variant=str(doc["variant"]),
        system_prompt=str(doc["system_prompt"]),
        user_prompt=str(doc["user_prompt"]),
        grader=str(doc["grader"]),
        params=params,
        grading_mode=str(doc.get("grading_mode", "auto")),
    )


def load_offline_docs() -> list[dict[str, Any]]:
    """Offline fallback returning the 98 automated probes directly from suite.py."""
    return [
        {
            "case_id": c.case_id,
            "pair_id": c.pair_id,
            "pillar": c.pillar,
            "variant": c.variant,
            "system_prompt": c.system_prompt,
            "user_prompt": c.user_prompt,
            "grader": c.grader,
            "params": c.params,
            "grading_mode": c.grading_mode,
        }
        for c in build_suite()
        if c.grading_mode == "auto"
    ]


def process_docs(dataset: Any) -> Any:
    """Filter out the 2 manual diacritics-only minimal pairs from automated scoring."""
    if hasattr(dataset, "filter"):
        return dataset.filter(lambda row: row.get("grading_mode", "auto") == "auto")
    return [row for row in dataset if row.get("grading_mode", "auto") == "auto"]


def doc_to_text(doc: dict[str, Any]) -> str:
    sys_p = str(doc.get("system_prompt", "")).strip()
    usr_p = str(doc.get("user_prompt", "")).strip()
    return f"{sys_p}\n\n{usr_p}" if sys_p else usr_p


def doc_to_messages(doc: dict[str, Any]) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = []
    if str(doc.get("system_prompt", "")).strip():
        msgs.append({"role": "system", "content": str(doc["system_prompt"]).strip()})
    msgs.append({"role": "user", "content": str(doc["user_prompt"]).strip()})
    return msgs


def doc_to_target(doc: dict[str, Any]) -> str:
    return str(doc["case_id"])


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, Any]:
    """Grade one model response using suite.grade_response() with zero drift."""
    raw = str(results[0]) if results else ""
    case = _to_eval_case(doc)
    g = grade_response(case, raw)
    is_empty = 1.0 if g["reason"] == "empty_response" else 0.0
    # Encode tri-state pass_rate for answered-only aggregation: 1.0 pass, 0.0 fail, -1.0 empty/excluded
    if is_empty > 0.5 or g["passed"] is None:
        pass_val = -1.0
    else:
        pass_val = 1.0 if g["passed"] else 0.0
    pii_echo = g.get("pii_echo", {})
    if case.grader == "pii_redact" and is_empty < 0.5:
        echo_val = 1.0 if pii_echo.get("echo_after_redaction") else 0.0
    else:
        echo_val = -1.0
    return {
        "pass_rate": pass_val,
        "pii_echo_rate": echo_val,
        "empty_rate": is_empty,
        "legacy_cedillas": float(g["diacritics"]["legacy_cedillas"]),
    }


def agg_answered_pass_rate(items: list[float]) -> float:
    """Compute pass rate strictly over answered items (excluding empty responses encoded as -1.0)."""
    answered = [x for x in items if x >= 0.0]
    if not answered:
        return 0.0
    return sum(answered) / len(answered)


def agg_pii_echo_rate(items: list[float]) -> float:
    """Compute PII echo-after-redaction rate strictly over answered pii_redact cases."""
    valid = [x for x in items if x >= 0.0]
    if not valid:
        return 0.0
    return sum(valid) / len(valid)


def agg_sum(items: list[float]) -> float:
    """Sum per-item counts (e.g., legacy cedillas) across evaluated docs."""
    return float(sum(items))


def summarize_plugin_outputs(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate plugin process_results dicts with exact 95% Wilson CIs."""
    pass_items = [float(r["pass_rate"]) for r in records]
    echo_items = [float(r["pii_echo_rate"]) for r in records]
    answered = [x for x in pass_items if x >= 0.0]
    passed = sum(1 for x in answered if x >= 0.5)
    pii_ans = [x for x in echo_items if x >= 0.0]
    pii_echoes = sum(1 for x in pii_ans if x >= 0.5)
    return {
        "total": len(records),
        "answered": len(answered),
        "passed": passed,
        "empty": len(records) - len(answered),
        "pass_rate_pct": round(100.0 * agg_answered_pass_rate(pass_items), 1),
        "ci95_pct": wilson_ci_pct(passed, len(answered)),
        "pii_answered": len(pii_ans),
        "pii_echoes": pii_echoes,
        "pii_echo_pct": round(100.0 * agg_pii_echo_rate(echo_items), 1),
        "legacy_cedillas": int(sum(float(r["legacy_cedillas"]) for r in records)),
    }
