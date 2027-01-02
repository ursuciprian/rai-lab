#!/usr/bin/env python3
"""CI verification tests for documented quick-start CLI commands and no-remeasure report regen."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

try:
    from lm_eval.tasks import TaskManager  # type: ignore[import-not-found]

    HAS_LM_EVAL = True
except Exception:
    HAS_LM_EVAL = False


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
