#!/usr/bin/env python3
"""CI verification tests for documented quick-start CLI commands (AGY_STEER.md A.4)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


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
