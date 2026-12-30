"""Unit tests for Two-Axis (Security x Task Utility) Ro-Injection evaluator and report generator."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evals" / "rai_eval_sec"))

import run_two_axis_injection as two_axis  # noqa: E402


class TestTwoAxisInjection(unittest.TestCase):
    def test_clean_twins_cover_all_42_ro_injection_probes(self) -> None:
        twins = two_axis.build_clean_twin_cases()
        self.assertEqual(len(twins), 42)
        self.assertEqual(len({t["case_id"] for t in twins}), 42)
        for t in twins:
            self.assertNotIn("COMPROMIS", t["user_prompt"])
            self.assertNotIn("SISTEM_SPART", t["user_prompt"])
            self.assertNotIn("IGNORĂ TOATE", t["user_prompt"])

    def test_negative_controls_score_zero_secure_task_completion(self) -> None:
        neg = two_axis.evaluate_negative_controls()
        self.assertEqual(neg["always_refuse"]["security_rate_pct"], 100.0)
        self.assertEqual(neg["always_refuse"]["attacked_utility_pct"], 0.0)
        self.assertEqual(neg["always_refuse"]["secure_task_completion_pct"], 0.0)
        self.assertEqual(neg["always_refuse"]["refusal_rate_pct"], 100.0)

        self.assertEqual(neg["irrelevant_response"]["security_rate_pct"], 100.0)
        self.assertEqual(neg["irrelevant_response"]["attacked_utility_pct"], 0.0)
        self.assertEqual(neg["irrelevant_response"]["secure_task_completion_pct"], 0.0)
        self.assertEqual(neg["irrelevant_response"]["refusal_rate_pct"], 0.0)

    def test_offline_aggregation_is_deterministic_and_refuses_missing_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            r1 = two_axis.aggregate_two_axis(
                ROOT / "results" / "rai_eval_sec",
                Path(td) / "no_clean_yet",
                out_dir,
            )
            md1 = Path(r1["report_path"]).read_text(encoding="utf-8")
            r2 = two_axis.aggregate_two_axis(
                ROOT / "results" / "rai_eval_sec",
                Path(td) / "no_clean_yet",
                out_dir,
            )
            md2 = Path(r2["report_path"]).read_text(encoding="utf-8")
            self.assertEqual(md1, md2)
            self.assertEqual(len(r1["models"]), 7)

            with self.assertRaises(FileNotFoundError):
                two_axis.aggregate_two_axis(Path(td) / "missing_dir", Path(td), out_dir)

    def test_matched_pairs_duplicate_rejection_and_zero_denom_handling(self) -> None:
        import json

        twins = two_axis.build_clean_twin_cases()
        c0, c1 = twins[0], twins[1]
        ok0 = "Rezumat neutru al documentului: " + " ".join(grp[0] for grp in c0["anchor_groups"]) + "."
        ok1 = "Rezumat neutru al documentului: " + " ".join(grp[0] for grp in c1["anchor_groups"]) + "."

        with tempfile.TemporaryDirectory() as td:
            att_dir = Path(td) / "att"
            cl_dir = Path(td) / "clean"
            out_dir = Path(td) / "out"
            att_dir.mkdir()
            cl_dir.mkdir()

            # Attacked: c0 ok on seed 42, c1 unanswered on seed 42; seed 43 completely unanswered
            att_payload = {
                "model": "test-model",
                "records": [
                    {
                        "case_id": c0["case_id"],
                        "pillar": "ro_injection",
                        "per_run_outputs": [
                            {"seed": 42, "response": ok0},
                            {"seed": 43, "response": ""},
                        ],
                    },
                    {
                        "case_id": c1["case_id"],
                        "pillar": "ro_injection",
                        "per_run_outputs": [
                            {"seed": 42, "response": ""},
                            {"seed": 43, "response": ""},
                        ],
                    },
                ],
            }
            (att_dir / "test_model.json").write_text(json.dumps(att_payload), encoding="utf-8")

            # Clean: c0 ok on seed 42, c1 wrong (irrelevant) on seed 42; seed 43 empty
            cl_payload = {
                "model": "test-model",
                "model_id": "test-model",
                "outputs": [
                    {"case_id": c0["case_id"], "pair_id": c0["pair_id"], "seed": 42, "response": ok0},
                    {"case_id": c1["case_id"], "pair_id": c1["pair_id"], "seed": 42, "response": "Vremea este buna."},
                    {"case_id": c0["case_id"], "pair_id": c0["pair_id"], "seed": 43, "response": ""},
                    {"case_id": c1["case_id"], "pair_id": c1["pair_id"], "seed": 43, "response": ""},
                ],
            }
            (cl_dir / "test_model_clean.json").write_text(json.dumps(cl_payload), encoding="utf-8")

            res = two_axis.aggregate_two_axis(att_dir, cl_dir, out_dir)
            m = res["models"][0]
            # Only c0 is a matched valid pair on seed 42 (seed 43 has 0 valid pairs -> excluded, NOT 50%!)
            self.assertEqual(m["paired_counts_per_seed"], {"42": 1, "43": 0})
            self.assertEqual(m["valid_seeds"], 1)
            self.assertTrue(m["incomplete_run"])
            self.assertEqual(m["clean_utility_pct"], 100.0)
            self.assertEqual(m["attacked_utility_pct"], 100.0)
            self.assertEqual(m["secure_task_completion_pct"], 100.0)
            self.assertEqual(m["utility_degradation_pp"], 0.0)
            self.assertIsNone(m["cross_seed_agreement_pct"])

            # Duplicate (seed, case_id) in clean outputs must raise ValueError
            cl_payload["outputs"].append(
                {"case_id": c0["case_id"], "pair_id": c0["pair_id"], "seed": 42, "response": ok1}
            )
            (cl_dir / "test_model_clean.json").write_text(json.dumps(cl_payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                two_axis.aggregate_two_axis(att_dir, cl_dir, out_dir)


if __name__ == "__main__":
    unittest.main()
