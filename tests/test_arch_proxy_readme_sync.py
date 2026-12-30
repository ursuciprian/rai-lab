"""Verify README.md and ARCH_PROXY_REPORT.md match exact aggregated JSON values."""

from __future__ import annotations

import json
import statistics
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestArchProxyReadmeSync(unittest.TestCase):
    def test_readme_and_arch_proxy_report_match_saved_3seed_jsons(self) -> None:
        res_dir = ROOT / "results" / "arch_proxy_bpe64k_ro70"
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        report = (res_dir / "ARCH_PROXY_REPORT.md").read_text(encoding="utf-8")

        def _stats(prefix: str) -> tuple[float, float, float, list[float]]:
            runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(res_dir.glob(f"{prefix}*_summary.json"))]
            self.assertEqual(sorted(r["seed"] for r in runs), [42, 43, 44], prefix)
            vals = [float(r["final_val_bpb"]) for r in runs]
            return (
                round(statistics.mean(vals), 4),
                round(statistics.stdev(vals), 4),
                round(max(vals) - min(vals), 4),
                vals,
            )

        d_mean, d_std, d_spread, _ = _stats("dense_gqa")
        m_mean, m_std, m_spread, _ = _stats("sparse_moe_gqa")
        sc_mean, sc_std, _, _ = _stats("hybrid_shortconv_gqa")
        w128_mean, w128_std, w128_spread, _ = _stats("hybrid_swa_w128")

        moe_delta = round(m_mean - d_mean, 4)
        pairwise_gate = round(2.0 * max(d_spread, m_spread), 4)
        family_gate = round(2.0 * max(d_spread, m_spread, w128_spread), 4)

        for label, text in (("README.md", readme), ("ARCH_PROXY_REPORT.md", report)):
            self.assertIn(f"{d_mean:.4f} ± {d_std:.4f}", text, label)
            self.assertIn(f"{m_mean:.4f} ± {m_std:.4f}", text, label)
            self.assertIn(f"{moe_delta:+.4f}", text, label)
            self.assertIn(f"{sc_mean:.4f} ± {sc_std:.4f}", text, label)
            self.assertIn(f"{w128_mean:.4f} ± {w128_std:.4f}", text, label)
            self.assertIn(f"{pairwise_gate:.4f}", text, label)
            self.assertIn(f"{family_gate:.4f}", text, label)
            # Zero stale values or retracted claims
            for stale in ("0.9996", "1.0172", "-0.0191", "on all 3 seeds"):
                self.assertNotIn(stale, text, f"Stale token {stale!r} found in {label}")


if __name__ == "__main__":
    unittest.main()
