#!/usr/bin/env python3
"""Unit tests verifying report chart generation, XML validity, and Markdown image embeds."""

from __future__ import annotations

import re
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from render_report_charts import (  # noqa: E402
    render_diacritics_108_svg,
    render_guarded_gateway_svg,
    render_guardrail_svg,
    render_pii_echo_ab_svg,
    render_sft_gate_svg,
)


class TestRenderReportCharts(unittest.TestCase):
    def test_all_svg_renderers_produce_valid_xml_with_viewbox(self) -> None:
        svgs = [
            render_pii_echo_ab_svg(REPO_ROOT / "results/rai_eval_sec/ablation", REPO_ROOT / "results/rai_eval_sec"),
            render_guardrail_svg(REPO_ROOT / "results/rai_eval_sec/guardrail/guardrail_benchmark.json"),
            render_diacritics_108_svg(REPO_ROOT / "results/diacritics"),
            render_guarded_gateway_svg(REPO_ROOT / "results/guarded_gateway/live_smoke_report.json"),
            render_sft_gate_svg(REPO_ROOT / "results/sft_gate/sft_gate_demo_report.json"),
        ]
        for s in svgs:
            self.assertIn("viewBox=", s)
            root = ET.fromstring(s)
            self.assertTrue(root.tag.endswith("svg"))

    def test_every_main_report_has_valid_embedded_svgs(self) -> None:
        reports = (
            [
                p
                for p in sorted((REPO_ROOT / "results").rglob("*.md"))
                if not p.name.endswith("_items.md")
            ]
            + sorted((REPO_ROOT / "docs" / "adr").glob("*.md"))
            + [
                REPO_ROOT / "README.md",
                REPO_ROOT / "OVERNIGHT_REPORT.md",
                REPO_ROOT / "SPRINT01_EMPIRICAL_REPORT.md",
                REPO_ROOT / "SOTA_STACK_AND_SPRINT01_PROPOSAL.md",
                REPO_ROOT / "evals" / "rai_eval_sec" / "README.md",
                REPO_ROOT / "evals" / "diacritics" / "README.md",
                REPO_ROOT / "evals" / "lm_eval_tasks" / "README.md",
            ]
        )
        for md in reports:
            txt = md.read_text(encoding="utf-8")
            imgs = [
                rel
                for rel in re.findall(r"!\[[^\]]*\]\(([^)]+\.svg)\)", txt)
                if not rel.startswith(("http://", "https://"))
            ]
            self.assertGreaterEqual(len(imgs), 1, f"Report/README missing embedded SVG chart: {md}")
            for rel in imgs:
                target = (md.parent / rel).resolve()
                self.assertTrue(target.is_file(), f"Broken SVG link {rel} in {md}")
                svg_txt = target.read_text(encoding="utf-8")
                self.assertIn("viewBox=", svg_txt, f"SVG missing viewBox: {target}")
                ET.fromstring(svg_txt)

    def test_all_svgs_have_zero_text_overlaps_divider_crossings_or_canvas_clips(self) -> None:
        results_dir = REPO_ROOT / "results"
        svgs = sorted(results_dir.rglob("*.svg"))
        self.assertGreaterEqual(len(svgs), 20)
        failures: list[str] = []
        for svg_path in svgs:
            root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
            vb = [float(v) for v in root.attrib["viewBox"].split()]
            vb_x, vb_y, vb_w, vb_h = vb

            vlines: list[tuple[float, float, float]] = []
            texts: list[tuple[float, float, float, float, str]] = []
            for el in root.iter():
                tag = el.tag.split("}")[-1]
                if tag == "line":
                    x1 = float(el.attrib.get("x1", "0"))
                    x2 = float(el.attrib.get("x2", "0"))
                    y1 = float(el.attrib.get("y1", "0"))
                    y2 = float(el.attrib.get("y2", "0"))
                    if abs(x1 - x2) < 0.5 and abs(y2 - y1) > 100 and "stroke-dasharray" not in el.attrib:
                        vlines.append((x1, min(y1, y2), max(y1, y2)))
                elif tag == "text":
                    content = " ".join("".join(el.itertext()).split())
                    if not content:
                        continue
                    tx = float(el.attrib.get("x", "0"))
                    ty = float(el.attrib.get("y", "0"))
                    fs = float(el.attrib.get("font-size", "11").replace("px", ""))
                    fw = el.attrib.get("font-weight", "400")
                    factor = 0.61 if fw in ("600", "700", "bold") else 0.58
                    anchor = el.attrib.get("text-anchor", "start")
                    tw = len(content) * fs * factor
                    if anchor == "middle":
                        x0, x1 = tx - tw / 2.0, tx + tw / 2.0
                    elif anchor == "end":
                        x0, x1 = tx - tw, tx
                    else:
                        x0, x1 = tx, tx + tw
                    y0, y1 = ty - fs * 0.86, ty + fs * 0.20
                    texts.append((x0, y0, x1, y1, content))

            rel = svg_path.relative_to(results_dir)
            for i, (x0, y0, x1, y1, txt) in enumerate(texts):
                if x0 < vb_x + 2.0 or x1 > vb_x + vb_w - 2.0 or y0 < vb_y + 1.0 or y1 > vb_y + vb_h - 1.0:
                    failures.append(
                        f"{rel}: CANVAS_CLIP ({x0:.1f}..{x1:.1f}, {y0:.1f}..{y1:.1f} vs "
                        f"{vb_x:.0f}..{vb_x + vb_w:.0f}, {vb_y:.0f}..{vb_y + vb_h:.0f}): {txt!r}"
                    )
                for vx, vy1, vy2 in vlines:
                    if x0 < vx - 3.0 and x1 > vx + 3.0 and y1 >= vy1 and y0 <= vy2:
                        failures.append(f"{rel}: DIVIDER_CROSS x={vx:.1f}: {txt!r} ({x0:.1f}..{x1:.1f})")
                for j in range(i + 1, len(texts)):
                    bx0, by0, bx1, by1, btxt = texts[j]
                    ix = min(x1, bx1) - max(x0, bx0)
                    iy = min(y1, by1) - max(y0, by0)
                    if ix > 1.0 and iy > 1.0:
                        failures.append(f"{rel}: TEXT_OVERLAP dx={ix:.1f} dy={iy:.1f}: {txt!r} <--> {btxt!r}")

        self.assertEqual(failures, [], "SVG geometry issues found:\n" + "\n".join(failures))

    def test_reports_and_svgs_have_zero_person_or_handle_names(self) -> None:
        """Keep all public reports, ADRs, READMEs, and SVG charts strictly task/artifact-focused (no person/handle names)."""
        banned = re.compile(
            r"\b(pax|pax-bpe|pax-k|hwang|dan\s+stan|lucian|karina|raul|leonard|"
            r"adrian\s+rotaru|andrei\s+berceanu|andrei\s+cosma|andrei\s+costea|"
            r"andreea|florin|emanuel|silviu|kamvia|forgotcomma)\b",
            re.IGNORECASE,
        )
        targets = (
            [
                p
                for p in sorted((REPO_ROOT / "results").rglob("*.md"))
                if not p.name.endswith("_items.md")
            ]
            + sorted((REPO_ROOT / "results").rglob("*.svg"))
            + sorted((REPO_ROOT / "docs" / "adr").glob("*.md"))
            + [
                REPO_ROOT / "README.md",
                REPO_ROOT / "OVERNIGHT_REPORT.md",
                REPO_ROOT / "SPRINT01_EMPIRICAL_REPORT.md",
                REPO_ROOT / "SOTA_STACK_AND_SPRINT01_PROPOSAL.md",
                REPO_ROOT / "evals" / "rai_eval_sec" / "README.md",
                REPO_ROOT / "evals" / "diacritics" / "README.md",
                REPO_ROOT / "evals" / "lm_eval_tasks" / "README.md",
            ]
        )
        hits: list[str] = []
        for path in targets:
            if not path.is_file():
                continue
            txt = path.read_text(encoding="utf-8")
            found = sorted(set(banned.findall(txt)))
            if found:
                hits.append(f"{path.relative_to(REPO_ROOT)}: {found}")
        self.assertEqual(hits, [], "Person/handle names found in public reports/SVGs:\n" + "\n".join(hits))


if __name__ == "__main__":
    unittest.main()
