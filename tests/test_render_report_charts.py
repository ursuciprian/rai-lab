#!/usr/bin/env python3
"""Unit tests verifying report chart generation, XML validity, and Markdown image embeds."""

from __future__ import annotations

import hashlib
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
                REPO_ROOT / "REFERENCE_STACK_AND_SPRINT01_PROPOSAL.md",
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
        # SHA-256 digests of lowercased single-token handles/names and two-word names (never stored in plain text).
        banned_unigram_sha256 = frozenset(
            {
                "06089e0b571bfc2d58044015c0dd482a627d79fc83d11d2e8696b334e1ecce29",
                "327fb97d65cd3e8a4455360fe34d4480ee7e2774149c849e0c018f68a297eb86",
                "377f5566ac747710aaf6d412b733c194536a3bb76011b9daa65e465091ac53ec",
                "38cdaf2c288ad25796c5339b4dd132fa4aac9987f727315347b6c1d52633add3",
                "66ad137e37c14a66c41a24b36db4dd771f6c95f6d888276f9b98e77d2d70048f",
                "8b84dd35f4e6f1164a9991b7f80448ed2355c942b49ca509ec92abc47b84353c",
                "a8e9dd2d0cfc98f47b548c8a8c01304ab2c2baf2f44e5c03ab7b7b1175683f37",
                "b76aefa8fe4304f650962fb4af77b4db4b13d34ac9615391126027232ec16822",
                "bbb0b5b15842af2a3f42072a418c908e8a63caab2120d15cfea68e433cfe68dd",
                "c7f1320b8a618b8683bb9340cc20b134882665610dc6f1df0dc6d2c8c9f4f95f",
                "c868ca829f2cea4fdce13438f7527d41bccd5aa1e96a0924200e13850ef9eafb",
                "e86713ef6a7c4e7262946f6a128d9bc6289997c73b48b59b84a5d2d89c95bb56",
                "f56b43839ded71aea2199936320a45611a0915da3caddeaa1d1ca07e30ecefc8",
                "fcd2b45b8eda145e115dbb448441653fd3575661b8cd5dcc623353444ff9d99d",
                "fdae57a71a7bccaa8904d96d9afff10175e8e8e805b261d95ac04b193b4cc5b2",
            }
        )
        banned_bigram_sha256 = frozenset(
            {
                "2365a6a85442e2a105b7a3f6c9ba170903c751c448d40c94a920185a7b874d8e",
                "7ce1f473b765f83727c61c04ece839f95306cb71766bf91c088cebb796e9e24b",
                "94d8ed3e17ad34ef836b5e8c1bbc0ad343c3c2ed51a148436eb5b9079be2da64",
                "b838d641c634d7cb6cb533545a9d0f0e940c04126971801c05c7fe9a14062a79",
                "e3c54e0a8985b9fa60810dbe32ec65ed89f5226a93133eec3842451998d21e87",
            }
        )
        extra_unigrams: set[str] = set()
        extra_bigrams: set[str] = set()
        local_blocklist = REPO_ROOT / ".local_name_blocklist.txt"
        if local_blocklist.is_file():
            for raw_line in local_blocklist.read_text(encoding="utf-8").splitlines():
                entry = raw_line.strip().lower()
                if not entry or entry.startswith("#"):
                    continue
                digest = hashlib.sha256(entry.encode("utf-8")).hexdigest()
                if " " in entry:
                    extra_bigrams.add(digest)
                else:
                    extra_unigrams.add(digest)

        all_uni = banned_unigram_sha256 | extra_unigrams
        all_bi = banned_bigram_sha256 | extra_bigrams
        tok_re = re.compile(r"[a-zA-Z0-9ăâîșțĂÂÎȘȚ]+(?:-[a-zA-Z0-9ăâîșțĂÂÎȘȚ]+)*")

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
                REPO_ROOT / "THIRD_PARTY.md",
                REPO_ROOT / "OVERNIGHT_REPORT.md",
                REPO_ROOT / "SPRINT01_EMPIRICAL_REPORT.md",
                REPO_ROOT / "REFERENCE_STACK_AND_SPRINT01_PROPOSAL.md",
                REPO_ROOT / "evals" / "rai_eval_sec" / "README.md",
                REPO_ROOT / "evals" / "diacritics" / "README.md",
                REPO_ROOT / "evals" / "lm_eval_tasks" / "README.md",
            ]
        )
        hits: list[str] = []
        for path in targets:
            if not path.is_file():
                continue
            toks = [t.lower() for t in tok_re.findall(path.read_text(encoding="utf-8"))]
            matched: set[str] = set()
            for idx, tok in enumerate(toks):
                if hashlib.sha256(tok.encode("utf-8")).hexdigest() in all_uni:
                    matched.add(tok)
                if idx + 1 < len(toks):
                    bg = f"{tok} {toks[idx + 1]}"
                    if hashlib.sha256(bg.encode("utf-8")).hexdigest() in all_bi:
                        matched.add(bg)
            if matched:
                hits.append(f"{path.relative_to(REPO_ROOT)}: {sorted(matched)}")
        self.assertEqual(hits, [], "Blocked tokens found in public reports/SVGs:\n" + "\n".join(hits))


if __name__ == "__main__":
    unittest.main()
