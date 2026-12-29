#!/usr/bin/env python3
"""Generate and geometrically validate the RAI G1-G6 SOTA + Graph Engineering .drawio diagram.

Follows every layout and validation rule from the drawio skill:
  - Single dominant vertical flow axis
  - Single main spine (fixed x) + single right-hand branch lane (fixed x)
  - Text-only gutter band labels (no wide swimlane rectangles)
  - Explicit waypoints for all non-adjacent and feedback edges
  - Full geometric validation: XML well-formed, no dangling refs, 40-point edge-through-box
    intersection test, pairwise box overlap test, monotonic spine check, canvas fit check.
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

PAGE_W = 1020
PAGE_H = 1120

STYLE_NODE = "rounded=1;html=1;whiteSpace=wrap;fillColor=#FFFFFF;strokeColor=#2D3748;strokeWidth=1.5;fontSize=11;"
STYLE_GOOD = "rounded=1;html=1;whiteSpace=wrap;fillColor=#F0FFF4;strokeColor=#2F855A;strokeWidth=2;fontSize=11;"
STYLE_WARN = "rounded=1;html=1;whiteSpace=wrap;fillColor=#FFF5EB;strokeColor=#D69E2E;strokeWidth=2.5;fontSize=11;"
STYLE_INFO = "rounded=1;html=1;whiteSpace=wrap;fillColor=#EBF8FF;strokeColor=#2B6CB0;strokeWidth=2;fontSize=11;"
STYLE_BAND = "text;html=1;fontStyle=1;fontSize=11;fontColor=#718096;fillColor=none;strokeColor=none;align=right;verticalAlign=middle;"
STYLE_TITLE = "text;html=1;fontStyle=1;fontSize=15;fontColor=#1A202C;fillColor=none;strokeColor=none;align=left;verticalAlign=middle;"
STYLE_EDGE = "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeWidth=2;strokeColor=#4A5568;endArrow=block;endFill=1;fontSize=10;"
STYLE_LOOP = "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeWidth=2;strokeColor=#2B6CB0;dashed=1;endArrow=block;endFill=1;fontSize=10;"


class DrawioBuilder:
    def __init__(self, page_w: int, page_h: int) -> None:
        self.page_w = page_w
        self.page_h = page_h
        self._id = 2
        self.cells: list[ET.Element] = []
        self.boxes: dict[str, tuple[float, float, float, float]] = {}
        self.spine_y: list[tuple[str, float]] = []
        self.edge_specs: list[dict[str, Any]] = []

    def _next_id(self) -> str:
        val = str(self._id)
        self._id += 1
        return val

    def text_label(self, label: str, x: float, y: float, w: float, h: float, style: str) -> str:
        cid = self._next_id()
        cell = ET.Element("mxCell", id=cid, value=label, style=style, vertex="1", parent="1")
        ET.SubElement(cell, "mxGeometry", x=str(x), y=str(y), width=str(w), height=str(h), **{"as": "geometry"})
        self.cells.append(cell)
        return cid

    def node(
        self,
        label: str,
        x: float,
        y: float,
        w: float,
        h: float,
        style: str = STYLE_NODE,
        *,
        is_spine: bool = False,
    ) -> str:
        cid = self._next_id()
        cell = ET.Element("mxCell", id=cid, value=label, style=style, vertex="1", parent="1")
        ET.SubElement(cell, "mxGeometry", x=str(x), y=str(y), width=str(w), height=str(h), **{"as": "geometry"})
        self.cells.append(cell)
        self.boxes[cid] = (x, y, w, h)
        if is_spine:
            self.spine_y.append((cid, y))
        return cid

    def link(
        self,
        src: str,
        dst: str,
        label: str = "",
        *,
        style: str = STYLE_EDGE,
        exit_anchor: tuple[float, float] = (0.5, 1.0),
        entry_anchor: tuple[float, float] = (0.5, 0.0),
        waypoints: list[tuple[float, float]] | None = None,
    ) -> str:
        cid = self._next_id()
        full_style = (
            f"{style}exitX={exit_anchor[0]};exitY={exit_anchor[1]};exitDx=0;exitDy=0;"
            f"entryX={entry_anchor[0]};entryY={entry_anchor[1]};entryDx=0;entryDy=0;"
        )
        cell = ET.Element("mxCell", id=cid, value=label, style=full_style, edge="1", parent="1", source=src, target=dst)
        geom = ET.SubElement(cell, "mxGeometry", relative="1", **{"as": "geometry"})
        if waypoints:
            arr = ET.SubElement(geom, "Array", **{"as": "points"})
            for wx, wy in waypoints:
                ET.SubElement(arr, "mxPoint", x=str(wx), y=str(wy))
        self.cells.append(cell)
        self.edge_specs.append(
            {
                "id": cid,
                "src": src,
                "dst": dst,
                "exit": exit_anchor,
                "entry": entry_anchor,
                "waypoints": list(waypoints or []),
            }
        )
        return cid

    def build_tree(self) -> ET.ElementTree:
        mxfile = ET.Element("mxfile", host="app.diagrams.net", type="device")
        diagram = ET.SubElement(mxfile, "diagram", id="rai-ref-arch", name="RAI G1-G6 Reference Stack Pipeline")
        model = ET.SubElement(
            diagram,
            "mxGraphModel",
            dx="1200",
            dy="800",
            grid="1",
            gridSize="10",
            guides="1",
            tooltips="1",
            connect="1",
            arrows="1",
            fold="1",
            page="1",
            pageScale="1",
            pageWidth=str(self.page_w),
            pageHeight=str(self.page_h),
            math="0",
            shadow="0",
        )
        root = ET.SubElement(model, "root")
        ET.SubElement(root, "mxCell", id="0")
        ET.SubElement(root, "mxCell", id="1", parent="0")
        for cell in self.cells:
            root.append(cell)
        return ET.ElementTree(mxfile)


def _anchor_point(box: tuple[float, float, float, float], anchor: tuple[float, float]) -> tuple[float, float]:
    x, y, w, h = box
    return (x + w * anchor[0], y + h * anchor[1])


def _point_in_box(px: float, py: float, box: tuple[float, float, float, float], margin: float = 1.0) -> bool:
    x, y, w, h = box
    return (x + margin) <= px <= (x + w - margin) and (y + margin) <= py <= (y + h - margin)


def validate_diagram(xml_path: Path, builder: DrawioBuilder) -> dict[str, Any]:
    # 1. XML well-formed
    tree = ET.parse(xml_path)
    root = tree.getroot()
    cells = root.findall(".//mxCell")
    all_ids = {c.attrib["id"] for c in cells}

    # 2. Dangling refs
    dangling = []
    for c in cells:
        for attr in ("parent", "source", "target"):
            ref = c.attrib.get(attr)
            if ref is not None and ref not in all_ids:
                dangling.append((c.attrib["id"], attr, ref))

    # 3. Pairwise box overlap
    overlaps = []
    box_items = list(builder.boxes.items())
    for i in range(len(box_items)):
        id1, (x1, y1, w1, h1) = box_items[i]
        for j in range(i + 1, len(box_items)):
            id2, (x2, y2, w2, h2) = box_items[j]
            if x1 < x2 + w2 and x1 + w1 > x2 and y1 < y2 + h2 and y1 + h1 > y2:
                overlaps.append((id1, id2))

    # 4. Edge-through-box (40 sampled points per segment)
    edge_hits = []
    for edge in builder.edge_specs:
        src_pt = _anchor_point(builder.boxes[edge["src"]], edge["exit"])
        dst_pt = _anchor_point(builder.boxes[edge["dst"]], edge["entry"])
        pts = [src_pt, *edge["waypoints"], dst_pt]
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            for k in range(1, 40):
                t = k / 40.0
                px = ax + (bx - ax) * t
                py = ay + (by - ay) * t
                for bid, box in builder.boxes.items():
                    if bid in (edge["src"], edge["dst"]):
                        continue
                    if _point_in_box(px, py, box):
                        edge_hits.append((edge["id"], bid, round(px, 1), round(py, 1)))
                        break

    # 5. Spine monotonic
    ys = [y for _, y in builder.spine_y]
    spine_monotonic = all(a < b for a, b in zip(ys, ys[1:]))

    # 6. Canvas fit
    out_of_bounds = [
        bid
        for bid, (x, y, w, h) in builder.boxes.items()
        if x < 0 or y < 0 or (x + w) > builder.page_w or (y + h) > builder.page_h
    ]

    report = {
        "xml_well_formed": True,
        "dangling_refs": dangling,
        "box_overlaps": overlaps,
        "edge_through_box": edge_hits,
        "spine_monotonic": spine_monotonic,
        "out_of_bounds": out_of_bounds,
        "node_count": len(builder.boxes),
        "edge_count": len(builder.edge_specs),
    }
    ok = (
        not dangling
        and not overlaps
        and not edge_hits
        and spine_monotonic
        and not out_of_bounds
    )
    report["all_passed"] = ok
    return report


def generate(dest: Path) -> dict[str, Any]:
    b = DrawioBuilder(PAGE_W, PAGE_H)

    # Title
    b.text_label(
        "<b>Romanian AI Initiative (RAI) — Reference Stack Pipeline &amp; Graph Engineering (G1–G6 / Sheet 02–07)</b>",
        40, 20, 860, 30, STYLE_TITLE,
    )

    # Fixed spine column (x=230, w=280) and right branch lane (x=600, w=270)
    sx, sw, nh = 230, 280, 74
    rx, rw = 600, 270

    # Gutter band labels (text-only, left of spine)
    b.text_label("G6 · Dept 07<br/>Licensing &amp; SFT", 20, 82, 185, 45, STYLE_BAND)
    b.text_label("G2 · Dept 03<br/>Data &amp; Tokenizer", 20, 202, 185, 45, STYLE_BAND)
    b.text_label("G1/G3 · Dept 02/04<br/>Train &amp; Compute", 20, 322, 185, 45, STYLE_BAND)
    b.text_label("G4 · Dept 05<br/>Independent Eval", 20, 442, 185, 45, STYLE_BAND)
    b.text_label("G5 · Dept 06<br/>Serving &amp; Security", 20, 562, 185, 45, STYLE_BAND)
    b.text_label("Release &amp; Demo", 20, 682, 185, 45, STYLE_BAND)

    # Main vertical spine nodes (strictly increasing y: 70, 190, 310, 430, 550, 670)
    n_g6 = b.node(
        "<b>G6 / 07: Provenance &amp; Consent Gate</b><br/>Public Domain / CC BY 4.0 · Collect 3-party SFT",
        sx, 70, sw, nh, STYLE_GOOD, is_spine=True,
    )
    n_g2 = b.node(
        "<b>G2 / 03: Corpus &amp; Romanian Tokenizer</b><br/>Datatrove + NFC/ș-ț + Dedup + Rust BPE",
        sx, 190, sw, nh, STYLE_GOOD, is_spine=True,
    )
    n_g1 = b.node(
        "<b>G1+G3 / 02+04: RAI-100M / TorchTitan</b><br/>RMSNorm+QK-Norm+RoPE+GQA+SwiGLU · bf16",
        sx, 310, sw, nh, STYLE_INFO, is_spine=True,
    )
    n_g4 = b.node(
        "<b>G4 / 05: Independent Eval Gate</b><br/>OpenLLM-Ro + Diacritics + Bits-per-Byte",
        sx, 430, sw, nh, STYLE_GOOD, is_spine=True,
    )
    n_g5 = b.node(
        "<b>G5 / 06: Inference &amp; Security Gate</b><br/>vLLM + Safetensors-only + CI/CSRF/PII",
        sx, 550, sw, nh, STYLE_WARN, is_spine=True,
    )
    n_demo = b.node(
        "<b>Blinded Romanian Arena &amp; Release</b><br/>Side-by-side human prefs · Zero prompt log",
        sx, 670, sw, nh, STYLE_GOOD, is_spine=True,
    )

    # Right branch lane nodes (aligned horizontally with relevant spine stages)
    b_kg = b.node(
        "<b>Romanian Knowledge Graph &amp; GraphRAG</b><br/>SQLite Property Graph · 2-hop RO evals",
        rx, 190, rw, nh, STYLE_INFO,
    )
    b_sparks = b.node(
        "<b>Dual-Spark StateGraph Fan-Out</b><br/>dgx-01 + dgx-02 (2x GB10) · Parallel Waves",
        rx, 310, rw, nh, STYLE_INFO,
    )
    b_obs = b.node(
        "<b>Observability &amp; Artifact Store</b><br/>DCGM + Prometheus + Grafana + MinIO + JSONL",
        rx, 430, rw, nh, STYLE_NODE,
    )
    b_mutate = b.node(
        "<b>Adaptive Mutator / Hill-Climber</b><br/>Keep if bpb↓ else discard · SVG Frontier",
        rx, 550, rw, nh, STYLE_INFO,
    )

    # Legend (bottom-left, clear of all edges)
    b.node(
        "<b>Legend</b><br/>Green: Built &amp; verified locally · Blue: Graph / GPU compute<br/>Amber: Open G5 roles (Inference &amp; Security) · Dashed: Optimization cycle",
        230, 810, 640, 68, STYLE_NODE,
    )

    # Spine vertical edges (adjacent)
    b.link(n_g6, n_g2, "licensed sources")
    b.link(n_g2, n_g1, "Parquet / JSONL")
    b.link(n_g1, n_g4, "safetensors")
    b.link(n_g4, n_g5, "pass gate")
    b.link(n_g5, n_demo, "OpenAI API")

    # Horizontal branch links (spine -> right lane)
    b.link(n_g2, b_kg, "entities", exit_anchor=(1.0, 0.5), entry_anchor=(0.0, 0.5))
    b.link(n_g1, b_sparks, "fan-out", exit_anchor=(1.0, 0.5), entry_anchor=(0.0, 0.5))
    b.link(b_sparks, b_obs, "telemetry", exit_anchor=(0.5, 1.0), entry_anchor=(0.5, 0.0))

    # Grounded KG -> G4 eval (routed cleanly through gutter between x=510 and x=600 at x=555)
    b.link(
        b_kg,
        n_g4,
        "2-hop QA",
        exit_anchor=(0.0, 0.8),
        entry_anchor=(1.0, 0.2),
        waypoints=[(555, 249), (555, 445)],
    )

    # G4 eval -> Mutator (routed through x=555 below y=490)
    b.link(
        n_g4,
        b_mutate,
        "val bpb",
        exit_anchor=(1.0, 0.8),
        entry_anchor=(0.0, 0.5),
        waypoints=[(555, 489), (555, 587)],
    )

    # Closed-loop optimization cycle: Mutator -> Dual-Spark Fan-Out via outer right gutter x=930
    b.link(
        b_mutate,
        b_sparks,
        "next wave",
        style=STYLE_LOOP,
        exit_anchor=(1.0, 0.5),
        entry_anchor=(1.0, 0.5),
        waypoints=[(930, 587), (930, 347)],
    )

    # Blinded Arena feedback -> G6 SFT pilot via left outer gutter x=205? No, avoid gutter text; use x=212?
    # Wait: gutter text ends at x=205, spine starts at x=230 -> route cleanly along bottom to right outer gutter x=965 -> G6!
    b.link(
        n_demo,
        n_g6,
        "human prefs",
        style=STYLE_LOOP,
        exit_anchor=(1.0, 0.5),
        entry_anchor=(1.0, 0.5),
        waypoints=[(965, 707), (965, 107)],
    )

    dest.parent.mkdir(parents=True, exist_ok=True)
    b.build_tree().write(dest, encoding="utf-8", xml_declaration=True)
    return validate_diagram(dest, b)


def main() -> int:
    dest = Path(__file__).resolve().parent / "rai_g1_g6_architecture.drawio"
    report = generate(dest)
    print(json.dumps(report, indent=2))
    if not report["all_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
