#!/usr/bin/env python3
"""NVIDIA B200 vs H100 Pretraining Compute Calculator (reference RO pretraining ladder).

Reproduces the H100 SXM baseline hours for the `150M -> 8B` reference pretraining ladder
(`flops = 6 * params * tokens`, H100 = 989 TFLOPS bf16, MFU = 0.12 at 150M / 0.40 at >=500M)
and recalculates wall-clock GPU-hours & node-hours for NVIDIA B200 (Blackwell sm_100):
  - B200 dense bf16: 2,250 TFLOPS (192 GB HBM3e @ 8 TB/s -> MFU 0.18 at 150M, 0.42 at >=500M)
  - B200 MXFP8/FP8:  4,500 TFLOPS peak (~1.7x effective speedup over B200 bf16 for >=500M)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

H100_BF16_TFLOPS = 989.0
B200_BF16_TFLOPS = 2250.0
B200_FP8_EFFECTIVE_SPEEDUP_LARGE = 1.70  # conservative TransformerEngine MXFP8 gain over bf16
B200_FP8_EFFECTIVE_SPEEDUP_SMALL = 1.15  # 150M remains mostly kernel/launch overhead bound


@dataclass(frozen=True)
class RunSpec:
    label: str
    params: int
    tokens: int
    pax_h100_hours: float


LADDER: list[RunSpec] = [
    RunSpec("150M (3B tok)", 150_000_000, 3_000_000_000, 6.3),
    RunSpec("500M (10B tok)", 500_000_000, 10_000_000_000, 21.1),
    RunSpec("1B Prototype (20B tok)", 1_000_000_000, 20_000_000_000, 84.3),
    RunSpec("3B minimum (60B tok)", 3_000_000_000, 60_000_000_000, 758.3),
    RunSpec("3B long (300B tok)", 3_000_000_000, 300_000_000_000, 3791.7),
    RunSpec("8B minimum (160B tok)", 8_000_000_000, 160_000_000_000, 5392.7),
    RunSpec("8B mid (375B tok)", 8_000_000_000, 375_000_000_000, 12639.0),
    RunSpec("8B modern (1T tok)", 8_000_000_000, 1_000_000_000_000, 33704.1),
]


def compute_row(spec: RunSpec) -> dict[str, Any]:
    flops = 6.0 * spec.params * spec.tokens
    is_small = spec.params < 500_000_000

    mfu_h100 = 0.12 if is_small else 0.40
    h100_h = flops / (mfu_h100 * H100_BF16_TFLOPS * 1e12) / 3600.0

    mfu_b200 = 0.18 if is_small else 0.42
    b200_bf16_h = flops / (mfu_b200 * B200_BF16_TFLOPS * 1e12) / 3600.0

    fp8_gain = B200_FP8_EFFECTIVE_SPEEDUP_SMALL if is_small else B200_FP8_EFFECTIVE_SPEEDUP_LARGE
    b200_fp8_h = b200_bf16_h / fp8_gain

    return {
        "label": spec.label,
        "params": spec.params,
        "tokens": spec.tokens,
        "flops": flops,
        "pax_h100_hours": spec.pax_h100_hours,
        "h100_hours": round(h100_h, 1),
        "b200_bf16_hours": round(b200_bf16_h, 1),
        "b200_fp8_hours": round(b200_fp8_h, 1),
        "node_8x_b200_bf16_hours": round(b200_bf16_h / 8.0, 2),
        "node_8x_b200_fp8_hours": round(b200_fp8_h / 8.0, 2),
        "cluster_32x_b200_fp8_days": round(b200_fp8_h / 32.0 / 24.0, 2),
    }


def compute_prototype_totals() -> list[dict[str, Any]]:
    # Scale the 500–1,000 H100-h prototype budget using the >=500M bf16 ratio (2.39x) and conservative FP8 ratio (3.5x blended)
    bf16_ratio = (B200_BF16_TFLOPS * 0.42) / (H100_BF16_TFLOPS * 0.40)  # 2.3888x
    fp8_blended_ratio = bf16_ratio * 1.50  # blended across 150M/500M/1B + evals
    out = []
    for label, h100_h in (("Prototype phase (low)", 500.0), ("Prototype phase (high)", 1000.0)):
        b200_bf16 = h100_h / bf16_ratio
        b200_fp8 = h100_h / fp8_blended_ratio
        out.append(
            {
                "label": label,
                "h100_hours": h100_h,
                "b200_bf16_hours": round(b200_bf16, 1),
                "b200_fp8_hours": round(b200_fp8, 1),
                "node_8x_b200_bf16_days": round(b200_bf16 / 8.0 / 24.0, 2),
                "node_8x_b200_fp8_days": round(b200_fp8 / 8.0 / 24.0, 2),
            }
        )
    return out


def format_markdown() -> str:
    rows = [compute_row(s) for s in LADDER]
    totals = compute_prototype_totals()
    lines = [
        "| Run (Reference RO Ladder) | H100-h (`bf16`) | B200-h (`bf16`) | B200-h (`FP8`) | 1× `8×B200` (`bf16`) | 1× `8×B200` (`FP8`) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        w_bf16 = f"{r['node_8x_b200_bf16_hours']:.1f}h" if r["node_8x_b200_bf16_hours"] < 48 else f"{r['node_8x_b200_bf16_hours']/24:.1f}d"
        w_fp8 = f"{r['node_8x_b200_fp8_hours']:.1f}h" if r["node_8x_b200_fp8_hours"] < 48 else f"{r['node_8x_b200_fp8_hours']/24:.1f}d"
        lines.append(
            f"| {r['label']} | {r['h100_hours']:,.1f} | **{r['b200_bf16_hours']:,.1f}** | **{r['b200_fp8_hours']:,.1f}** | {w_bf16} | {w_fp8} |"
        )
    for t in totals:
        lines.append(
            f"| **{t['label']}** | {t['h100_hours']:,.0f} | **{t['b200_bf16_hours']:,.1f}** | **{t['b200_fp8_hours']:,.1f}** | {t['node_8x_b200_bf16_days']:.2f}d | {t['node_8x_b200_fp8_days']:.2f}d |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_markdown())
    print("\nJSON_SUMMARY:")
    print(json.dumps({"ladder": [compute_row(s) for s in LADDER], "prototype_totals": compute_prototype_totals()}, indent=2))
