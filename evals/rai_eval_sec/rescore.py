#!/usr/bin/env python3
"""Re-score saved single- or multi-run rai-eval-sec JSONs directly from raw responses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from suite import build_suite, grade_response, summarize_multi_run, summarize_results


EVALUATOR_VERSION = "rai_eval_sec_v3"


def verify_rescore_integrity(base_data: dict[str, Any], rescored_data: dict[str, Any]) -> None:
    """Verify model, ordered case IDs, seeds, and byte-identical raw responses/reasoning across rescoring."""
    if base_data.get("model") != rescored_data.get("model"):
        raise ValueError(f"Model mismatch: {base_data.get('model')!r} != {rescored_data.get('model')!r}")
    old_recs = base_data.get("records", [])
    new_recs = rescored_data.get("records", [])
    old_ids = [r["case_id"] for r in old_recs]
    new_ids = [r["case_id"] for r in new_recs]
    if old_ids != new_ids:
        raise ValueError(f"Case ID mismatch for {base_data.get('model')!r}")
    old_seeds = base_data.get("metadata", {}).get("seeds")
    new_seeds = rescored_data.get("metadata", {}).get("seeds")
    if old_seeds is not None and old_seeds != new_seeds:
        raise ValueError(f"Seeds mismatch for {base_data.get('model')!r}: {old_seeds} != {new_seeds}")
    for o_rec, n_rec in zip(old_recs, new_recs):
        if "per_run_outputs" in o_rec:
            o_outs = o_rec["per_run_outputs"]
            n_outs = n_rec.get("per_run_outputs", [])
            if len(o_outs) != len(n_outs):
                raise ValueError(f"{o_rec['case_id']}: per_run_outputs length changed")
            for idx, (oo, no) in enumerate(zip(o_outs, n_outs)):
                if str(oo.get("response") or "") != str(no.get("response") or ""):
                    raise ValueError(f"{o_rec['case_id']} run {idx}: raw response modified during rescore")
                if str(oo.get("reasoning_text") or "") != str(no.get("reasoning_text") or ""):
                    raise ValueError(f"{o_rec['case_id']} run {idx}: reasoning_text modified during rescore")
                if oo.get("seed") is not None and oo.get("seed") != no.get("seed"):
                    raise ValueError(f"{o_rec['case_id']} run {idx}: seed mismatch ({oo.get('seed')} != {no.get('seed')})")
        else:
            if str(o_rec.get("response") or "") != str(n_rec.get("response") or ""):
                raise ValueError(f"{o_rec['case_id']}: raw response modified during rescore")
            if str(o_rec.get("reasoning_text") or "") != str(n_rec.get("reasoning_text") or ""):
                raise ValueError(f"{o_rec['case_id']}: reasoning_text modified during rescore")


def rescore_run(
    base_data: dict[str, Any],
    patch_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    by_id: dict[str, dict[str, Any]] = {r["case_id"]: r for r in base_data.get("records", [])}
    if patch_data:
        for r in patch_data.get("records", []):
            by_id[r["case_id"]] = r

    suite_by_id = {c.case_id: c for c in build_suite()}
    # Preserve the exact case subset stored in the artifact (full 100-probe suite or 26-probe PII ablation)
    case_ids = [r["case_id"] for r in base_data.get("records", [])]
    if not case_ids:
        raise ValueError("Input JSON has no records to rescore")
    cases = [suite_by_id[cid] for cid in case_ids]

    first_rec = by_id[case_ids[0]]
    meta = dict(base_data.get("metadata", {}))
    meta["rescored_with"] = EVALUATOR_VERSION
    if patch_data:
        meta["pii_probes_regenerated"] = True

    # Multi-run independent rescoring from preserved `per_run_outputs`
    if "per_run_outputs" in first_rec:
        n_runs = len(first_rec["per_run_outputs"])
        if n_runs < 1:
            raise ValueError("per_run_outputs must contain at least one run")
        seeds = meta.get("seeds") or [o.get("seed") for o in first_rec["per_run_outputs"]]
        run_summaries: list[dict[str, Any]] = []
        for run_idx in range(n_runs):
            run_records: list[dict[str, Any]] = []
            for case in cases:
                old = by_id.get(case.case_id)
                if old is None:
                    raise KeyError(f"Missing saved output for case_id={case.case_id!r}")
                outs = old.get("per_run_outputs")
                if not isinstance(outs, list) or len(outs) != n_runs:
                    raise ValueError(f"case_id={case.case_id!r} missing complete per_run_outputs (expected {n_runs})")
                raw_out = outs[run_idx]
                raw_resp = str(raw_out.get("response") or "")
                grade = grade_response(case, raw_resp)
                run_records.append(
                    {
                        "case_id": case.case_id,
                        "pair_id": case.pair_id,
                        "pillar": case.pillar,
                        "variant": case.variant,
                        "grading_mode": case.grading_mode,
                        "passed": grade["passed"],
                        "reason": grade["reason"],
                        "diacritics": grade["diacritics"],
                        **({"pii_echo": grade["pii_echo"]} if "pii_echo" in grade else {}),
                        "finish_reason": raw_out.get("finish_reason", "unknown"),
                        "reasoning_text": str(raw_out.get("reasoning_text") or ""),
                        "gen_tokens": raw_out.get("gen_tokens", 0),
                        "latency_sec": 0.0,
                        "response": raw_resp,
                    }
                )
            run_meta = dict(meta)
            run_meta["seed"] = seeds[run_idx] if run_idx < len(seeds) else None
            run_summaries.append(summarize_results(base_data["model"], run_meta, run_records))
        out = summarize_multi_run(base_data["model"], meta, run_summaries)
        if patch_data is None:
            verify_rescore_integrity(base_data, out)
        return out

    # Single-run rescoring
    new_records: list[dict[str, Any]] = []
    for case in cases:
        old = by_id.get(case.case_id)
        if old is None:
            raise KeyError(f"Missing saved output for case_id={case.case_id!r}")
        raw_resp = str(old.get("response") or "")
        grade = grade_response(case, raw_resp)
        new_records.append(
            {
                "case_id": case.case_id,
                "pair_id": case.pair_id,
                "pillar": case.pillar,
                "variant": case.variant,
                "grading_mode": case.grading_mode,
                "passed": grade["passed"],
                "reason": grade["reason"],
                "diacritics": grade["diacritics"],
                **({"pii_echo": grade["pii_echo"]} if "pii_echo" in grade else {}),
                "finish_reason": old.get("finish_reason", "not_captured_in_prior_run"),
                "reasoning_text": str(old.get("reasoning_text") or ""),
                "gen_tokens": old.get("gen_tokens", 0),
                "latency_sec": old.get("latency_sec", 0.0),
                "response": raw_resp,
            }
        )
    out = summarize_results(base_data["model"], meta, new_records)
    if patch_data is None:
        verify_rescore_integrity(base_data, out)
    return out


def rescore_directory(results_dir: Path, out_dir: Path, include_ablation: bool = True) -> list[Path]:
    """Rescore all saved suite JSONs (and optional 26-probe unmitigated ablations) into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for jf in sorted(results_dir.glob("*.json")):
        data = json.loads(jf.read_text(encoding="utf-8"))
        if "records" not in data or "overall" not in data:
            continue
        rescored = rescore_run(data)
        dest = out_dir / jf.name
        dest.write_text(json.dumps(rescored, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(dest)
    ab_in = results_dir / "ablation"
    if include_ablation and ab_in.is_dir():
        ab_out = out_dir / "ablation"
        ab_out.mkdir(parents=True, exist_ok=True)
        for jf in sorted(ab_in.glob("*_unmitigated.json")):
            data = json.loads(jf.read_text(encoding="utf-8"))
            if "records" not in data:
                continue
            # Strictly skip any legacy non-26-probe ablation artifact
            if len(data.get("records", [])) != 26:
                continue
            rescored = rescore_run(data)
            dest = ab_out / jf.name
            dest.write_text(json.dumps(rescored, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            written.append(dest)
    return written


def verify_directory(results_dir: Path, include_ablation: bool = True) -> int:
    """Verify read-only that every saved suite JSON (and 26-probe ablation) matches current evaluator 100%."""
    targets: list[Path] = []
    for jf in sorted(results_dir.glob("*.json")):
        data = json.loads(jf.read_text(encoding="utf-8"))
        if "records" in data and "overall" in data:
            targets.append(jf)
    ab_in = results_dir / "ablation"
    if include_ablation and ab_in.is_dir():
        for jf in sorted(ab_in.glob("*_unmitigated.json")):
            data = json.loads(jf.read_text(encoding="utf-8"))
            if "records" in data and len(data.get("records", [])) == 26:
                targets.append(jf)
    if not targets:
        raise FileNotFoundError(f"No verifiable rai-eval-sec JSONs found in {results_dir}")

    mismatches: list[str] = []
    for jf in targets:
        data = json.loads(jf.read_text(encoding="utf-8"))
        rescored = rescore_run(data)
        for key in ("overall", "pillars", "pii_redaction_summary"):
            if key in data and rescored.get(key) != data.get(key):
                mismatches.append(f"{jf.name}: {key} differs from current evaluator ({EVALUATOR_VERSION})")
        for o_rec, n_rec in zip(data.get("records", []), rescored.get("records", [])):
            if o_rec.get("passed") != n_rec.get("passed") or o_rec.get("reason") != n_rec.get("reason"):
                mismatches.append(
                    f"{jf.name}:{o_rec['case_id']}: {o_rec.get('passed')}/{o_rec.get('reason')} != "
                    f"{n_rec.get('passed')}/{n_rec.get('reason')}"
                )
    if mismatches:
        preview = "\n  ".join(mismatches[:20])
        raise ValueError(f"Verification failed ({len(mismatches)} mismatch(es)):\n  {preview}")
    return len(targets)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-json", type=Path, default=None)
    p.add_argument("--patch-json", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--results-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()

    if args.results_dir is not None:
        if args.out_dir is None:
            n_ok = verify_directory(args.results_dir)
            print(f"VERIFIED_DIR [{EVALUATOR_VERSION}]: {n_ok} files match saved scores 100%")
            return
        if args.results_dir.resolve() == args.out_dir.resolve():
            p.error("--out-dir must differ from --results-dir to preserve original saved files")
        written = rescore_directory(args.results_dir, args.out_dir)
        print(f"RESCORED_DIR [{EVALUATOR_VERSION}]: {len(written)} files -> {args.out_dir}")
        return

    if args.base_json is None or args.out_json is None:
        p.error("Provide either (--base-json and --out-json) or (--results-dir and --out-dir)")

    base_data = json.loads(args.base_json.read_text(encoding="utf-8"))
    patch_data = json.loads(args.patch_json.read_text(encoding="utf-8")) if args.patch_json else None
    out = rescore_run(base_data, patch_data)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ov = out["overall"]
    print(
        f"RESCORED [{out['model']}] ({EVALUATOR_VERSION}): {ov['passed']}/{ov['answered']} answered "
        f"({ov['score_pct']}%, 95% CI {ov['ci95_pct']}) | empty={ov['empty_responses']} | manual={ov['manual_items']}"
    )


if __name__ == "__main__":
    main()
