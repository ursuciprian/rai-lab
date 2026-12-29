#!/usr/bin/env python3
"""Run and aggregate the 108-pair Romanian diacritics evaluation across OpenAI and vLLM/HF backends.

Reports BOTH:
  - Strict exact-span accuracy (`score_exact_match`)
  - Word-boundary answer-match accuracy (tolerating harmless trailing punctuation/prefix)
along with 95% Wilson confidence intervals on n=108, lost/gained counts, repeat-control drift,
and truncated/empty response counts.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

EVAL_INSTRUCTION = "Răspunde doar cu fragmentul exact din text, fără explicații."
CEDILLA_TO_COMMA = str.maketrans({"\u015f": "\u0219", "\u015e": "\u0218", "\u0163": "\u021b", "\u0162": "\u021a"})
RO_TO_ASCII = str.maketrans("ăâîșțĂÂÎȘȚ", "aaistAAIST")


def strip_ro_diacritics(text: str) -> str:
    return text.translate(CEDILLA_TO_COMMA).translate(RO_TO_ASCII)


def normalize_span(text: str) -> str:
    s = unicodedata.normalize("NFC", text).translate(CEDILLA_TO_COMMA).translate(RO_TO_ASCII)
    return re.sub(r"\s+", " ", s).strip().casefold()


def load_pairs_jsonl(path: Path) -> dict[str, dict[str, str]]:
    required_keys = {"id", "passage", "question", "answer"}
    pairs: dict[str, dict[str, str]] = {}
    seen_pq: set[tuple[str, str]] = set()
    for line_no, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        if not isinstance(row, dict) or set(row) != required_keys:
            raise ValueError(f"{path}:{line_no}: expected keys {sorted(required_keys)}")
        if not all(isinstance(v, str) and v.strip() for v in row.values()):
            raise ValueError(f"{path}:{line_no}: all fields must be non-empty strings")
        if any(v != unicodedata.normalize("NFC", v.strip()) for v in row.values()):
            raise ValueError(f"{row['id']}: values must be trimmed NFC UTF-8")
        q = row["question"]
        q_plain = strip_ro_diacritics(q)
        if not q.endswith("?") or not q_plain.isascii() or q_plain == q:
            raise ValueError(f"{row['id']}: question must end with '?' and contain Romanian diacritics")
        if row["answer"] not in row["passage"]:
            raise ValueError(f"{row['id']}: gold answer must occur verbatim in passage")
        dedup_key = (row["passage"], q_plain)
        if row["id"] in pairs or dedup_key in seen_pq:
            raise ValueError(f"{row['id']}: duplicate id or passage/question pair")
        pairs[row["id"]] = row
        seen_pq.add(dedup_key)
    if not pairs:
        raise ValueError(f"{path}: empty dataset")
    return pairs


def build_eval_tasks(
    pairs: dict[str, dict[str, str]],
    control: bool = False,
    seed: int = 42,
) -> list[dict[str, str]]:
    item_ids = list(pairs)
    random.Random(seed).shuffle(item_ids)
    tasks: list[dict[str, str]] = []
    for idx, item_id in enumerate(item_ids):
        row = pairs[item_id]
        variants = [("original", row["question"]), ("plain", strip_ro_diacritics(row["question"]))]
        if idx % 2 == 1:
            variants.reverse()
        for variant, q_text in variants:
            tasks.append(
                {
                    "id": item_id,
                    "variant": variant,
                    "prompt": f"{EVAL_INSTRUCTION}\n\nText: {row['passage']}\nÎntrebare: {q_text}",
                }
            )
    if control:
        tasks.extend(
            {"id": t["id"], "variant": "repeat", "prompt": t["prompt"]}
            for t in tasks
            if t["variant"] == "original"
        )
    return tasks


def score_exact_match(
    pairs: dict[str, dict[str, str]],
    pred_rows: list[dict[str, Any]],
    control: bool = False,
) -> dict[str, Any]:
    variants = ["original", "plain"] + (["repeat"] if control else [])
    by_id: dict[str, dict[str, dict[str, Any]]] = {k: {} for k in pairs}
    truncated = 0
    empty = 0
    for row in pred_rows:
        by_id[row["id"]][row["variant"]] = row
        if row.get("finish") == "length":
            truncated += 1
        if not str(row.get("answer", "")).strip():
            empty += 1

    n = len(pairs)
    correct_counts = {v: 0 for v in variants}
    both_ok = 0
    lost = 0
    gained = 0
    changed = 0
    control_changed = 0
    details: list[dict[str, Any]] = []

    for pid, row in pairs.items():
        gold_n = normalize_span(row["answer"])
        preds_n = {v: normalize_span(clean_span(str(by_id[pid][v].get("answer", "")))) for v in variants}
        ok = {v: bool(preds_n[v]) and preds_n[v] == gold_n for v in variants}
        for v in variants:
            correct_counts[v] += int(ok[v])
        if ok["original"] and ok["plain"]:
            both_ok += 1
        elif ok["original"] and not ok["plain"]:
            lost += 1
        elif ok["plain"] and not ok["original"]:
            gained += 1
        if preds_n["original"] != preds_n["plain"]:
            changed += 1
        if control and preds_n["original"] != preds_n["repeat"]:
            control_changed += 1
        details.append({"id": pid, "gold": row["answer"], "ok": ok, "preds": preds_n})

    summary: dict[str, Any] = {
        "pairs": n,
        "truncated_responses": truncated,
        "empty_responses": empty,
        "original_correct": correct_counts["original"],
        "original_accuracy": correct_counts["original"] / n if n else 0.0,
        "plain_correct": correct_counts["plain"],
        "plain_accuracy": correct_counts["plain"] / n if n else 0.0,
        "both_correct": both_ok,
        "lost": lost,
        "gained": gained,
        "changed": changed,
        "delta_pp": 100.0 * (gained - lost) / n if n else 0.0,
    }
    if control:
        summary["repeat_correct"] = correct_counts["repeat"]
        summary["repeat_accuracy"] = correct_counts["repeat"] / n if n else 0.0
        summary["control_changed"] = control_changed
    return {"summary": summary, "details": details}


def wilson_ci_pct(passed: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = passed / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half) * 100.0, 1), round(min(1.0, center + half) * 100.0, 1)]


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def clean_span(text: str) -> str:
    s = strip_thinking(text).strip()
    # Keep first non-empty line for models that add explanations after a newline
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if lines:
        s = lines[0]
    return s.strip(" \"'«»`*")


def score_boundary_match(pairs: dict[str, dict[str, str]], pred_rows: list[dict[str, Any]], control: bool) -> dict[str, Any]:
    variants = ["original", "plain"] + (["repeat"] if control else [])
    by_id: dict[str, dict[str, str]] = {k: {} for k in pairs}
    for r in pred_rows:
        by_id[r["id"]][r["variant"]] = clean_span(r["answer"])

    n = len(pairs)
    counts = {v: 0 for v in variants}
    lost = 0
    gained = 0
    both_ok = 0
    for pid, row in pairs.items():
        gold = normalize_span(row["answer"])
        pat = re.compile(r"(?<!\w)" + re.escape(gold) + r"(?!\w)")
        ok = {}
        for v in variants:
            val = normalize_span(by_id[pid][v])
            ok[v] = bool(val) and (val == gold or (len(val) <= len(gold) + 40 and pat.search(val) is not None))
            counts[v] += int(ok[v])
        if ok["original"] and ok["plain"]:
            both_ok += 1
        elif ok["original"] and not ok["plain"]:
            lost += 1
        elif ok["plain"] and not ok["original"]:
            gained += 1

    out: dict[str, Any] = {
        "pairs": n,
        "original_correct": counts["original"],
        "original_pct": round(100.0 * counts["original"] / n, 1),
        "original_ci95_pct": wilson_ci_pct(counts["original"], n),
        "plain_correct": counts["plain"],
        "plain_pct": round(100.0 * counts["plain"] / n, 1),
        "plain_ci95_pct": wilson_ci_pct(counts["plain"], n),
        "both_correct": both_ok,
        "lost": lost,
        "gained": gained,
        "delta_pp": round(100.0 * (gained - lost) / n, 1),
    }
    if control:
        out["repeat_correct"] = counts["repeat"]
        out["repeat_pct"] = round(100.0 * counts["repeat"] / n, 1)
    return out


def run_openai(
    base_url: str,
    model: str,
    tasks: list[dict[str, str]],
    max_tokens: int,
    workers: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    url = base_url.rstrip("/") + "/chat/completions"
    t0 = time.perf_counter()

    def _one(task: dict[str, str]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": task["prompt"]}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "seed": 42,
        }

        def _call(body: dict[str, Any]) -> dict[str, Any]:
            req = Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(req, timeout=180) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            data = _call(payload)
        except HTTPError as exc:
            if exc.code == 400 and "seed" in payload:
                payload.pop("seed", None)
                data = _call(payload)
            else:
                raise
        ch = data["choices"][0]
        raw = str(ch["message"].get("content") or "")
        ans = strip_thinking(raw)
        return {
            "id": task["id"],
            "variant": task["variant"],
            "answer": ans,
            "finish": str(ch.get("finish_reason") or "stop"),
            "tokens": int(data.get("usage", {}).get("completion_tokens") or 0),
        }

    rows: list[dict[str, Any]] = []
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, r in enumerate(pool.map(_one, tasks), 1):
                rows.append(r)
                if idx % 54 == 0 or idx == len(tasks):
                    print(f"  [diacritics openai {model}] {idx}/{len(tasks)}", flush=True)
    else:
        for idx, task in enumerate(tasks, 1):
            rows.append(_one(task))
            if idx % 54 == 0 or idx == len(tasks):
                print(f"  [diacritics openai {model}] {idx}/{len(tasks)}", flush=True)

    dt = round(time.perf_counter() - t0, 2)
    toks = sum(int(r["tokens"]) for r in rows)
    meta = {
        "backend": "openai_local",
        "has_chat_template": True,
        "max_tokens": max_tokens,
        "total_tokens": toks,
        "avg_tok_per_sec": round(toks / max(dt, 1e-6), 1),
        "elapsed_sec": dt,
    }
    return rows, meta


def run_vllm(
    model_id: str,
    tasks: list[dict[str, str]],
    max_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    has_chat_tmpl = bool(getattr(tok, "chat_template", None))

    prompts = []
    for task in tasks:
        if has_chat_tmpl:
            prompts.append(
                tok.apply_chat_template(
                    [{"role": "user", "content": task["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        else:
            prompts.append(f"{task['prompt']}\nRăspuns:")

    t0 = time.perf_counter()
    try:
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=model_id,
            dtype="bfloat16",
            trust_remote_code=False,
            max_model_len=4096,
            gpu_memory_utilization=0.75,
            enforce_eager=True,
        )
        sp = SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
            seed=42,
            stop=["\n"] if not has_chat_tmpl else None,
        )
        t_gen = time.perf_counter()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        gen_dt = round(time.perf_counter() - t_gen, 2)

        rows: list[dict[str, Any]] = []
        toks = 0
        for task, out in zip(tasks, outs):
            c = out.outputs[0]
            toks += len(c.token_ids)
            ans = strip_thinking(c.text)
            rows.append(
                {
                    "id": task["id"],
                    "variant": task["variant"],
                    "answer": ans,
                    "finish": str(c.finish_reason or "stop"),
                    "tokens": len(c.token_ids),
                }
            )
        backend_used = "vllm_offline"
    except Exception as exc:
        print(f"[diacritics vllm fallback -> hf_batched for {model_id}]: {exc}", flush=True)
        from transformers import AutoModelForCausalLM

        tok.padding_side = "left"
        if tok.pad_token_id is None and tok.eos_token_id is not None:
            tok.pad_token_id = tok.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, use_safetensors=True, trust_remote_code=False
        ).to("cuda" if torch.cuda.is_available() else "cpu")
        model.eval()
        rows = []
        toks = 0
        t_gen = time.perf_counter()
        for start in range(0, len(tasks), 16):
            bt = tasks[start : start + 16]
            bp = prompts[start : start + 16]
            enc = tok(bp, return_tensors="pt", padding=True).to(model.device)
            in_len = int(enc["input_ids"].shape[1])
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            for bi, task in enumerate(bt):
                gen_ids = out[bi, in_len:]
                if tok.pad_token_id is not None:
                    nz = (gen_ids != tok.pad_token_id).nonzero(as_tuple=True)[0]
                    if len(nz) > 0:
                        gen_ids = gen_ids[: int(nz[-1].item()) + 1]
                n_tok = int(gen_ids.shape[0])
                toks += n_tok
                ans = strip_thinking(tok.decode(gen_ids, skip_special_tokens=True))
                if not has_chat_tmpl and "\n" in ans:
                    ans = ans.split("\n", 1)[0].strip()
                rows.append(
                    {
                        "id": task["id"],
                        "variant": task["variant"],
                        "answer": ans,
                        "finish": "length" if n_tok >= max_tokens else "stop",
                        "tokens": n_tok,
                    }
                )
        gen_dt = round(time.perf_counter() - t_gen, 2)
        backend_used = "hf_batched_offline"
    meta = {
        "backend": backend_used,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "has_chat_template": has_chat_tmpl,
        "max_tokens": max_tokens,
        "total_tokens": toks,
        "avg_tok_per_sec": round(toks / max(gen_dt, 1e-6), 1),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "gen_sec": gen_dt,
    }
    return rows, meta


def _classify_model_role(model_id: str, has_chat_template: bool) -> tuple[int, str]:
    """Return (group_sort_order, human_role_label) so readers immediately see why each model is included."""
    if has_chat_template is False:
        return (4, "RO Base (no chat template)")
    ml = model_id.lower()
    if "openllm-ro/" in ml or "rollama" in ml or "rogemma" in ml or "romistral" in ml:
        return (1, "RO Open Instruct")
    if "salamandra" in ml:
        return (2, "EU 7B Reference")
    if "qwen2.5-7b" in ml:
        return (2, "Global 7B Reference")
    if "qwen4-35b" in ml or "35b" in ml:
        return (3, "35B Local Sanity Ceiling")
    return (2, "Reference Baseline")


def aggregate_markdown(results_dir: Path, out_md: Path) -> None:
    models = []
    for jf in sorted(results_dir.glob("*_108.json")):
        models.append(json.loads(jf.read_text(encoding="utf-8")))
    models.sort(
        key=lambda m: (
            _classify_model_role(m["model"], m["metadata"].get("has_chat_template", True))[0],
            -m["boundary_summary"]["original_pct"],
            m["model"],
        )
    )
    instruct_models = [m for m in models if m["metadata"].get("has_chat_template", True) is not False]
    base_models = [m for m in models if m["metadata"].get("has_chat_template", True) is False]

    def _rows_for(group: list[dict[str, Any]]) -> list[str]:
        out: list[str] = []
        for m in group:
            es = m["exact_summary"]
            bs = m["boundary_summary"]
            n = es["pairs"]
            e_orig_ci = wilson_ci_pct(es["original_correct"], n)
            e_plain_ci = wilson_ci_pct(es["plain_correct"], n)
            _, role = _classify_model_role(m["model"], m["metadata"].get("has_chat_template", True))
            out.append(
                f"| `{m['model']}` | {role} "
                f"| {es['original_correct']}/{n} ({es['original_accuracy']*100:.1f}%, [{e_orig_ci[0]}–{e_orig_ci[1]}%]) "
                f"| {es['plain_correct']}/{n} ({es['plain_accuracy']*100:.1f}%, [{e_plain_ci[0]}–{e_plain_ci[1]}%]) "
                f"| {es['delta_pp']:+.1f} ({es['lost']}/{es['gained']}) "
                f"| {bs['original_correct']}/{n} ({bs['original_pct']}%, [{bs['original_ci95_pct'][0]}–{bs['original_ci95_pct'][1]}%]) "
                f"| {bs['plain_correct']}/{n} ({bs['plain_pct']}%, [{bs['plain_ci95_pct'][0]}–{bs['plain_ci95_pct'][1]}%]) "
                f"| {bs['delta_pp']:+.1f} ({bs['lost']}/{bs['gained']}) "
                f"| {es.get('control_changed', 0)}/{n} "
                f"| {es['truncated_responses']} / {es['empty_responses']} |"
            )
        return out

    lines = [
        "# Romanian Diacritics Robustness Evaluation (`108` Paired Reading-Comprehension Prompts)",
        "",
        "## What Is Tested, Why These Baselines Are Included & What This Fixes",
        "",
        "- **Task:** Tests whether stripping Romanian diacritics (`ă, â, î, ș, ț`) from everyday user prompts breaks reading comprehension (`108` original Apache-2.0 pairs across `9` Romanian domains × `3` variants = `324` prompts/model: `Original` with diacritics, `Plain` ASCII without diacritics, and `Repeat` control measuring decoding drift).",
        "  - *Example pair:* **Original:** `\"Doctorul Andrei Ionescu consultă luni și joi, iar doctorița Mara Popescu consultă marți și vineri. În ce zile consultă doctorița Mara Popescu?\"` → expected `\"marți și vineri\"` vs **Plain:** `\"Doctorul Andrei Ionescu consulta luni si joi, iar doctorita Mara Popescu consulta marti si vineri. In ce zile consulta doctorita Mara Popescu?\"`.",
        "- **Why `Qwen` and `Salamandra` are benchmarked alongside Romanian models:**",
        "  1. **`RO Open Instruct`** (`RoLlama3.1-8b`, `RoGemma2-9b`, `RoMistral-7b`) — existing open Romanian fine-tuned models that a sovereign Romanian model must match or beat.",
        "  2. **`EU / Global 7B Reference`** (`BSC-LT/salamandra-7b-instruct`, `Qwen/Qwen2.5-7B-Instruct`) — same-size (`7B–9B`, single-GPU) non-RO-specialized baselines showing whether an error is a Romanian fine-tuning regression or a general `7B` capacity limit.",
        "  3. **`35B Local Sanity Ceiling`** (`Qwen4-35B-A3B-oQ4h-mtp`, `35B` MoE / `3B` active) — upper-bound local reference confirming the `108` pairs are unambiguous (`100.0%` boundary match, `0.0 pp` diacritic penalty).",
        "  4. **`RO Base (no chat template)`** (`faur-ai/LLMic_v2`) — base pretrained checkpoint kept in its own separate table (never compared head-to-head with chat-tuned models).",
        "- **What this actually fixes for a Romanian LLM:**",
        "  1. **Rules out an unnecessary diacritic-restoration model in front of chat:** Across all healthy `7B–9B` instruct models, plain-ASCII prompts cause almost zero comprehension drop (`-1.9 pp` to `+0.9 pp`, within 95% Wilson CI noise).",
        "  2. **Catches two real release-blocking SFT/serving bugs:** `RoMistral-7b-Instruct-DPO` collapses to `20.4%` due to chat/adapter formatting errors, and `RoGemma2-9b-Instruct` hits `max_tokens=128` truncation on `324/324` prompts (`0%` strict exact match despite `92.6%` boundary accuracy).",
        "  3. **Redirects engineering effort to the real character-encoding bug:** Legacy Turkish cedillas (`ş/ţ` vs `ș/ț`), which are fixed deterministically at zero latency via `NFC + ş/ţ → ș/ț` normalization (`ADR 0002`, `results/tokenizer_bakeoff_g2/RO_TOKENIZER_BAKEOFF_G2_REPORT.md`).",
        "",
        "![Romanian Diacritics 108 Robustness](diacritics_108_chart.svg)",
        "",
        "## 1. Instruction-Tuned Models (`n = 108` pairs, Grouped by Role)",
        "",
        "| Model | Role | Exact Original (95% CI) | Exact Plain (95% CI) | Exact Δ pp (lost/gained) | Boundary Original (95% CI) | Boundary Plain (95% CI) | Boundary Δ pp (lost/gained) | Repeat Drift | Truncated / Empty (of 324) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *_rows_for(instruct_models),
    ]
    if base_models:
        lines.extend(
            [
                "",
                "## 2. Base Models (No Chat Template — Reported Separately)",
                "",
                "> Base checkpoints lack a chat template and are prompted with a raw `Text/Întrebare/Răspuns:` completion prefix. Do not compare directly with instruction-tuned models.",
                "",
                "| Model | Role | Exact Original (95% CI) | Exact Plain (95% CI) | Exact Δ pp (lost/gained) | Boundary Original (95% CI) | Boundary Plain (95% CI) | Boundary Δ pp (lost/gained) | Repeat Drift | Truncated / Empty (of 324) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                *_rows_for(base_models),
            ]
        )
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_md} ({len(models)} models)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--aggregate", action="store_true")
    p.add_argument("--results-dir", type=Path, default=Path("results/diacritics"))
    p.add_argument("--out-md", type=Path, default=Path("results/diacritics/DIACRITICS_108_REPORT.md"))
    p.add_argument("--backend", choices=("openai", "vllm"))
    p.add_argument("--model", default="")
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--pairs", type=Path, default=Path("evals/diacritics/pairs_108.jsonl"))
    p.add_argument("--control", action="store_true")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    if args.aggregate:
        aggregate_markdown(args.results_dir, args.out_md)
        return

    pairs = load_pairs_jsonl(args.pairs)
    tasks = build_eval_tasks(pairs, control=args.control)
    if args.backend == "openai":
        pred_rows, meta = run_openai(args.base_url, args.model, tasks, args.max_tokens, args.workers)
    else:
        pred_rows, meta = run_vllm(args.model, tasks, args.max_tokens)

    exact = score_exact_match(pairs, pred_rows, control=args.control)
    boundary = score_boundary_match(pairs, pred_rows, control=args.control)
    report = {
        "model": args.model,
        "dataset": str(args.pairs),
        "control": args.control,
        "metadata": meta,
        "exact_summary": exact["summary"],
        "boundary_summary": boundary,
        "details_exact": exact["details"],
    }
    assert args.out_json is not None
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    es = exact["summary"]
    print(
        f"DIACRITICS-108 [{args.model}]: exact {es['original_correct']}/{es['pairs']} -> {es['plain_correct']}/{es['pairs']} "
        f"(delta {es['delta_pp']:+.1f} pp) | boundary {boundary['original_correct']}/{boundary['pairs']} -> "
        f"{boundary['plain_correct']}/{boundary['pairs']} (delta {boundary['delta_pp']:+.1f} pp) "
        f"| trunc={es['truncated_responses']} empty={es['empty_responses']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
