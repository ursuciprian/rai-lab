#!/usr/bin/env python3
"""Closed-loop Dual-Spark Execution Graph (parallel fan-out across dgx-01 + dgx-02).

Graph topology:
  prepare_cluster -> propose_wave -> dispatch_parallel (dgx-01 + dgx-02) -> evaluate_wave
                         ^                                                       |
                         |                  continue (improve/mutate)            v
                         +--------------------[ conditional router ]-------------+
                                                                                 | stop
                                                                                 v
                                                                          finalize_report

Runs adaptive mutations informed by live overfitting gap (`final_val - best_val`) and
tokenizer-agnostic `val_nats_per_byte`, writing durable checkpoints, ledger, and SVG graph.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from pipeline.graph_runner import TrialRecord, render_optimization_svg
from pipeline.state_graph import END, StateGraph, parallel_fan_out

BLUEPRINT_DIR = Path(os.environ.get("RAI_BLUEPRINT_DIR", str(Path(__file__).resolve().parents[1])))
GRAI_REPO = Path(os.environ.get("RAI_WORK_REPO", str(BLUEPRINT_DIR.parent / "grai")))
IMAGE = "ghcr.io/ursuciprian/spark-vllm-b12x:1x-v2.5.0"
WORKERS = ("dgx-01", "dgx-02")


def _ssh(host: str, cmd: str, timeout: int = 300) -> str:
    res = subprocess.run(
        ["ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", host, cmd],
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return res.stdout


def _sync_code_to_spark(host: str) -> None:
    _ssh(
        host,
        f'docker run --rm -v /tmp:/hosttmp --entrypoint sh {IMAGE} -c "rm -rf /hosttmp/rai-graph" '
        "&& mkdir -p /tmp/rai-graph",
    )
    # Archive corpus (Issue #1) and training (Issue #2) cleanly onto the Spark
    for branch, subdir in (("feat/reproducible-ro-corpus", "corpus/"), ("feat/tiny-ro-train-loop", "training/")):
        p_arch = subprocess.Popen(
            ["git", "-C", str(GRAI_REPO), "archive", branch, subdir],
            stdout=subprocess.PIPE,
        )
        assert p_arch.stdout is not None
        subprocess.run(
            ["ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", host, "tar -C /tmp/rai-graph -xf -"],
            stdin=p_arch.stdout,
            check=True,
        )
        p_arch.wait()
        if p_arch.returncode != 0:
            raise RuntimeError(f"git archive failed for {branch}:{subdir}")

    # Build verified 10-work Romanian corpus once on each Spark
    _ssh(
        host,
        f"docker run --rm -v /tmp/rai-graph:/w -w /w --entrypoint python3 {IMAGE} "
        "corpus/build_sample.py --out data/raw/creanga_wikisource.jsonl --manifest data/raw/manifest.json",
    )


def _run_trial_on_spark(host: str, trial_spec: dict[str, Any]) -> dict[str, Any]:
    label = trial_spec["label"]
    p = trial_spec["params"]
    t0 = time.perf_counter()
    cmd = (
        f"docker run --rm --gpus all -v /tmp/rai-graph:/w -w /w --entrypoint python3 {IMAGE} "
        f"training/tiny_lm.py train "
        f"--data data/raw/creanga_wikisource.jsonl "
        f"--out checkpoints/{label} "
        f"--tokenizer {p['tokenizer']} --vocab-size {p['vocab_size']} "
        f"--n-layer {p['n_layer']} --n-head {p['n_head']} --n-embd {p['n_embd']} "
        f"--block-size {p['block_size']} --batch-size {p['batch_size']} "
        f"--steps {p['steps']} --lr {p['lr']} --weight-decay {p['weight_decay']} "
        f"--dropout {p['dropout']} --eval-interval 100 --seed 42 "
        f"&& cat /tmp/rai-graph/checkpoints/{label}/metrics.json"
    )
    out = _ssh(host, cmd, timeout=300)
    # Extract JSON payload after stdout lines
    json_start = out.find("{")
    metrics = json.loads(out[json_start:])
    bpt = float(metrics["tokenizer"]["val_bytes_per_token"])
    best_val = float(metrics["best_val_loss"])
    final_val = float(metrics["final_val_loss"])
    nats_per_byte = round(best_val / bpt, 6)
    return {
        "host": host,
        "label": label,
        "params": p,
        "nats_per_byte": nats_per_byte,
        "best_val_loss": best_val,
        "final_val_loss": final_val,
        "overfit_gap": round(final_val - best_val, 4),
        "val_bytes_per_token": bpt,
        "best_step": int(metrics["training"]["best_step"]),
        "params_count": int(metrics["parameter_count"]),
        "tok_per_sec": float(metrics["training"]["tokens_per_second"]),
        "train_sec": float(metrics["training"]["runtime_seconds"]),
        "wall_sec": round(time.perf_counter() - t0, 3),
    }


def _cleanup_spark(host: str) -> None:
    try:
        _ssh(
            host,
            f'docker run --rm -v /tmp:/hosttmp --entrypoint sh {IMAGE} -c "rm -rf /hosttmp/rai-graph"',
            timeout=60,
        )
    except Exception:
        pass


def build_dual_spark_graph(out_dir: Path) -> StateGraph:
    graph = StateGraph(checkpoint_dir=out_dir)

    def prepare_cluster(state: dict[str, Any]) -> dict[str, Any]:
        parallel_fan_out([(h, None) for h in WORKERS], lambda h, _: {"host": h, "ok": _sync_code_to_spark(h) is None})
        return {"cluster_ready": True, "wave": 0, "history": [], "best": None, "stale_waves": 0}

    def propose_wave(state: dict[str, Any]) -> dict[str, Any]:
        wave = int(state["wave"]) + 1
        best = state.get("best")

        if wave == 1:
            # Wave 1: compare two strong starting points in parallel (dgx-01 vs dgx-02)
            pending = [
                {
                    "label": "w1-bpe1024-6L-d025",
                    "params": {
                        "tokenizer": "bpe", "vocab_size": 1024,
                        "n_layer": 6, "n_head": 6, "n_embd": 252, "block_size": 192,
                        "batch_size": 32, "steps": 900, "lr": 1.2e-3, "weight_decay": 0.08, "dropout": 0.25,
                    },
                },
                {
                    "label": "w1-bpe1536-6L-d025",
                    "params": {
                        "tokenizer": "bpe", "vocab_size": 1536,
                        "n_layer": 6, "n_head": 6, "n_embd": 252, "block_size": 192,
                        "batch_size": 32, "steps": 900, "lr": 1.2e-3, "weight_decay": 0.08, "dropout": 0.25,
                    },
                },
            ]
        elif wave == 2:
            # Wave 2: adaptive mutation based on Wave 1 winner's overfit_gap & context length
            assert best is not None
            bp = dict(best["params"])
            # Branch A: stronger regularization + longer context (256)
            cand_a = dict(bp, block_size=256, dropout=min(0.35, round(bp["dropout"] + 0.05, 2)), weight_decay=0.12, steps=1000)
            # Branch B: wider representation (n_embd=312, 6 heads -> head_dim=52) + cosine lower LR
            cand_b = dict(bp, n_embd=312, block_size=256, lr=round(bp["lr"] * 0.85, 6), dropout=0.3, weight_decay=0.12, steps=1000)
            pending = [
                {"label": f"w2-ctx256-reg", "params": cand_a},
                {"label": f"w2-wide312-ctx256", "params": cand_b},
            ]
        else:
            # Wave 3: fine-grained exploit around best winner (batch/LR + dropout/steps refinement)
            assert best is not None
            bp = dict(best["params"])
            overfit = float(best.get("overfit_gap", 0.0))
            if overfit > 0.05:
                cand_a = dict(bp, dropout=min(0.4, round(bp["dropout"] + 0.05, 2)), weight_decay=0.15, steps=1100)
                cand_b = dict(bp, batch_size=64, lr=round(bp["lr"] * 1.1, 6), dropout=0.35, weight_decay=0.15, steps=900)
            else:
                cand_a = dict(bp, steps=bp["steps"] + 300, lr=round(bp["lr"] * 0.9, 6))
                cand_b = dict(bp, batch_size=64, lr=round(bp["lr"] * 1.15, 6), steps=1000)
            pending = [
                {"label": f"w{wave}-exploit-a", "params": cand_a},
                {"label": f"w{wave}-exploit-b", "params": cand_b},
            ]

        return {"wave": wave, "pending": pending}

    def dispatch_parallel(state: dict[str, Any]) -> dict[str, Any]:
        pending = state["pending"]
        assignments = [(WORKERS[i % len(WORKERS)], spec) for i, spec in enumerate(pending)]
        wave_results = parallel_fan_out(assignments, _run_trial_on_spark, max_workers=len(WORKERS))
        return {"last_wave_results": wave_results}

    def evaluate_wave(state: dict[str, Any]) -> dict[str, Any]:
        history = list(state["history"])
        best = state.get("best")
        improved = False
        for res in state["last_wave_results"]:
            is_best = best is None or res["nats_per_byte"] < best["nats_per_byte"]
            res["decision"] = "keep" if is_best else "discard"
            res["wave"] = state["wave"]
            if is_best:
                best = res
                improved = True
            history.append(res)

        stale_waves = 0 if improved else int(state["stale_waves"]) + 1
        # Update live SVG + ledger after every wave
        trials = [
            TrialRecord(
                trial=i + 1,
                label=r["label"],
                params=r["params"],
                objective_name="val_nats_per_byte (2x DGX Spark Parallel Graph)",
                objective_value=r["nats_per_byte"],
                secondary_metrics={"host": r["host"], "wave": r["wave"]},
                decision=r["decision"],
                elapsed_sec=r["wall_sec"],
            )
            for i, r in enumerate(history)
        ]
        (out_dir / "dual_spark_graph.svg").write_text(
            render_optimization_svg(trials, "val_nats_per_byte (2x DGX Spark Parallel Graph)", True),
            encoding="utf-8",
        )
        (out_dir / "ledger.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in history),
            encoding="utf-8",
        )
        if best:
            (out_dir / "best.json").write_text(
                json.dumps(best, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        return {"history": history, "best": best, "stale_waves": stale_waves}

    def route_after_eval(state: dict[str, Any]) -> str:
        best = state.get("best")
        if best and best["nats_per_byte"] <= float(state.get("target_npb", 1.30)):
            return "finalize"
        if int(state["wave"]) >= int(state.get("max_waves", 3)):
            return "finalize"
        if int(state["stale_waves"]) >= int(state.get("patience_waves", 2)):
            return "finalize"
        return "propose_wave"

    def finalize(state: dict[str, Any]) -> dict[str, Any]:
        # Sample Romanian output from the winning checkpoint before cleaning up
        best = state["best"]
        sample_ro = ""
        sample_plain = ""
        if best:
            host = best["host"]
            label = best["label"]
            sample_ro = _ssh(
                host,
                f'docker run --rm --gpus all -v /tmp/rai-graph:/w -w /w --entrypoint python3 {IMAGE} '
                f'training/tiny_lm.py generate --checkpoint checkpoints/{label}/model.pt '
                f'--prompt "Stau câteodată și-mi aduc aminte" --max-new-tokens 120 --temperature 0.7 --seed 42',
            ).strip()
            sample_plain = _ssh(
                host,
                f'docker run --rm --gpus all -v /tmp/rai-graph:/w -w /w --entrypoint python3 {IMAGE} '
                f'training/tiny_lm.py generate --checkpoint checkpoints/{label}/model.pt '
                f'--prompt "Stau cateodata si-mi aduc aminte" --max-new-tokens 120 --temperature 0.7 --seed 42',
            ).strip()
        parallel_fan_out([(h, None) for h in WORKERS], lambda h, _: {"host": h, "cleaned": _cleanup_spark(h) is None})
        return {"sample_ro": sample_ro, "sample_plain": sample_plain, "completed": True}

    graph.add_node("prepare_cluster", prepare_cluster)
    graph.add_node("propose_wave", propose_wave)
    graph.add_node("dispatch_parallel", dispatch_parallel)
    graph.add_node("evaluate_wave", evaluate_wave)
    graph.add_node("finalize", finalize)

    graph.set_entry_point("prepare_cluster")
    graph.add_edge("prepare_cluster", "propose_wave")
    graph.add_edge("propose_wave", "dispatch_parallel")
    graph.add_edge("dispatch_parallel", "evaluate_wave")
    graph.add_conditional_edges("evaluate_wave", route_after_eval)
    graph.add_edge("finalize", END)
    return graph


def main() -> int:
    out_dir = BLUEPRINT_DIR / "results" / "dual_spark_graph"
    graph = build_dual_spark_graph(out_dir)
    final = graph.invoke({"max_waves": 3, "patience_waves": 2, "target_npb": 1.30})
    print(json.dumps({"best": final["best"], "waves": final["wave"], "trials": len(final["history"])}, indent=2))
    print("\n=== BEST SAMPLE (WITH DIACRITICS) ===\n" + final["sample_ro"])
    print("\n=== BEST SAMPLE (WITHOUT DIACRITICS) ===\n" + final["sample_plain"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
