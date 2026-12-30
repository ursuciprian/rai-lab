#!/usr/bin/env python3
"""De-Saturated 576-Passage Hard-Negative Romanian RAG Retrieval Benchmark (Apache 2.0).

Expands the 96-passage corpus in `evals/ro_embeddings/bench_ro_rag.py` to 576 confusable
Romanian passages (48 gold targets x 12 dense sibling clauses per topic, differing in legal
scope, thresholds, exception rules, fiscal years, entity categories, or legacy cedillas)
and evaluates 48 queries x 4 orthographies (`diacritics`, `plain`, `cedilla`, `romgleza` =
192 queries) across `BM25 RO-Morph` and 5 open-license `safetensors` embedding models.

Report regeneration (`--report-only`) is strictly offline and never runs live inference.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
import time
import unicodedata
from dataclasses import asdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from bench_ro_rag import (  # noqa: E402
    MODELS,
    EmbeddingModelSpec,
    Passage,
    QueryItem,
    _pool_embeddings,
    build_ro_rag_corpus,
    compute_retrieval_metrics,
)
from render_report_charts import qwen_svg_wrap  # noqa: E402

CEDILLA_TO_COMMA = str.maketrans({"ş": "ș", "ţ": "ț", "Ş": "Ș", "Ţ": "Ț"})
COMMA_TO_CEDILLA = str.maketrans({"ș": "ş", "ț": "ţ", "Ș": "Ş", "Ț": "Ţ"})
DIACRITIC_FOLD = str.maketrans("ăâîșțĂÂÎȘȚ", "aaistAAIST")

# 10 domain-realistic hard-negative templates appended per base gold topic -> 48 x 12 = 576 passages.
HARD_NEGATIVE_MODIFIERS: list[tuple[str, str, str]] = [
    ("hn_draft_2022", "Proiect abrogat (2022)", "Nota metodologică abrogată din 2022 privind {topic} se aplică exclusiv contractelor semnate anterior datei de 1 ianuarie 2023 și nu mai produce efecte juridice în regimul actual; regulile, pragurile și termenele curente au fost înlocuite integral."),
    ("hn_exception_micro", "Regim derogatoriu microîntreprinderi", "Prin excepție de la procedura standard pentru {topic}, microîntreprinderile aflate în inactivitate temporară raportată la ONRC beneficiază de suspendarea obligațiilor de depunere, fără aplicarea termenelor obișnuite prevăzute în normele generale."),
    ("hn_audit_internal", "Ghid intern de audit și arhivare", "Manualul intern de arhivare electronică pentru documentele aferente {topic} stabilește doar formatul metadatelor SHA-256 și durata de păstrare de 10 ani în arhivele instituționale, fără a reglementa condițiile de fond sau pragurile operaționale."),
    ("hn_sanctions_only", "Regim contravențional și amenzi", "Secțiunea de sancțiuni privind {topic} detaliază exclusiv cuantumul amenzilor contravenționale și procedura de contestare în 15 zile la judecătorie, fără a defini termenul inițial, parametrii tehnici sau regulile de eligibilitate."),
    ("hn_cross_border_eu", "Scenariu transfrontalier intra-UE", "Pentru operațiunile transfrontaliere intra-UE asociate {topic} în care beneficiarul nu are sediu permanent în România, competența revine autorității fiscale din statul membru de rezidență, aplicându-se proceduri distincte de cele naționale."),
    ("hn_training_faq", "Întrebări frecvente pentru instruire", "Materialul introductiv de instruire despre {topic} prezintă exclusiv istoric instituțional și glosar de acronime pentru noii angajați, menționând expres că valorile numerice și condițiile obligatorii trebuie consultate în articolul normativ principal."),
    ("hn_transitional_2024", "Dispoziții tranzitorii 2024", "Pe durata perioadei tranzitorii din semestrul I 2024 privind {topic}, nu s-au aplicat penalități pentru întârzieri tehnice cauzate de mentenanța portalului electronic, măsură temporară care a expirat odată cu intrarea în regimul permanent."),
    ("hn_statistical_annex", "Anexă statistică trimestrială", "Raportul statistic trimestrial dedicat {topic} agregă exclusiv volume agregate la nivel de județ și distribuții procentuale anonimizate, neincluzând reguli operaționale, formule de calcul sau cerințe procedurale individuale."),
    ("hn_legacy_cedilla_ref", "Extras arhivă PDF (codare veche)", "Referinţa secundară din arhiva scanată referitoare la {topic} tratează doar fluxul de corespondenţă pe suport de hârtie anterior digitalizării, fără a preciza parametrii obligatorii aplicabili în sistemele curente."),
    ("hn_public_consultation", "Propunere neadoptată în dezbatere", "Amendamentul respins în consultarea publică privind {topic} propunea modificarea limitelor și a categoriilor vizate, însă nu a fost adoptat în forma finală promulgată și nu reprezintă norma în vigoare."),
]


def _extract_topic_phrase(p: Passage) -> str:
    """Build a high-lexical-overlap Romanian topic phrase from title + first clause without copying gold facts."""
    title_clean = p.title.split("—")[0].strip()
    words = [w for w in re.findall(r"[A-Za-zăâîșțĂÂÎȘȚ0-9\-]+", p.text) if len(w) >= 4][:8]
    kw = " ".join(words[:5])
    return f"{title_clean} ({kw})" if kw else title_clean


def build_ro_rag_576_corpus() -> tuple[list[Passage], list[dict[str, str]]]:
    """Return 576 unique Romanian passages (48 gold + 528 confusable hard negatives) and 48 x 4 queries."""
    base_passages, base_queries = build_ro_rag_corpus()
    passages: list[Passage] = list(base_passages)
    gold_by_id = {p.doc_id: p for p in base_passages if not p.doc_id.endswith("_hn")}

    for q in base_queries:
        gold = gold_by_id[q.gold_doc_id]
        topic = _extract_topic_phrase(gold)
        for suffix, sub_title, tmpl in HARD_NEGATIVE_MODIFIERS:
            txt = tmpl.format(topic=topic)
            if suffix == "hn_legacy_cedilla_ref":
                txt = txt.translate(COMMA_TO_CEDILLA)
            passages.append(
                Passage(
                    doc_id=f"{gold.doc_id}_{suffix}",
                    domain=gold.domain,
                    title=f"{gold.title} — {sub_title}",
                    text=txt,
                )
            )

    queries_4v: list[dict[str, str]] = []
    for q in base_queries:
        queries_4v.append(
            {
                "query_id": q.query_id,
                "domain": q.domain,
                "gold_doc_id": q.gold_doc_id,
                "diacritics": q.diacritics,
                "plain": q.plain,
                "cedilla": q.diacritics.translate(COMMA_TO_CEDILLA),
                "romgleza": q.romgleza,
            }
        )
    return passages, queries_4v


def _bm25_tokens(text: str) -> list[str]:
    norm = unicodedata.normalize("NFC", text).translate(CEDILLA_TO_COMMA).translate(DIACRITIC_FOLD).lower()
    raw = re.findall(r"[a-z0-9]+", norm)
    # Lightweight Romanian suffix stemmer (definite articles & plural endings)
    out: list[str] = []
    for w in raw:
        if len(w) <= 2:
            continue
        for suf in ("urilor", "ului", "ilor", "ele", "ile", "ul", "le", "ii"):
            if len(w) > len(suf) + 3 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


def benchmark_bm25_576(passages: list[Passage], queries: list[dict[str, str]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    docs_tok = [_bm25_tokens(f"{p.title}. {p.text}") for p in passages]
    n_docs = len(docs_tok)
    avgdl = sum(len(d) for d in docs_tok) / max(1, n_docs)
    df: dict[str, int] = {}
    doc_tf: list[dict[str, int]] = []
    for d in docs_tok:
        tf: dict[str, int] = {}
        for tok in d:
            tf[tok] = tf.get(tok, 0) + 1
        doc_tf.append(tf)
        for tok in tf:
            df[tok] = df.get(tok, 0) + 1
    idf = {tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5)) for tok, freq in df.items()}
    doc_index = {p.doc_id: idx for idx, p in enumerate(passages)}

    k1, b = 1.5, 0.75
    by_variant: dict[str, dict[str, float]] = {}
    all_sims: list[list[float]] = []
    all_golds: list[int] = []
    q_lat_ms: list[float] = []
    for variant in ("diacritics", "plain", "cedilla", "romgleza"):
        sims: list[list[float]] = []
        golds: list[int] = []
        for q in queries:
            tq = time.perf_counter()
            qtoks = _bm25_tokens(q[variant])
            row: list[float] = []
            for dl_tf, d_toks in zip(doc_tf, docs_tok):
                dl = len(d_toks)
                sc = 0.0
                for qt in qtoks:
                    f = dl_tf.get(qt, 0)
                    if f:
                        sc += idf.get(qt, 0.0) * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
                row.append(sc)
            q_lat_ms.append((time.perf_counter() - tq) * 1000.0)
            sims.append(row)
            golds.append(doc_index[q["gold_doc_id"]])
        by_variant[variant] = compute_retrieval_metrics(sims, golds)
        all_sims.extend(sims)
        all_golds.extend(golds)
    q_lat_ms.sort()
    overall = compute_retrieval_metrics(all_sims, all_golds)
    return {
        "model_id": "BM25-RO-Morph (CPU stdlib)",
        "short_name": "BM25 RO-Morph",
        "license": "Apache-2.0",
        "params_m": 0.0,
        "emb_dim": 0,
        "peak_vram_mb": 0.0,
        "passages_per_sec": round(n_docs / max(1e-6, time.perf_counter() - t0), 1),
        "single_query_p50_ms": round(q_lat_ms[len(q_lat_ms) // 2], 3),
        "overall": overall,
        "by_variant": by_variant,
    }


def benchmark_embedding_576_gpu(
    spec: EmbeddingModelSpec,
    passages: list[Passage],
    queries: list[dict[str, str]],
    batch_size: int = 32,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    tok = AutoTokenizer.from_pretrained(spec.model_id, trust_remote_code=False)
    if spec.pooling == "last_token":
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(
        spec.model_id,
        trust_remote_code=False,
        use_safetensors=True,
        torch_dtype=dtype,
    ).to(device)
    model.eval()
    param_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)

    @torch.no_grad()
    def _encode(texts: list[str], bs: int) -> Any:
        outs = []
        for i in range(0, len(texts), bs):
            batch = texts[i : i + bs]
            enc = tok(batch, padding=True, truncation=True, max_length=spec.max_length, return_tensors="pt").to(device)
            out = model(**enc)
            pooler = getattr(out, "pooler_output", None)
            emb = _pool_embeddings(out.last_hidden_state, enc["attention_mask"], pooler, spec.pooling)
            outs.append(emb.cpu())
        return torch.cat(outs, dim=0)

    doc_texts = [f"{spec.doc_prefix}{p.title}. {p.text}" for p in passages]
    doc_index = {p.doc_id: idx for idx, p in enumerate(passages)}
    _ = _encode(doc_texts[:8], bs=8)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    doc_emb = _encode(doc_texts, bs=batch_size)
    if device.type == "cuda":
        torch.cuda.synchronize()
    passages_per_sec = round(len(doc_texts) / max(1e-6, time.perf_counter() - t0), 1)
    emb_dim = int(doc_emb.shape[-1])

    variants = ("diacritics", "plain", "cedilla", "romgleza")
    q_texts_all = [f"{spec.query_prefix}{q[v]}" for v in variants for q in queries]
    q_emb_all = _encode(q_texts_all, bs=batch_size)

    lat_ms: list[float] = []
    for qt in q_texts_all[:20]:
        ts = time.perf_counter()
        _ = _encode([qt], bs=1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - ts) * 1000.0)
    lat_ms.sort()

    by_variant: dict[str, dict[str, float]] = {}
    all_sims: list[list[float]] = []
    all_golds: list[int] = []
    offset = 0
    for v in variants:
        q_emb = q_emb_all[offset : offset + len(queries)]
        offset += len(queries)
        sims = (q_emb @ doc_emb.T).tolist()
        golds = [doc_index[q["gold_doc_id"]] for q in queries]
        by_variant[v] = compute_retrieval_metrics(sims, golds)
        all_sims.extend(sims)
        all_golds.extend(golds)

    overall = compute_retrieval_metrics(all_sims, all_golds)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0
    del model, tok, doc_emb, q_emb_all
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        **asdict(spec),
        "params_m": param_m,
        "emb_dim": emb_dim,
        "peak_vram_mb": peak_vram_mb,
        "passages_per_sec": passages_per_sec,
        "single_query_p50_ms": round(lat_ms[len(lat_ms) // 2], 2),
        "overall": overall,
        "by_variant": by_variant,
    }


def render_rag_576_svg(rows: list[dict[str, Any]]) -> str:
    w = 980
    h = 144 + len(rows) * 52
    pl, pw = 200.0, 560.0
    parts: list[str] = [
        '  <rect x="290" y="58" width="10" height="10" rx="2.5" fill="url(#qwenViolet)"/><text x="305" y="67" font-size="10.2" fill="#334155">Overall MRR@10 (%)</text>',
        '  <rect x="460" y="58" width="10" height="10" rx="2.5" fill="url(#qwenSky)"/><text x="475" y="67" font-size="10.2" fill="#334155">Recall@1 (%)</text>',
        '  <rect x="595" y="58" width="10" height="10" rx="2.5" fill="url(#qwenEmerald)"/><text x="610" y="67" font-size="10.2" fill="#334155">Cedilla (ş/ţ) MRR@10 (%)</text>',
    ]
    for frac, tick in ((0.0, "0%"), (0.25, "25%"), (0.5, "50%"), (0.75, "75%"), (1.0, "100%")):
        xx = pl + frac * pw
        parts.append(
            f'  <line x1="{xx:.1f}" y1="82" x2="{xx:.1f}" y2="{h - 32}" stroke="#eef0f6" stroke-dasharray="3,3"/>'
            f'  <text x="{xx:.1f}" y="{h - 18}" text-anchor="middle" font-size="9.5" fill="#64748b">{tick}</text>'
        )
    for idx, r in enumerate(rows):
        y0 = 90 + idx * 52
        mrr = float(r["overall"]["mrr@10"])
        r1 = float(r["overall"]["recall@1"])
        ced = float(r["by_variant"]["cedilla"]["mrr@10"])
        parts.append(
            f'  <text x="{pl - 12:.1f}" y="{y0 + 22}" text-anchor="end" font-size="10.8" font-weight="700" fill="#0f172a">{html.escape(r["short_name"])}</text>'
        )
        for bi, (val, col, tag) in enumerate(
            ((mrr, "url(#qwenViolet)", f"{mrr:.2f}% MRR"), (r1, "url(#qwenSky)", f"{r1:.1f}% R@1"), (ced, "url(#qwenEmerald)", f"{ced:.1f}% ş/ţ"))
        ):
            by = y0 + bi * 14
            bw = max(5.0, (val / 100.0) * pw)
            parts.append(
                f'  <rect x="{pl:.1f}" y="{by}" width="{bw:.1f}" height="11" rx="3" fill="{col}"/>'
                f'  <text x="{pl + bw + 6:.1f}" y="{by + 9}" font-size="9.2" fill="#0f172a">{tag}</text>'
            )
    return qwen_svg_wrap(
        w=w,
        h=h,
        title="De-Saturated 576-Passage Romanian RAG Retrieval Benchmark (192 Queries x 4 Orthographies)",
        subtitle="12 confusable sibling clauses per topic (gold + 11 hard negatives) across 5 open embedding models + BM25 RO-Morph",
        body="\n".join(parts),
    )


def generate_rag_576_report(in_json: Path, out_dir: Path) -> dict[str, Any]:
    if not in_json.is_file():
        raise FileNotFoundError(f"Missing saved 576-passage RAG JSON (refusing live re-measurement): {in_json}")
    data = json.loads(in_json.read_text(encoding="utf-8"))
    rows = sorted(data["models"], key=lambda r: (r["overall"]["mrr@10"], r["overall"]["recall@1"]), reverse=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "ro_rag_576_chart.svg"
    svg_path.write_text(render_rag_576_svg(rows), encoding="utf-8")

    lines = [
        "# De-Saturated `576`-Passage Hard-Negative Romanian RAG Retrieval Report",
        "",
        "## Purpose & Corpus Scale-Up",
        "",
        f"- **Why we expanded from `96` to `{data['n_passages']}` passages:** On the earlier `96`-passage corpus (`results/ro_embeddings/RO_EMBEDDINGS_RAG_REPORT.md`), both `Qwen3-Emb-0.6B` and `mE5-large-inst` hit the **`100.0% MRR@10` ceiling**. Expanding to **`{data['n_passages']}` Romanian passages (`48` gold targets + `528` high-overlap statutory/procedural hard negatives, `12` sibling clauses per topic)** and **`{data['n_queries_total']}` queries (`48` × `4` orthographies: `diacritics`, `plain`, `cedilla ş/ţ`, `romgleza`)** stress-tests disambiguation under real Romanian enterprise retrieval pressure.",
        f"- **Hardware:** `{data.get('gpu', 'unknown')}` (`safetensors`-only, `trust_remote_code=False`).",
        "",
        "![De-Saturated 576-Passage Romanian RAG Benchmark](ro_rag_576_chart.svg)",
        "",
        "## 1. Retrieval Quality & Throughput (`576` Passages, `192` Queries)",
        "",
        "| Model | Params | **Overall MRR@10** ↑ | Recall@1 ↑ | Recall@5 ↑ | Diacritics MRR | Plain MRR | Cedilla `ş/ţ` MRR | Romgleză MRR | Index (`doc/s`) | VRAM (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        ov = r["overall"]
        bv = r["by_variant"]
        lines.append(
            f"| `{r['short_name']}` | {r['params_m']:.0f}M | **{ov['mrr@10']:.2f}%** | {ov['recall@1']:.2f}% | "
            f"{ov['recall@5']:.2f}% | {bv['diacritics']['mrr@10']:.2f}% | {bv['plain']['mrr@10']:.2f}% | "
            f"{bv['cedilla']['mrr@10']:.2f}% | {bv['romgleza']['mrr@10']:.2f}% | {r['passages_per_sec']:,.1f} | {r['peak_vram_mb']:.0f} |"
        )

    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            "- Regenerate strictly from saved JSON (zero live inference):",
            "  ```bash",
            "  python3 evals/ro_embeddings/bench_ro_rag_576.py --report-only --out-json results/ro_embeddings_576/gb10_ro_rag_576.json --out-dir results/ro_embeddings_576",
            "  ```",
            "",
        ]
    )
    report_path = out_dir / "RO_RAG_576_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"RO_RAG_576_REPORT_DONE -> {report_path}")
    return {"models": rows, "report_path": str(report_path), "svg_path": str(svg_path)}


def main() -> None:
    ap = argparse.ArgumentParser(description="576-Passage Hard-Negative Romanian RAG Benchmark")
    ap.add_argument("--run-gpu", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--in-json", type=Path, default=REPO_ROOT / "results" / "ro_embeddings_576" / "gb10_ro_rag_576.json")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "results" / "ro_embeddings_576" / "gb10_ro_rag_576.json")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "ro_embeddings_576")
    args = ap.parse_args()

    if args.report_only:
        generate_rag_576_report(args.in_json, args.out_dir)
        return

    if args.run_gpu:
        import torch

        passages, queries = build_ro_rag_576_corpus()
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        results = [benchmark_bm25_576(passages, queries)]
        print(f"[BM25] mrr@10={results[0]['overall']['mrr@10']:.2f}% r@1={results[0]['overall']['recall@1']:.2f}%", flush=True)
        for spec in MODELS:
            res = benchmark_embedding_576_gpu(spec, passages, queries)
            results.append(res)
            print(
                f"[{spec.short_name}] mrr@10={res['overall']['mrr@10']:.2f}% r@1={res['overall']['recall@1']:.2f}% "
                f"cedilla={res['by_variant']['cedilla']['mrr@10']:.2f}% ({res['passages_per_sec']:.1f} doc/s)",
                flush=True,
            )
        payload = {
            "gpu": gpu_name,
            "n_passages": len(passages),
            "n_queries": len(queries),
            "n_queries_total": len(queries) * 4,
            "models": results,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        generate_rag_576_report(args.out_json, args.out_dir)
        return

    ap.error("Specify --run-gpu or --report-only")


if __name__ == "__main__":
    main()
