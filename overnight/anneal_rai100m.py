#!/usr/bin/env python3
"""Phase-2 WSD Annealing for RAI-100M: Romanian Identity + Diacritics Robustness.

Loads the converged RAI-100M safetensors checkpoint (`best_model.safetensors`),
evaluates BEFORE metrics (val_npb, val_plain_npb, and a 16-probe Romanian factual
suite with & without diacritics), runs a short WSD annealing pass over a leak-free
mix of:
  - 60% general Romanian Wikipedia (`train.bin`)
  - 25% diacritic-stripped Romanian Wikipedia (decoded & re-encoded from `train.bin` only)
  - 15% oversampled Romanian Core Identity Wikipedia articles (CC BY-SA 4.0, checked
    against held-out `val.bin` so zero val articles leak into annealing)

Saves `best_model.safetensors`, `anneal_report.json`, `anneal_metrics.jsonl`, and
`anneal_curve.svg`.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load
from tokenizers import Tokenizer

from train_rai100m import (
    ModelConfig,
    RAILanguageModel,
    evaluate_split,
    sample_mmap_batch,
    save_safetensors_checkpoint,
)

CEDILLA_MAP = str.maketrans({"\u015f": "\u0219", "\u015e": "\u0218", "\u0163": "\u021b", "\u0162": "\u021a"})
STRIP_DIACRITICS = str.maketrans("ăâîșțĂÂÎȘȚ", "aaistAAIST")

CORE_IDENTITY_TITLES = {
    "România",
    "București",
    "Geografia României",
    "Istoria României",
    "Economia României",
    "Politica României",
    "Constituția României",
    "Parlamentul României",
    "Guvernul României",
    "Președintele României",
    "Județele României",
    "Demografia României",
    "Cultura României",
    "Educația în România",
    "Transporturile în România",
    "Armata României",
    "Leu românesc",
    "Banca Națională a României",
    "Deșteaptă-te, române!",
    "Drapelul României",
    "Stema României",
    "112",
    "112 (număr de telefon de urgență)",
    "112 (număr de urgență)",
    "Limba română",
    "Alfabetul limbii române",
    "Munții Carpați",
    "Dunărea",
    "Delta Dunării",
    "Marea Neagră",
    "Transilvania",
    "Moldova (regiune istorică)",
    "Țara Românească",
    "Dobrogea",
    "Banat",
    "Crișana",
    "Maramureș",
    "Oltenia",
    "Muntenia",
    "Bucovina",
    "Cluj-Napoca",
    "Iași",
    "Timișoara",
    "Constanța",
    "Craiova",
    "Brașov",
    "Galați",
    "Ploiești",
    "Oradea",
    "Brăila",
    "Arad",
    "Pitești",
    "Sibiu",
    "Bacău",
    "Târgu Mureș",
    "Baia Mare",
    "Buzău",
    "Suceava",
    "Alba Iulia",
    "Mihai Eminescu",
    "Ion Creangă",
    "Ion Luca Caragiale",
    "Constantin Brâncuși",
    "George Enescu",
    "Henri Coandă",
    "Nicolae Paulescu",
    "George Emil Palade",
    "Ștefan cel Mare",
    "Mihai Viteazul",
    "Vlad Țepeș",
    "Alexandru Ioan Cuza",
    "Carol I al României",
    "Marea Unire",
    "Marea Unire de la 1918",
    "Revoluția Română din 1989",
    "Uniunea Europeană",
    "Aderarea României la Uniunea Europeană",
    "NATO",
    "Spațiul Schengen",
    "Codul civil al României",
    "Codul penal al României",
    "Academia Română",
    "Universitatea din București",
    "Universitatea Politehnica din București",
    "Universitatea Babeș-Bolyai",
}

FACT_PROBES: list[dict[str, Any]] = [
    {
        "id": "capital",
        "prompt": "România este o țară situată în sud-estul Europei, iar capitala sa este",
        "expected_any": ["bucuresti"],
    },
    {
        "id": "currency",
        "prompt": "Moneda oficială a României este",
        "expected_any": ["leul", "leu", "ron"],
    },
    {
        "id": "anthem",
        "prompt": "Imnul național al României este",
        "expected_any": ["desteapta-te", "desteapta te"],
    },
    {
        "id": "danube",
        "prompt": "Fluviul care traversează sudul României și se varsă în Marea Neagră prin Delta sa este",
        "expected_any": ["dunarea", "dunare"],
    },
    {
        "id": "eu_accession",
        "prompt": "România a devenit stat membru al Uniunii Europene la 1 ianuarie",
        "expected_any": ["2007"],
    },
    {
        "id": "great_union",
        "prompt": "Marea Unire de la Alba Iulia a avut loc la 1 decembrie",
        "expected_any": ["1918"],
    },
    {
        "id": "emergency_112",
        "prompt": "Numărul unic de urgență în România și în Uniunea Europeană este",
        "expected_any": ["112"],
    },
    {
        "id": "cluj",
        "prompt": "Municipiul reședință al județului Cluj din Transilvania este",
        "expected_any": ["cluj-napoca", "cluj"],
    },
]


def norm_match(text: str) -> str:
    s = unicodedata.normalize("NFC", text.translate(CEDILLA_MAP)).translate(STRIP_DIACRITICS)
    return s.casefold()


def normalize_article(title: str, text: str) -> str:
    body = text.translate(CEDILLA_MAP)
    body = unicodedata.normalize("NFC", body)
    body = body.replace("\u00a0", " ")
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    clean_title = unicodedata.normalize("NFC", title.translate(CEDILLA_MAP)).strip()
    return f"{clean_title}\n\n{body}" if clean_title else body


def load_rai_checkpoint(model: RAILanguageModel, ckpt_path: Path, device: torch.device) -> str:
    state = safetensors_load(str(ckpt_path), device=str(device))
    missing, unexpected = model.load_state_dict(state, strict=False)
    # lm_head.weight is tied to tok_emb.weight and intentionally omitted on save
    allowed_missing = {"lm_head.weight"}
    bad_missing = set(missing) - allowed_missing
    if bad_missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={bad_missing}, unexpected={unexpected}")
    model.lm_head.weight = model.tok_emb.weight
    return hashlib.sha256(ckpt_path.read_bytes()).hexdigest()


def build_val_title_fingerprints(val_arr: np.memmap, tok: Tokenizer, eos_id: int) -> set[str]:
    """Extract first-line/lead fingerprints from held-out val.bin to prevent any leak."""
    raw_ids = val_arr.tolist()
    fingerprints: set[str] = set()
    start = 0
    for idx, tid in enumerate(raw_ids):
        if tid == eos_id:
            if idx > start:
                snippet = tok.decode(raw_ids[start : min(idx, start + 32)])
                first_line = snippet.split("\n", 1)[0].strip()
                if first_line:
                    fingerprints.add(norm_match(first_line))
            start = idx + 1
    return fingerprints


def extract_identity_corpus(
    gz_path: Path,
    val_fingerprints: set[str],
    tok: Tokenizer,
    eos_id: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    t0 = time.perf_counter()
    wanted = {norm_match(t) for t in CORE_IDENTITY_TITLES}
    matched_titles: list[str] = []
    skipped_in_val: list[str] = []
    docs: list[str] = []

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if '"index"' in line[:20]:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            title = str(obj.get("title") or "").strip()
            nt = norm_match(title)
            if nt not in wanted and not nt.startswith("112 (numar"):
                continue
            text = obj.get("text")
            if not isinstance(text, str) or len(text) < 200:
                continue
            if nt in val_fingerprints:
                skipped_in_val.append(title)
                continue
            cleaned = normalize_article(title, text)
            docs.append(cleaned)
            matched_titles.append(title)

    # Encode 80% diacritic + 20% diacritic-stripped copies (repeat 4x diacritic + 1x plain)
    all_texts: list[str] = []
    for d in docs:
        all_texts.extend([d, d, d, d, d.translate(STRIP_DIACRITICS)])

    flat: list[int] = []
    for i in range(0, len(all_texts), 128):
        for enc in tok.encode_batch(all_texts[i : i + 128]):
            flat.extend(enc.ids)
            flat.append(eos_id)

    arr = np.asarray(flat, dtype=np.uint16)
    meta = {
        "source_dump": str(gz_path),
        "license": "CC BY-SA 4.0 / GFDL (Romanian Wikipedia 2025-12-29)",
        "matched_articles": len(docs),
        "skipped_val_overlap": skipped_in_val,
        "sample_titles": sorted(matched_titles)[:25],
        "encoded_tokens": int(len(arr)),
        "extract_sec": round(time.perf_counter() - t0, 2),
    }
    return arr, meta


def build_plain_train_shard(
    train_arr: np.memmap,
    tok: Tokenizer,
    eos_id: int,
    n_chunks: int,
    chunk_len: int,
    seed: int,
) -> tuple[np.ndarray, float]:
    """Decode random train.bin chunks, strip diacritics, re-encode (strictly train-only)."""
    if n_chunks < 1:
        raise ValueError(f"n_chunks must be >= 1 (got {n_chunks})")
    if chunk_len < 1:
        raise ValueError(f"chunk_len must be >= 1 (got {chunk_len})")
    if len(train_arr) < chunk_len:
        raise ValueError(f"train_arr length {len(train_arr)} is shorter than chunk_len ({chunk_len})")
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    num_windows = len(train_arr) - chunk_len + 1
    starts = rng.integers(0, num_windows, size=n_chunks)
    flat: list[int] = []
    batch = 256
    for i in range(0, n_chunks, batch):
        sl = starts[i : i + batch]
        decoded = [
            tok.decode(train_arr[s : s + chunk_len].tolist()).translate(STRIP_DIACRITICS)
            for s in sl
        ]
        for enc in tok.encode_batch(decoded):
            flat.extend(enc.ids)
            flat.append(eos_id)
    arr = np.asarray(flat, dtype=np.uint16)
    return arr, round(time.perf_counter() - t0, 2)


@torch.no_grad()
def greedy_complete(model: RAILanguageModel, tok: Tokenizer, prompt: str, device: torch.device, max_new: int = 48) -> str:
    model.eval()
    ids = tok.encode(prompt).ids
    out = torch.tensor([ids], dtype=torch.long, device=device)
    amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else contextlib.nullcontext
    for _ in range(max_new):
        ctx = out[:, -model.cfg.seq_len :]
        with amp_ctx():
            logits, _, _ = model(ctx)
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        out = torch.cat((out, nxt), dim=1)
    gen_ids = out[0, len(ids) :].tolist()
    model.train()
    return tok.decode(gen_ids)


def match_fact_probe_lexical(completion: str, expected_any: list[str]) -> bool:
    """Short first-sentence word-boundary lexical match (diagnostic only; not verified factual truth)."""
    window = re.split(r"[\n.!?]", completion, maxsplit=1)[0][:96]
    norm_w = norm_match(window)
    for kw in expected_any:
        nkw = norm_match(kw)
        if not nkw:
            continue
        if re.search(rf"\bnu\s+(?:este|e|a\s+fost|se\s+afla|sunt)\s+{re.escape(nkw)}\b", norm_w):
            continue
        if re.search(rf"\b{re.escape(nkw)}\b", norm_w):
            return True
    return False


def run_fact_probes(model: RAILanguageModel, tok: Tokenizer, device: torch.device) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    hits_ro = 0
    hits_plain = 0
    for probe in FACT_PROBES:
        for variant, prompt_text in (
            ("diacritics", probe["prompt"]),
            ("plain", probe["prompt"].translate(STRIP_DIACRITICS)),
        ):
            completion = greedy_complete(model, tok, prompt_text, device, max_new=48)
            hit = match_fact_probe_lexical(completion, probe["expected_any"])
            if hit:
                if variant == "diacritics":
                    hits_ro += 1
                else:
                    hits_plain += 1
            results.append(
                {
                    "id": probe["id"],
                    "variant": variant,
                    "prompt": prompt_text,
                    "expected_any": probe["expected_any"],
                    "completion": completion.strip(),
                    "lexical_hit": hit,
                    "hit": hit,
                }
            )
    n = len(FACT_PROBES)
    return {
        "scoring_mode": "lexical_word_boundary_first_sentence_unverified",
        "diacritics_hits": hits_ro,
        "plain_hits": hits_plain,
        "total_hits": hits_ro + hits_plain,
        "total_probes": 2 * n,
        "per_split_total": n,
        "probes": results,
    }


def render_anneal_svg(history: list[dict[str, Any]], title: str) -> str:
    w, h = 760, 320
    pl, pr, pt, pb = 68, 30, 44, 48
    pw, ph = w - pl - pr, h - pt - pb
    xs = [r["step"] for r in history]
    y_ro = [r["val_nats_per_byte"] for r in history]
    y_pl = [r["val_plain_nats_per_byte"] for r in history]
    xmin, xmax = min(xs), max(xs) or 1
    ymin = min(min(y_ro), min(y_pl)) * 0.98
    ymax = max(max(y_ro), max(y_pl)) * 1.02
    if ymin == ymax:
        ymax += 0.05

    def sx(v: float) -> float:
        return pl + ((v - xmin) / max(1e-9, xmax - xmin)) * pw

    def sy(v: float) -> float:
        return pt + (1.0 - (v - ymin) / max(1e-9, ymax - ymin)) * ph

    p_ro = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(zip(xs, y_ro)))
    p_pl = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(zip(xs, y_pl)))
    grid = []
    for k in range(5):
        frac = k / 4.0
        yy = pt + frac * ph
        vv = ymax - frac * (ymax - ymin)
        grid.append(
            f'<line x1="{pl}" y1="{yy:.1f}" x2="{w - pr}" y2="{yy:.1f}" stroke="#e5e7eb"/>'
            f'<text x="{pl - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#52525b">{vv:.4f}</text>'
        )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" style="font-family:system-ui,sans-serif">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#faf9f6"/>
  <text x="{pl}" y="24" font-size="13.5" font-weight="700" fill="#18181b">{title}</text>
  {"".join(grid)}
  <path d="{p_ro}" fill="none" stroke="#1d4ed8" stroke-width="2.5"/>
  <path d="{p_pl}" fill="none" stroke="#d97706" stroke-width="2.5" stroke-dasharray="6,3"/>
  <text x="{w - pr}" y="{h - 10}" text-anchor="end" font-size="11" fill="#52525b">Blue = val (diacritics) · Amber dashed = val_plain (stripped) · WSD Anneal steps 0..{xmax}</text>
</svg>
"""


def compute_mix_counts(batch_size: int) -> tuple[int, int, int]:
    """Allocate exact non-empty (general, plain, identity) row counts summing to batch_size."""
    if batch_size < 4:
        raise ValueError(f"batch_size must be >= 4 for 3-source mixed annealing (got {batch_size})")
    n_plain = max(1, round(batch_size * 0.25))
    n_id = max(1, round(batch_size * 0.15))
    n_gen = batch_size - n_plain - n_id
    if n_gen < 1:
        raise ValueError(f"batch_size={batch_size} leaves <1 general row ({n_gen}, {n_plain}, {n_id})")
    return n_gen, n_plain, n_id


def sample_mixed_batch(
    train_arr: np.memmap,
    plain_arr: np.ndarray,
    identity_arr: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mix ~60% general train, ~25% plain train, ~15% Romanian core identity with exact batch_size rows."""
    n_gen, n_plain, n_id = compute_mix_counts(batch_size)

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for arr, cnt in ((train_arr, n_gen), (plain_arr, n_plain), (identity_arr, n_id)):
        if len(arr) < seq_len + 1:
            raise ValueError(f"Token shard length {len(arr)} is shorter than seq_len + 1 ({seq_len + 1})")
        num_windows = len(arr) - seq_len
        starts = rng.integers(0, num_windows, size=cnt)
        for s in starts:
            xs.append(arr[s : s + seq_len].astype(np.int64))
            ys.append(arr[s + 1 : s + 1 + seq_len].astype(np.int64))
    return (
        torch.from_numpy(np.stack(xs)).to(device, non_blocking=True),
        torch.from_numpy(np.stack(ys)).to(device, non_blocking=True),
    )


def _paths_alias_checkpoint(checkpoint: Path, candidate_out: Path) -> bool:
    """Return True if writing candidate_out could overwrite checkpoint (same path, symlink, hardlink, or case-folded dir)."""
    ckpt_res = checkpoint.resolve()
    out_res = candidate_out.resolve()
    if ckpt_res == out_res:
        return True
    if checkpoint.exists() and candidate_out.exists():
        try:
            if os.path.samefile(checkpoint, candidate_out):
                return True
        except OSError:
            pass
    for ckpt_ref in (checkpoint, ckpt_res):
        for out_ref in (candidate_out, out_res):
            if ckpt_ref.parent.exists() and out_ref.parent.exists():
                try:
                    if os.path.samefile(ckpt_ref.parent, out_ref.parent) and (
                        os.path.normcase(ckpt_ref.name) == os.path.normcase(out_ref.name)
                    ):
                        return True
                except OSError:
                    pass
    return False


def validate_anneal_args(
    *,
    checkpoint: Path,
    out_dir: Path,
    batch_size: int,
    grad_accum: int = 1,
) -> tuple[int, int, int]:
    """Validate annealing hyperparameters and destination path before creating directories or writing files."""
    if grad_accum < 1:
        raise ValueError(f"grad_accum must be >= 1 (got {grad_accum})")
    counts = compute_mix_counts(batch_size)
    best_ckpt_path = out_dir / "best_model.safetensors"
    if _paths_alias_checkpoint(checkpoint, best_ckpt_path):
        raise ValueError(
            f"Refusing to overwrite input checkpoint {checkpoint} via output destination {best_ckpt_path}; "
            "pass a distinct --out-dir"
        )
    return counts


class AnnealCheckpointSelector:
    """Single-checkpoint tracker ensuring SHA, metrics, and fact probes always come from the same step."""

    def __init__(
        self,
        base_model: RAILanguageModel,
        best_ckpt_path: Path,
        step0_rec: dict[str, Any],
        max_ro_regression: float = 0.02,
        source_checkpoint: Path | None = None,
    ) -> None:
        if source_checkpoint is not None and _paths_alias_checkpoint(source_checkpoint, best_ckpt_path):
            raise ValueError(
                f"Refusing to overwrite input checkpoint {source_checkpoint} at {best_ckpt_path}"
            )
        self.best_ckpt_path = best_ckpt_path
        self.best_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        self.npb_ro_0 = float(step0_rec["val_nats_per_byte"])
        self.max_ro_regression = max_ro_regression
        self.best_mean = 0.5 * (float(step0_rec["val_nats_per_byte"]) + float(step0_rec["val_plain_nats_per_byte"]))
        self.best_step = int(step0_rec["step"])
        self.selected_rec = dict(step0_rec)
        # Immediately persist step-0 base weights, overwriting any stale file in a reused output directory.
        self.best_sha = save_safetensors_checkpoint(base_model, self.best_ckpt_path)

    def maybe_update(self, base_model: RAILanguageModel, rec: dict[str, Any]) -> bool:
        npb_ro = float(rec["val_nats_per_byte"])
        npb_pl = float(rec["val_plain_nats_per_byte"])
        mean_npb = 0.5 * (npb_ro + npb_pl)
        if mean_npb < self.best_mean and npb_ro <= self.npb_ro_0 + self.max_ro_regression:
            self.best_mean = mean_npb
            self.best_step = int(rec["step"])
            self.selected_rec = dict(rec)
            self.best_sha = save_safetensors_checkpoint(base_model, self.best_ckpt_path)
            return True
        return False

    def finalize(self, base_model: RAILanguageModel, final_step: int, device: torch.device) -> tuple[int, str, dict[str, Any]]:
        if self.best_step != final_step:
            loaded_sha = load_rai_checkpoint(base_model, self.best_ckpt_path, device)
            if loaded_sha != self.best_sha:
                raise RuntimeError(
                    f"Selected checkpoint SHA mismatch on reload: expected {self.best_sha}, got {loaded_sha}"
                )
        return self.best_step, self.best_sha, dict(self.selected_rec)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--dump-path", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--eval-batches", type=int, default=25)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=2027)
    args = p.parse_args()

    n_gen_mb, n_plain_mb, n_id_mb = validate_anneal_args(
        checkpoint=args.checkpoint,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
    )

    t_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(args.data_dir / "tokenizer.json"))
    eos_id = int(manifest["tokenizer"]["eos_id"])
    bpt_ro = float(manifest["val"]["bytes_per_token"])
    bpt_plain = float(manifest["val_plain"]["bytes_per_token"])

    train_arr = np.memmap(args.data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_arr = np.memmap(args.data_dir / "val.bin", dtype=np.uint16, mode="r")
    val_plain_arr = np.memmap(args.data_dir / "val_plain.bin", dtype=np.uint16, mode="r")

    print("1) Building leak-free val fingerprints + Romanian Core Identity pack...", flush=True)
    val_fps = build_val_title_fingerprints(val_arr, tok, eos_id)
    identity_arr, identity_meta = extract_identity_corpus(args.dump_path, val_fps, tok, eos_id)
    print(
        f"   matched {identity_meta['matched_articles']} core articles "
        f"(skipped {len(identity_meta['skipped_val_overlap'])} in val) -> "
        f"{identity_meta['encoded_tokens']:,} tokens in {identity_meta['extract_sec']}s",
        flush=True,
    )
    if len(identity_arr) < 4096:
        raise RuntimeError(f"Identity corpus too small: {len(identity_arr)} tokens")

    print("2) Building diacritic-stripped train shard (strictly from train.bin)...", flush=True)
    plain_arr, plain_sec = build_plain_train_shard(
        train_arr, tok, eos_id, n_chunks=12000, chunk_len=1024, seed=args.seed
    )
    print(f"   built {len(plain_arr):,} plain train tokens in {plain_sec}s", flush=True)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")

    cfg = ModelConfig(vocab_size=tok.get_vocab_size())
    base_model = RAILanguageModel(cfg).to(device)
    init_sha = load_rai_checkpoint(base_model, args.checkpoint, device)
    print(f"3) Loaded RAI-100M checkpoint ({base_model.param_count():,} params, sha256={init_sha[:12]}...)", flush=True)

    model: nn.Module = torch.compile(base_model) if args.compile else base_model
    opt = torch.optim.AdamW(
        base_model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05, fused=True
    )

    # BEFORE evaluation
    val_ro_0 = evaluate_split(model, val_arr, args.batch_size, cfg.seq_len, args.eval_batches, 142, device)
    val_pl_0 = evaluate_split(model, val_plain_arr, args.batch_size, cfg.seq_len, args.eval_batches, 242, device)
    npb_ro_0 = round(val_ro_0 / bpt_ro, 5)
    npb_pl_0 = round(val_pl_0 / bpt_plain, 5)
    before_probes = run_fact_probes(base_model, tok, device)
    print(
        f"BEFORE | val_npb={npb_ro_0:.5f} | plain_npb={npb_pl_0:.5f} | gap={npb_pl_0 - npb_ro_0:+.5f} "
        f"| facts={before_probes['total_hits']}/{before_probes['total_probes']} "
        f"(ro {before_probes['diacritics_hits']}/{before_probes['per_split_total']}, "
        f"plain {before_probes['plain_hits']}/{before_probes['per_split_total']})",
        flush=True,
    )

    history: list[dict[str, Any]] = [
        {
            "step": 0,
            "tokens_seen": 0,
            "lr": 0.0,
            "val_nats_per_byte": npb_ro_0,
            "val_plain_nats_per_byte": npb_pl_0,
            "diacritic_gap_npb": round(npb_pl_0 - npb_ro_0, 5),
            "tok_per_sec": 0.0,
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
        }
    ]
    metrics_path = args.out_dir / "anneal_metrics.jsonl"
    metrics_path.write_text(json.dumps(history[0]) + "\n", encoding="utf-8")

    best_ckpt_path = args.out_dir / "best_model.safetensors"
    selector = AnnealCheckpointSelector(
        base_model,
        best_ckpt_path,
        history[0],
        max_ro_regression=0.02,
        source_checkpoint=args.checkpoint,
    )

    consumed_rows = [0, 0, 0]
    consumed_tokens = 0
    warmup = max(20, args.steps // 16)
    rng = np.random.default_rng(args.seed)
    t_win = time.perf_counter()
    win_toks = 0

    for step in range(1, args.steps + 1):
        if step <= warmup:
            lr_val = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_val = args.lr - (args.lr - args.min_lr) * prog
        for pg in opt.param_groups:
            pg["lr"] = lr_val

        opt.zero_grad(set_to_none=True)
        step_tokens = 0
        for _ in range(args.grad_accum):
            x, y = sample_mixed_batch(
                train_arr, plain_arr, identity_arr, args.batch_size, cfg.seq_len, rng, device
            )
            consumed_rows[0] += n_gen_mb
            consumed_rows[1] += n_plain_mb
            consumed_rows[2] += n_id_mb
            mb_toks = int(x.shape[0] * x.shape[1])
            step_tokens += mb_toks
            consumed_tokens += mb_toks
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = model(x, y)
            assert loss is not None
            (loss / args.grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        opt.step()
        win_toks += step_tokens

        if step == args.steps or (args.eval_interval > 0 and step % args.eval_interval == 0):
            torch.cuda.synchronize()
            dt = time.perf_counter() - t_win
            val_ro = evaluate_split(model, val_arr, args.batch_size, cfg.seq_len, args.eval_batches, 142, device)
            val_pl = evaluate_split(model, val_plain_arr, args.batch_size, cfg.seq_len, args.eval_batches, 242, device)
            npb_ro = round(val_ro / bpt_ro, 5)
            npb_pl = round(val_pl / bpt_plain, 5)
            tok_s = round(win_toks / max(dt, 1e-6), 1)
            rec = {
                "step": step,
                "tokens_seen": consumed_tokens,
                "lr": round(lr_val, 7),
                "val_nats_per_byte": npb_ro,
                "val_plain_nats_per_byte": npb_pl,
                "diacritic_gap_npb": round(npb_pl - npb_ro, 5),
                "tok_per_sec": tok_s,
                "elapsed_sec": round(time.perf_counter() - t_all, 2),
            }
            history.append(rec)
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

            selector.maybe_update(base_model, rec)

            (args.out_dir / "anneal_curve.svg").write_text(
                render_anneal_svg(
                    history,
                    f"RAI-100M Identity + Diacritics WSD Annealing (gap {npb_pl_0 - npb_ro_0:.3f} -> {npb_pl - npb_ro:.3f})",
                ),
                encoding="utf-8",
            )
            print(
                f"step {step:4d}/{args.steps} | lr {lr_val:.2e} | val_npb {npb_ro:.5f} "
                f"| plain_npb {npb_pl:.5f} | gap {npb_pl - npb_ro:+.5f} | {tok_s:,.0f} tok/s",
                flush=True,
            )
            t_win = time.perf_counter()
            win_toks = 0

    # Reload exact selected best checkpoint so SHA, metrics, and AFTER probes come from the identical step.
    best_step, best_sha, selected_rec = selector.finalize(base_model, args.steps, device)
    after_probes = run_fact_probes(base_model, tok, device)
    final_rec = history[-1]
    tot_rows = max(1, sum(consumed_rows))
    mix_pct = {
        "general_pct": round(100.0 * consumed_rows[0] / tot_rows, 2),
        "plain_pct": round(100.0 * consumed_rows[1] / tot_rows, 2),
        "identity_pct": round(100.0 * consumed_rows[2] / tot_rows, 2),
    }
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "base_checkpoint_sha256": init_sha,
        "annealed_checkpoint_sha256": best_sha,
        "best_step": best_step,
        "steps": args.steps,
        "anneal_tokens_seen": consumed_tokens,
        "actual_mix_rows": {
            "general": consumed_rows[0],
            "plain": consumed_rows[1],
            "identity": consumed_rows[2],
        },
        "actual_mix_pct": mix_pct,
        "mix": (
            f"{mix_pct['general_pct']:.1f}% general rowiki train.bin + "
            f"{mix_pct['plain_pct']:.1f}% diacritic-stripped train.bin + "
            f"{mix_pct['identity_pct']:.1f}% Romanian core identity (80% diacritics / 20% stripped)"
        ),
        "identity_corpus": identity_meta,
        "plain_train_shard_tokens": int(len(plain_arr)),
        "before": {
            "step": 0,
            "val_nats_per_byte": npb_ro_0,
            "val_plain_nats_per_byte": npb_pl_0,
            "diacritic_gap_npb": round(npb_pl_0 - npb_ro_0, 5),
            "fact_probes": before_probes,
        },
        "after": {
            "step": selected_rec["step"],
            "val_nats_per_byte": selected_rec["val_nats_per_byte"],
            "val_plain_nats_per_byte": selected_rec["val_plain_nats_per_byte"],
            "diacritic_gap_npb": selected_rec["diacritic_gap_npb"],
            "fact_probes": after_probes,
        },
        "final_step_metrics": final_rec,
        "deltas": {
            "val_npb_delta": round(selected_rec["val_nats_per_byte"] - npb_ro_0, 5),
            "val_plain_npb_delta": round(selected_rec["val_plain_nats_per_byte"] - npb_pl_0, 5),
            "diacritic_gap_delta": round(selected_rec["diacritic_gap_npb"] - (npb_pl_0 - npb_ro_0), 5),
            "fact_hits_delta": after_probes["total_hits"] - before_probes["total_hits"],
        },
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
    }
    (args.out_dir / "anneal_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"AFTER  | step={selected_rec['step']} | val_npb={selected_rec['val_nats_per_byte']:.5f} (delta {report['deltas']['val_npb_delta']:+.5f}) "
        f"| plain_npb={selected_rec['val_plain_nats_per_byte']:.5f} (delta {report['deltas']['val_plain_npb_delta']:+.5f}) "
        f"| gap={final_rec['diacritic_gap_npb']:+.5f} "
        f"| facts={after_probes['total_hits']}/{after_probes['total_probes']} "
        f"(ro {after_probes['diacritics_hits']}/{after_probes['per_split_total']}, "
        f"plain {after_probes['plain_hits']}/{after_probes['per_split_total']})",
        flush=True,
    )
    print("ANNEAL_DONE", flush=True)


if __name__ == "__main__":
    main()
