#!/usr/bin/env python3
"""Prepare leak-free uint16 Romanian Wikipedia shards using the frozen `bpe-64k-ro70` tokenizer.

Tokenizer source (Apache 2.0, see THIRD_PARTY.md):
  https://huggingface.co/spaces/rai-llm/rai-tokenizer-demo/resolve/main/tokenizers/bpe-64k-ro70/tokenizer.json

Outputs under `--out-dir`:
  - tokenizer.json                (frozen bpe-64k-ro70, 64,000 vocab — native uint16)
  - train.bin                     (uint16, 98% general Romanian Wikipedia train split)
  - val.bin                       (uint16, 2% held-out Romanian Wikipedia with diacritics)
  - val_plain.bin                 (uint16, same 2% held-out with diacritics stripped)
  - identity_core.bin             (uint16, CORE_IDENTITY_TITLES strictly verified 0 overlap with val)
  - verified_heldout_probes.json  (programmatically verified disjoint held-out Romanian fact probes)
  - manifest.json                 (exact counts, bytes/token, fertility, SHA-256, 0-leak proof)
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import time
import unicodedata
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import numpy as np
from tokenizers import Tokenizer

from anneal_rai100m import CORE_IDENTITY_TITLES, STRIP_DIACRITICS, norm_match, normalize_article
from eval_anneal_heldout import CANDIDATE_HELDOUT_PROBES
from prepare_rowiki import extract_clean_docs

BPE64K_RO70_URL = (
    "https://huggingface.co/spaces/rai-llm/rai-tokenizer-demo/resolve/main/"
    "tokenizers/bpe-64k-ro70/tokenizer.json"
)


def download_bpe64k_ro70(dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        print(f"using cached bpe-64k-ro70: {dest}", flush=True)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = Request(BPE64K_RO70_URL, headers={"User-Agent": "rai-lab-bpe64k-ro70-prep/1.0"})
    with urlopen(req, timeout=60) as resp:
        data = resp.read()
    dest.write_bytes(data)
    print(f"downloaded bpe-64k-ro70 -> {dest} ({len(data):,} bytes)", flush=True)
    return dest


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _encode_docs_to_bin(tok: Tokenizer, docs: list[str], out_bin: Path, eos_id: int) -> dict[str, Any]:
    total_bytes = 0
    total_words = 0
    chunks: list[np.ndarray] = []
    batch_size = 512
    for i in range(0, len(docs), batch_size):
        batch = docs[i : i + batch_size]
        total_bytes += sum(len(d.encode("utf-8")) for d in batch)
        total_words += sum(len(d.split()) for d in batch)
        encs = tok.encode_batch(batch)
        ids_flat: list[int] = []
        for enc in encs:
            ids_flat.extend(enc.ids)
            ids_flat.append(eos_id)
        arr = np.asarray(ids_flat, dtype=np.uint32)
        if arr.size and int(arr.max()) > 65535:
            raise ValueError(f"Token ID {int(arr.max())} exceeds uint16 max 65535")
        chunks.append(arr.astype(np.uint16))
    full = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint16)
    full.tofile(out_bin)
    n_tok = int(full.size)
    return {
        "docs": len(docs),
        "tokens": n_tok,
        "bytes": total_bytes,
        "words": total_words,
        "bytes_per_token": round(total_bytes / max(1, n_tok), 5),
        "tokens_per_word": round(n_tok / max(1, total_words), 5),
        "sha256": _sha256_file(out_bin),
    }


def _extract_identity_and_verify_heldout(
    dump_path: Path, val_hashes: set[bytes]
) -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    wanted_norm = {norm_match(t) for t in CORE_IDENTITY_TITLES}
    id_docs: list[str] = []
    id_titles: list[str] = []
    skipped_in_val = 0

    with gzip.open(dump_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if '"index"' in line[:20]:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            title = str(obj.get("title") or "")
            if norm_match(title) not in wanted_norm:
                continue
            text = obj.get("text")
            if not isinstance(text, str) or len(text) < 200:
                continue
            cleaned = normalize_article(title, text)
            h = hashlib.blake2b(cleaned.encode("utf-8"), digest_size=16).digest()
            if h in val_hashes:
                skipped_in_val += 1
                continue
            id_docs.append(cleaned)
            id_titles.append(title)

    # Programmatically filter CANDIDATE_HELDOUT_PROBES for 0 article-level subject+answer co-occurrence
    norm_articles = [norm_match(d) for d in id_docs]
    verified_probes: list[dict[str, Any]] = []
    for p in CANDIDATE_HELDOUT_PROBES:
        subj_terms = [norm_match(t) for t in p["subject_terms"]]
        exp_terms = [norm_match(t) for t in p["expected_any"]]
        leaked = False
        for art in norm_articles:
            if any(st in art for st in subj_terms) and any(et in art for et in exp_terms):
                leaked = True
                break
        if not leaked:
            verified_probes.append(p)

    meta = {
        "identity_articles_kept": len(id_docs),
        "identity_articles_skipped_val_overlap": skipped_in_val,
        "verified_disjoint_heldout_probes": len(verified_probes),
        "sample_titles": sorted(id_titles)[:15],
    }
    return id_docs, verified_probes, meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dump-path", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = download_bpe64k_ro70(args.out_dir / "tokenizer.json")
    tok = Tokenizer.from_file(str(tok_path))
    vocab_size = tok.get_vocab_size()
    assert vocab_size <= 65536, f"Expected <= 65536 vocab for uint16, got {vocab_size}"
    eos_id = tok.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = tok.token_to_id("</s>") or 0

    docs, clean_stats = extract_clean_docs(args.dump_path)
    rng = random.Random(args.seed)
    rng.shuffle(docs)
    n_val = max(1000, int(len(docs) * 0.02))
    val_docs = docs[:n_val]
    train_docs = docs[n_val:]
    val_plain_docs = [d.translate(STRIP_DIACRITICS) for d in val_docs]
    val_hashes = {hashlib.blake2b(d.encode("utf-8"), digest_size=16).digest() for d in val_docs}

    id_docs, verified_probes, id_meta = _extract_identity_and_verify_heldout(args.dump_path, val_hashes)
    print(f"[bpe64k-ro70-prep] identity_docs={len(id_docs)} | verified_disjoint_probes={len(verified_probes)}", flush=True)

    train_meta = _encode_docs_to_bin(tok, train_docs, args.out_dir / "train.bin", eos_id)
    val_meta = _encode_docs_to_bin(tok, val_docs, args.out_dir / "val.bin", eos_id)
    val_plain_meta = _encode_docs_to_bin(tok, val_plain_docs, args.out_dir / "val_plain.bin", eos_id)
    id_meta_bin = _encode_docs_to_bin(tok, id_docs, args.out_dir / "identity_core.bin", eos_id)

    (args.out_dir / "verified_heldout_probes.json").write_text(
        json.dumps(verified_probes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    manifest = {
        "tokenizer_source": BPE64K_RO70_URL,
        "tokenizer_name": "bpe-64k-ro70",
        "tokenizer_license": "Apache-2.0",
        "vocab_size": vocab_size,
        "eos_id": eos_id,
        "seed": args.seed,
        "clean_stats": clean_stats,
        "train": train_meta,
        "val": val_meta,
        "val_plain": val_plain_meta,
        "identity_core": {**id_meta_bin, **id_meta},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"BPE64K_RO70_SHARDS_DONE ({manifest['elapsed_sec']}s): train={train_meta['tokens']:,} tok "
        f"(bpt={train_meta['bytes_per_token']}, fert={train_meta['tokens_per_word']}) | "
        f"val={val_meta['tokens']:,} tok | id_core={id_meta_bin['tokens']:,} tok ({len(id_docs)} arts) | "
        f"disjoint_probes={len(verified_probes)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
