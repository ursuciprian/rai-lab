#!/usr/bin/env python3
"""Download, clean, deduplicate, and tokenize Romanian Wikipedia (CirrusSearch dump).

Source:
  - Wikimedia CirrusSearch dump: rowiki-20251229-cirrussearch-content.json.gz
  - License: CC BY-SA 4.0 / GFDL (https://ro.wikipedia.org/wiki/Wikipedia:Drepturi_de_autor)
  - Zero external parquet/XML deps: uses stdlib gzip/json + numpy + Rust `tokenizers`.

Outputs under `--out-dir`:
  - tokenizer.json        (Rust ByteLevel BPE-32k trained on train split only)
  - train.bin             (uint16 token IDs, contiguous 98% train split)
  - val.bin               (uint16 token IDs, 2% held-out Romanian with diacritics)
  - val_plain.bin         (uint16 token IDs, same held-out val with diacritics stripped)
  - manifest.json         (exact counts, diacritic hygiene, fertility, SHA-256 checksums)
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
import tokenizers.decoders as decoders
import tokenizers.models as models
import tokenizers.pre_tokenizers as pre_tokenizers
import tokenizers.trainers as trainers
from tokenizers import Tokenizer

DUMP_URL = (
    "https://dumps.wikimedia.org/other/cirrussearch/20251229/"
    "rowiki-20251229-cirrussearch-content.json.gz"
)
USER_AGENT = "rai-ro-overnight/0.1 (Romanian AI Initiative local lab)"
CEDILLA_MAP = str.maketrans({"\u015f": "\u0219", "\u015e": "\u0218", "\u0163": "\u021b", "\u0162": "\u021a"})
STRIP_DIACRITICS = str.maketrans("ăâîșțĂÂÎȘȚ", "aaistAAIST")
DIACRITICS = "ăâîșțĂÂÎȘȚ"


def normalize_article(title: str, text: str) -> str:
    body = text.translate(CEDILLA_MAP)
    body = unicodedata.normalize("NFC", body)
    body = body.replace("\u00a0", " ")
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    clean_title = unicodedata.normalize("NFC", title.translate(CEDILLA_MAP)).strip()
    return f"{clean_title}\n\n{body}" if clean_title else body


def download_dump(dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 1_500_000_000:
        print(f"using cached dump: {dest} ({dest.stat().st_size:,} bytes)", flush=True)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".gz.part")
    req = Request(DUMP_URL, headers={"User-Agent": USER_AGENT})
    print(f"downloading {DUMP_URL} -> {dest}", flush=True)
    t0 = time.perf_counter()
    downloaded = 0
    with urlopen(req, timeout=60) as resp, tmp.open("wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            downloaded += len(chunk)
            if downloaded % (200 * 1024 * 1024) == 0:
                print(f"  downloaded {downloaded / (1024**2):.0f} MB ({time.perf_counter() - t0:.1f}s)", flush=True)
    tmp.replace(dest)
    print(f"download complete: {downloaded / (1024**2):.1f} MB in {time.perf_counter() - t0:.1f}s", flush=True)
    return dest


def extract_clean_docs(
    gz_path: Path,
    *,
    max_docs: int = 0,
    min_chars: int = 400,
) -> tuple[list[str], dict[str, Any]]:
    seen_hashes: set[bytes] = set()
    docs: list[str] = []
    raw_seen = 0
    dropped_short = 0
    dropped_dup = 0
    dropped_non_ro = 0
    total_chars = 0
    total_words = 0
    total_diacritics = 0

    t0 = time.perf_counter()
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if '"index"' in line[:20]:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = obj.get("text")
            if not isinstance(text, str):
                continue
            raw_seen += 1
            title = str(obj.get("title") or "")
            cleaned = normalize_article(title, text)
            if len(cleaned) < min_chars:
                dropped_short += 1
                continue
            # Require Romanian diacritics presence (>= 1.5% of alpha chars) to filter stub/foreign lists
            dia_count = sum(cleaned.count(c) for c in DIACRITICS)
            if dia_count / max(1, len(cleaned)) < 0.015:
                dropped_non_ro += 1
                continue
            h = hashlib.blake2b(cleaned.casefold().encode("utf-8"), digest_size=16).digest()
            if h in seen_hashes:
                dropped_dup += 1
                continue
            seen_hashes.add(h)
            docs.append(cleaned)
            total_chars += len(cleaned)
            total_words += len(cleaned.split())
            total_diacritics += dia_count
            if max_docs > 0 and len(docs) >= max_docs:
                break
            if len(docs) % 50000 == 0:
                print(f"  cleaned {len(docs):,} docs ({total_chars / 1e6:.1f}M chars, {time.perf_counter() - t0:.1f}s)", flush=True)

    stats = {
        "raw_articles_seen": raw_seen,
        "dropped_short": dropped_short,
        "dropped_low_diacritics": dropped_non_ro,
        "dropped_duplicates": dropped_dup,
        "kept_documents": len(docs),
        "total_characters": total_chars,
        "total_words": total_words,
        "total_diacritics": total_diacritics,
        "extract_seconds": round(time.perf_counter() - t0, 2),
    }
    return docs, stats


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_prepared_cache(
    out_dir: Path,
    *,
    dump_path: Path,
    vocab_size: int,
    max_docs: int,
    val_fraction: float,
    seed: int,
) -> bool:
    """Return True only when manifest, tokenizer, and all uint16 shards match requested config and digests."""
    manifest_path = out_dir / "manifest.json"
    tok_path = out_dir / "tokenizer.json"
    required = [manifest_path, tok_path, out_dir / "train.bin", out_dir / "val.bin", out_dir / "val_plain.bin"]
    if not all(p.is_file() and p.stat().st_size > 0 for p in required):
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False

    cfg = manifest.get("prepare_config")
    if not isinstance(cfg, dict):
        return False
    if (
        cfg.get("vocab_size") != vocab_size
        or cfg.get("max_docs") != max_docs
        or cfg.get("val_fraction") != val_fraction
        or cfg.get("seed") != seed
        or cfg.get("dump_name") != dump_path.name
    ):
        return False
    if not dump_path.is_file() or dump_path.stat().st_size == 0:
        return False
    dump_sha256 = cfg.get("dump_sha256")
    if not isinstance(dump_sha256, str) or len(dump_sha256) != 64:
        return False
    if cfg.get("dump_size_bytes") != dump_path.stat().st_size:
        return False
    if _sha256_file(dump_path) != dump_sha256:
        return False

    tok_meta = manifest.get("tokenizer")
    if not isinstance(tok_meta, dict) or not tok_meta.get("sha256"):
        return False
    if _sha256_file(tok_path) != tok_meta["sha256"]:
        return False
    try:
        tok = Tokenizer.from_file(str(tok_path))
    except Exception:
        return False
    if tok.get_vocab_size() != int(tok_meta.get("vocab_size", -1)):
        return False

    for split in ("train", "val", "val_plain"):
        sm = manifest.get(split)
        if not isinstance(sm, dict) or not sm.get("sha256"):
            return False
        shard = out_dir / f"{split}.bin"
        if shard.stat().st_size != int(sm.get("tokens", -1)) * 2:
            return False
        if _sha256_file(shard) != sm["sha256"]:
            return False
    return True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--dump-path", type=Path, default=Path("/data/rowiki-20251229-cirrussearch-content.json.gz"))
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--max-docs", type=int, default=0, help="0 = full Romanian Wikipedia")
    p.add_argument("--val-fraction", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.json"
    if validate_prepared_cache(
        args.out_dir,
        dump_path=args.dump_path,
        vocab_size=args.vocab_size,
        max_docs=args.max_docs,
        val_fraction=args.val_fraction,
        seed=args.seed,
    ):
        print(f"dataset already prepared at {args.out_dir}", flush=True)
        return

    gz = download_dump(args.dump_path)
    docs, extract_stats = extract_clean_docs(gz, max_docs=args.max_docs)
    if len(docs) < 50:
        raise RuntimeError(f"Too few clean documents extracted: {len(docs)}")

    rng = random.Random(args.seed)
    rng.shuffle(docs)
    val_n = max(10, min(4000, int(len(docs) * args.val_fraction)))
    val_docs = docs[:val_n]
    train_docs = docs[val_n:]
    print(f"split: {len(train_docs):,} train docs / {len(val_docs):,} val docs", flush=True)

    # Train Rust ByteLevel BPE-32k on train split (with 5% diacritic-stripped mix for robustness)
    def tok_iter():
        for i, doc in enumerate(train_docs):
            yield doc
            if i % 20 == 0:
                yield doc.translate(STRIP_DIACRITICS)

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    t0 = time.perf_counter()
    tok.train_from_iterator(tok_iter(), trainer=trainer)
    tok_sec = round(time.perf_counter() - t0, 2)
    tok_path = args.out_dir / "tokenizer.json"
    tok.save(str(tok_path))
    eos_id = tok.token_to_id("<|endoftext|>")
    assert eos_id is not None and tok.get_vocab_size() <= 65535
    print(f"trained Rust BPE-{tok.get_vocab_size()} in {tok_sec}s", flush=True)

    def encode_split(split_docs: list[str], out_bin: Path, strip: bool = False) -> dict[str, Any]:
        t_enc = time.perf_counter()
        total_toks = 0
        total_bytes = 0
        total_words = 0
        h = hashlib.sha256()
        with out_bin.open("wb") as fh:
            batch_size = 1024
            for i in range(0, len(split_docs), batch_size):
                batch = [
                    d.translate(STRIP_DIACRITICS) if strip else d
                    for d in split_docs[i : i + batch_size]
                ]
                for s in batch:
                    total_bytes += len(s.encode("utf-8"))
                    total_words += len(s.split())
                encs = tok.encode_batch(batch)
                flat: list[int] = []
                for e in encs:
                    flat.extend(e.ids)
                    flat.append(eos_id)
                arr = np.asarray(flat, dtype=np.uint16)
                raw = arr.tobytes()
                fh.write(raw)
                h.update(raw)
                total_toks += len(arr)
        return {
            "path": str(out_bin),
            "tokens": total_toks,
            "utf8_bytes": total_bytes,
            "words": total_words,
            "tokens_per_word": round(total_toks / max(1, total_words), 3),
            "bytes_per_token": round(total_bytes / max(1, total_toks), 3),
            "sha256": h.hexdigest(),
            "encode_sec": round(time.perf_counter() - t_enc, 2),
        }

    train_meta = encode_split(train_docs, args.out_dir / "train.bin", strip=False)
    val_meta = encode_split(val_docs, args.out_dir / "val.bin", strip=False)
    val_plain_meta = encode_split(val_docs, args.out_dir / "val_plain.bin", strip=True)

    manifest = {
        "source_url": DUMP_URL,
        "license": "CC BY-SA 4.0 / GFDL (Romanian Wikipedia 2025-12-29 CirrusSearch dump)",
        "prepare_config": {
            "dump_name": gz.name,
            "dump_size_bytes": gz.stat().st_size,
            "dump_sha256": _sha256_file(gz),
            "vocab_size": args.vocab_size,
            "max_docs": args.max_docs,
            "val_fraction": args.val_fraction,
            "seed": args.seed,
        },
        "extract": extract_stats,
        "tokenizer": {
            "path": str(tok_path),
            "vocab_size": tok.get_vocab_size(),
            "eos_id": eos_id,
            "train_sec": tok_sec,
            "sha256": _sha256_file(tok_path),
            "diacritic_strip_delta_pct": round(
                ((val_plain_meta["tokens"] - val_meta["tokens"]) / max(1, val_meta["tokens"])) * 100.0,
                2,
            ),
        },
        "train": train_meta,
        "val": val_meta,
        "val_plain": val_plain_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
