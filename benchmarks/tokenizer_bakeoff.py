#!/usr/bin/env python3
"""Romanian tokenizer fertility & diacritics-drift bake-off (G2 Sprint 01).

Compares:
  - Raw UTF-8 bytes (256)
  - Custom Rust ByteLevel BPE-32k (Hugging Face `tokenizers`)
  - Custom Rust ByteLevel BPE-16k (Hugging Face `tokenizers`)
  - Pretrained cached tokenizers on dgx-01 (Qwen4-35B-A3B, DeepSeek-V4.1-Flash)

Metrics reported on held-out Romanian text WITH and WITHOUT diacritics:
  - Fertility (tokens / word)
  - Compression (UTF-8 bytes / token)
  - Diacritic stripping drift (% token count change when removing ă â î ș ț)
  - Exact roundtrip check
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import tokenizers.decoders as decoders
import tokenizers.models as models
import tokenizers.pre_tokenizers as pre_tokenizers
import tokenizers.trainers as trainers
from tokenizers import Tokenizer

STRIP_DIACRITICS = str.maketrans("ăâîșțĂÂÎȘȚ", "aaistAAIST")

MODERN_RO_PROBES = [
    "Trenul spre Deva sosește la 07:42 și pleacă la 07:51. Când pleacă trenul spre Deva?",
    "România dezvoltă un model lingvistic deschis, antrenat transparent pe texte cu licență clară și evaluat independent.",
    "Întreprinderile mici și mijlocii pot accesa resurse de calcul prin EuroHPC pentru cercetare aplicată în inteligență artificială.",
    "Diferența dintre ș/ț cu virgulă dedesubt și sedilă veche afectează tokenizarea și acuratețea răspunsurilor.",
    "La ședința comunității de luni, 4 ianuarie, grupurile de lucru prezintă arhitectura, strategia de date și evaluarea.",
]


def eval_tokenizer(name: str, encode_fn, decode_fn, eval_texts: list[str], vocab_size: int, train_sec: float | None = None) -> dict[str, Any]:
    joined_ro = "\n".join(eval_texts)
    joined_plain = joined_ro.translate(STRIP_DIACRITICS)
    words_ro = len(joined_ro.split())
    bytes_ro = len(joined_ro.encode("utf-8"))
    bytes_plain = len(joined_plain.encode("utf-8"))

    ids_ro = encode_fn(joined_ro)
    ids_plain = encode_fn(joined_plain)
    roundtrip_ok = decode_fn(encode_fn(MODERN_RO_PROBES[0])) == MODERN_RO_PROBES[0]

    fert_ro = len(ids_ro) / words_ro
    fert_plain = len(ids_plain) / words_ro
    drift_pct = ((len(ids_plain) - len(ids_ro)) / max(1, len(ids_ro))) * 100.0

    # Also measure on the 5 modern Romanian probes specifically
    m_ro = "\n".join(MODERN_RO_PROBES)
    m_plain = m_ro.translate(STRIP_DIACRITICS)
    m_words = len(m_ro.split())
    m_ids_ro = encode_fn(m_ro)
    m_ids_plain = encode_fn(m_plain)

    return {
        "tokenizer": name,
        "vocab_size": vocab_size,
        "train_sec": round(train_sec, 3) if train_sec is not None else None,
        "heldout_tokens_ro": len(ids_ro),
        "heldout_fertility_ro": round(fert_ro, 3),
        "heldout_fertility_plain": round(fert_plain, 3),
        "heldout_bytes_per_tok_ro": round(bytes_ro / len(ids_ro), 3),
        "heldout_bytes_per_tok_plain": round(bytes_plain / len(ids_plain), 3),
        "diacritic_strip_delta_pct": round(drift_pct, 2),
        "modern_ro_tokens": len(m_ids_ro),
        "modern_ro_fertility": round(len(m_ids_ro) / m_words, 3),
        "modern_plain_tokens": len(m_ids_plain),
        "roundtrip_ok": roundtrip_ok,
    }


def train_rust_bpe(train_texts: list[str], vocab_size: int) -> tuple[Tokenizer, float]:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    t0 = time.perf_counter()
    tok.train_from_iterator(train_texts, trainer=trainer)
    return tok, time.perf_counter() - t0


def find_cached_tokenizer(hf_root: Path, pattern: str) -> Path | None:
    matches = sorted(hf_root.glob(f"{pattern}/snapshots/*/tokenizer.json"))
    return matches[-1] if matches else None


def main() -> None:
    corpus_path = Path("/w/data/raw/creanga_wikisource.jsonl")
    docs = [json.loads(line)["text"] for line in corpus_path.read_text(encoding="utf-8").splitlines()]
    split = int(len(docs) * 0.9)
    train_docs, val_docs = docs[:split], docs[split:]

    results: list[dict[str, Any]] = []
    # 1. Raw UTF-8 bytes
    results.append(
        eval_tokenizer(
            "utf8-bytes (baseline)",
            lambda s: list(s.encode("utf-8")),
            lambda ids: bytes(ids).decode("utf-8", errors="replace"),
            val_docs,
            vocab_size=256,
        )
    )

    # 2. Custom Rust ByteLevel BPE trained on Romanian train split
    for vsize in (16384, 32768):
        tok, dt = train_rust_bpe(train_docs, vocab_size=vsize)
        results.append(
            eval_tokenizer(
                f"rust-byte-bpe-{vsize // 1024}k (trained on Creangă RO)",
                lambda s, t=tok: t.encode(s).ids,
                lambda ids, t=tok: t.decode(ids),
                val_docs,
                vocab_size=tok.get_vocab_size(),
                train_sec=dt,
            )
        )

    # 3. Cached pretrained tokenizers on dgx-01
    hf_hub = Path("/hf_cache")
    for label, glob_pat in (
        ("Qwen4-35B-A3B (cached)", "models--local-inference-lab--Qwen4-35B-A3B-NVFP4"),
        ("DeepSeek-V4.1-Flash (cached)", "models--PixelML--DeepSeek-V4.1-Flash-1214-EXL3-3bpw"),
    ):
        tj = find_cached_tokenizer(hf_hub, glob_pat)
        if tj is not None:
            tok = Tokenizer.from_file(str(tj))
            results.append(
                eval_tokenizer(
                    label,
                    lambda s, t=tok: t.encode(s).ids,
                    lambda ids, t=tok: t.decode(ids),
                    val_docs,
                    vocab_size=tok.get_vocab_size(),
                )
            )

    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
