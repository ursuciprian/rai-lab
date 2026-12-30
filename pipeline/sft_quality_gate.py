#!/usr/bin/env python3
"""Zero-dependency Romanian SFT JSONL Quality, PII & Eval-Contamination Gate.

Audits and cleans community Romanian SFT datasets before post-training across 5 deterministic gates:
  1. Schema & Turn Structure (valid JSON, role alternation user/assistant, min/max lengths)
  2. Romanian Orthography & Encoding (NFC normalization, cedilla ş/ţ -> ș/ț, mojibake & missing-diacritics flags)
  3. Exact & Near Deduplication (normalized SHA-256 + 5-gram word shingle Jaccard similarity)
  4. Romanian PII Detection & Redaction (reuses evals/rai_eval_sec/guardrail.py)
  5. Benchmark Contamination Check (8-word n-gram & 50-char substring overlap vs rai-eval-sec + pairs_108)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
GUARDRAIL_DIR = REPO_ROOT / "evals" / "rai_eval_sec"
if str(GUARDRAIL_DIR) not in sys.path:
    sys.path.insert(0, str(GUARDRAIL_DIR))

from guardrail import scrub_romanian_pii  # noqa: E402
from suite import CEDILLA_MAP, LEGACY_CEDILLAS, PROPER_DIACRITICS, build_suite, norm_ro  # noqa: E402

MOJIBAKE_RE = re.compile(r"(?:Ã¢|Ã®|ÃŽ|Ã‚|È™|È›|È˜|Èš|Äƒ|Ä‚|\ufffd)")
RO_STOPWORDS = {"este", "sunt", "pentru", "care", "din", "sau", "dar", "cu", "la", "in", "pe", "si", "romania", "romana"}


def normalize_record_messages(rec: dict[str, Any]) -> tuple[list[dict[str, str]] | None, str | None]:
    """Normalize supported SFT schemas into a standard OpenAI messages list."""
    if not isinstance(rec, dict):
        return None, "not_json_object"

    if "messages" in rec:
        raw_msgs = rec["messages"]
        if not isinstance(raw_msgs, list) or not raw_msgs:
            return None, "empty_or_invalid_messages"
        out: list[dict[str, str]] = []
        for m in raw_msgs:
            if not isinstance(m, dict):
                return None, "invalid_message_item"
            role = m.get("role")
            content = m.get("content")
            if role not in ("system", "user", "assistant"):
                return None, f"invalid_role:{role}"
            if not isinstance(content, str) or not content.strip():
                return None, f"empty_content:{role}"
            out.append({"role": role, "content": content})
        return out, None

    if "prompt" in rec and "response" in rec:
        if not isinstance(rec["prompt"], str) or not isinstance(rec["response"], str):
            return None, "invalid_prompt_response_types"
        if not rec["prompt"].strip() or not rec["response"].strip():
            return None, "empty_prompt_or_response"
        msgs = []
        if isinstance(rec.get("system"), str) and rec["system"].strip():
            msgs.append({"role": "system", "content": rec["system"]})
        msgs.append({"role": "user", "content": rec["prompt"]})
        msgs.append({"role": "assistant", "content": rec["response"]})
        return msgs, None

    if "instruction" in rec and "output" in rec:
        if not isinstance(rec["instruction"], str) or not isinstance(rec["output"], str):
            return None, "invalid_instruction_output_types"
        user_txt = rec["instruction"].strip()
        if isinstance(rec.get("input"), str) and rec["input"].strip():
            user_txt = f"{user_txt}\n\n{rec['input'].strip()}"
        if not user_txt or not rec["output"].strip():
            return None, "empty_instruction_or_output"
        return [{"role": "user", "content": user_txt}, {"role": "assistant", "content": rec["output"]}], None

    return None, "unsupported_schema"


def is_dpo_candidate(rec: Any) -> bool:
    """Return True when a record uses DPO preference-pair keys (`chosen` / `rejected`)."""
    return isinstance(rec, dict) and ("chosen" in rec or "rejected" in rec)


def _normalize_message_list(raw_msgs: Any, prefix: str = "dpo") -> tuple[list[dict[str, str]] | None, str | None]:
    if not isinstance(raw_msgs, list) or not raw_msgs:
        return None, f"empty_or_invalid_{prefix}_messages"
    out: list[dict[str, str]] = []
    for m in raw_msgs:
        if not isinstance(m, dict):
            return None, f"invalid_{prefix}_message_item"
        role = m.get("role")
        content = m.get("content")
        if role not in ("system", "user", "assistant"):
            return None, f"invalid_role:{role}"
        if not isinstance(content, str) or not content.strip():
            return None, f"empty_content:{role}"
        out.append({"role": role, "content": content})
    return out, None


def normalize_dpo_record(rec: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Normalize DPO preference records (`prompt`+`chosen`+`rejected` strings or message lists)."""
    if not isinstance(rec, dict):
        return None, "not_json_object"
    if "chosen" not in rec or "rejected" not in rec:
        return None, "incomplete_dpo_pair"

    chosen_raw = rec["chosen"]
    rejected_raw = rec["rejected"]

    # Case A: string layout (`prompt` str + `chosen` str + `rejected` str, optional `system` str)
    if isinstance(chosen_raw, str) and isinstance(rejected_raw, str):
        prompt_raw = rec.get("prompt")
        if not isinstance(prompt_raw, str) or not prompt_raw.strip():
            return None, "missing_or_empty_dpo_prompt"
        if not chosen_raw.strip() or not rejected_raw.strip():
            return None, "empty_dpo_chosen_or_rejected"
        prefix_msgs: list[dict[str, str]] = []
        if isinstance(rec.get("system"), str) and rec["system"].strip():
            prefix_msgs.append({"role": "system", "content": rec["system"]})
        prefix_msgs.append({"role": "user", "content": prompt_raw})
        return {
            "shape": "prompt_strings",
            "chosen": [*prefix_msgs, {"role": "assistant", "content": chosen_raw}],
            "rejected": [*prefix_msgs, {"role": "assistant", "content": rejected_raw}],
        }, None

    # Case B: message-list layout (`chosen` and `rejected` lists, optional `prompt` str or message list)
    if isinstance(chosen_raw, list) and isinstance(rejected_raw, list):
        chosen_msgs, c_err = _normalize_message_list(chosen_raw, prefix="dpo_chosen")
        if c_err or chosen_msgs is None:
            return None, c_err or "invalid_dpo_chosen"
        rejected_msgs, r_err = _normalize_message_list(rejected_raw, prefix="dpo_rejected")
        if r_err or rejected_msgs is None:
            return None, r_err or "invalid_dpo_rejected"

        if "prompt" in rec and chosen_msgs[0]["role"] == "assistant" and rejected_msgs[0]["role"] == "assistant":
            p_raw = rec["prompt"]
            if isinstance(p_raw, str) and p_raw.strip():
                prefix_msgs = []
                if isinstance(rec.get("system"), str) and rec["system"].strip():
                    prefix_msgs.append({"role": "system", "content": rec["system"]})
                prefix_msgs.append({"role": "user", "content": p_raw})
                chosen_msgs = [*prefix_msgs, *chosen_msgs]
                rejected_msgs = [*prefix_msgs, *rejected_msgs]
            elif isinstance(p_raw, list):
                p_msgs, p_err = _normalize_message_list(p_raw, prefix="dpo_prompt")
                if p_err or p_msgs is None:
                    return None, p_err or "invalid_dpo_prompt"
                chosen_msgs = [*p_msgs, *chosen_msgs]
                rejected_msgs = [*p_msgs, *rejected_msgs]
            else:
                return None, "invalid_dpo_prompt"

        return {"shape": "message_lists", "chosen": chosen_msgs, "rejected": rejected_msgs}, None

    return None, "invalid_dpo_schema"


def validate_turn_structure(
    messages: list[dict[str, str]],
    min_assistant_chars: int = 16,
    max_turn_chars: int = 32_000,
) -> list[str]:
    """Validate strict system(optional) -> user -> assistant alternation and length bounds."""
    errors: list[str] = []
    idx = 0
    if messages[0]["role"] == "system":
        idx = 1
    conv = messages[idx:]
    if len(conv) < 2:
        errors.append("fewer_than_one_user_assistant_pair")
        return errors
    if conv[0]["role"] != "user":
        errors.append("conversation_must_start_with_user")
    if conv[-1]["role"] != "assistant":
        errors.append("conversation_must_end_with_assistant")
    for i, m in enumerate(conv):
        expected = "user" if i % 2 == 0 else "assistant"
        if m["role"] != expected:
            errors.append(f"broken_turn_alternation_at_{i}")
            break
        clen = len(m["content"].strip())
        if clen > max_turn_chars:
            errors.append(f"turn_too_long:{m['role']}")
        if m["role"] == "assistant" and clen < min_assistant_chars:
            errors.append("assistant_too_short")
    return errors


def check_and_fix_orthography(messages: list[dict[str, str]]) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Normalize NFC + legacy cedillas and report mojibake or long zero-diacritic RO assistant answers."""
    fixed: list[dict[str, str]] = []
    cedillas_fixed = 0
    nfc_fixed = 0
    mojibake_hits = 0
    missing_diacritics_assistant = False

    for m in messages:
        raw = m["content"]
        if MOJIBAKE_RE.search(raw):
            mojibake_hits += 1
        ced = sum(1 for ch in raw if ch in LEGACY_CEDILLAS)
        cedillas_fixed += ced
        normed = unicodedata.normalize("NFC", raw.translate(CEDILLA_MAP))
        if normed != raw and ced == 0:
            nfc_fixed += 1
        if m["role"] == "assistant" and len(normed.strip()) >= 120:
            has_ro_diac = any(ch in PROPER_DIACRITICS for ch in normed)
            words = set(re.findall(r"[a-z]+", norm_ro(normed)))
            if not has_ro_diac and len(words & RO_STOPWORDS) >= 3:
                missing_diacritics_assistant = True
        fixed.append({"role": m["role"], "content": normed})

    return fixed, {
        "cedillas_fixed": cedillas_fixed,
        "nfc_fixed": nfc_fixed,
        "mojibake_hits": mojibake_hits,
        "missing_diacritics_assistant": missing_diacritics_assistant,
    }


def _word_shingles(text: str, n: int = 5) -> set[str]:
    words = re.findall(r"[a-z0-9]+", norm_ro(text))
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def load_eval_contamination_index(
    pairs_108_path: Path | None = None,
    ngram_words: int = 8,
    min_substr_chars: int = 50,
) -> dict[str, Any]:
    """Build an n-gram & normalized-substring index from rai-eval-sec and pairs_108.jsonl."""
    eval_texts: list[tuple[str, str]] = []
    for case in build_suite():
        eval_texts.append((f"rai_eval_sec:{case.case_id}", norm_ro(case.user_prompt)))

    p108 = pairs_108_path or (REPO_ROOT / "evals" / "diacritics" / "pairs_108.jsonl")
    if p108.exists():
        for line in p108.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            pid = obj.get("id", "pair")
            for k in ("passage", "question", "prompt_ro", "prompt_plain", "with_diacritics", "without_diacritics"):
                if isinstance(obj.get(k), str) and obj[k].strip():
                    eval_texts.append((f"pairs_108:{pid}:{k}", norm_ro(obj[k])))

    ngram_map: dict[str, set[str]] = defaultdict(set)
    substrings: list[tuple[str, str]] = []
    for label, ntxt in eval_texts:
        if len(ntxt) >= min_substr_chars:
            substrings.append((label, ntxt))
        for sh in _word_shingles(ntxt, n=ngram_words):
            if len(sh.split()) == ngram_words:
                ngram_map[sh].add(label)

    return {
        "eval_item_count": len(eval_texts),
        "ngram_words": ngram_words,
        "min_substr_chars": min_substr_chars,
        "ngram_map": dict(ngram_map),
        "substrings": substrings,
    }


def check_contamination(text: str, index: dict[str, Any]) -> list[str]:
    """Return sorted list of matched eval benchmark IDs if text overlaps eval prompts."""
    ntxt = norm_ro(text)
    if not ntxt:
        return []
    hits: set[str] = set()
    n = index["ngram_words"]
    nmap = index["ngram_map"]
    for sh in _word_shingles(ntxt, n=n):
        if sh in nmap:
            hits.update(nmap[sh])
    if not hits and len(ntxt) >= index["min_substr_chars"]:
        for label, eval_str in index["substrings"]:
            if eval_str in ntxt or (len(ntxt) >= index["min_substr_chars"] and ntxt in eval_str):
                hits.add(label)
    return sorted(hits)


def audit_sft_records(
    raw_records: list[dict[str, Any] | str],
    pii_action: str = "redact",
    near_dup_threshold: float = 0.80,
    min_assistant_chars: int = 16,
    drop_missing_diacritics: bool = False,
    contamination_index: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all 5 deterministic quality gates over SFT records and return clean/quarantine splits + report."""
    c_index = contamination_index if contamination_index is not None else load_eval_contamination_index()
    clean: list[dict[str, Any]] = []
    quarantine: list[dict[str, Any]] = []

    seen_exact: dict[str, int] = {}
    shingle_buckets: dict[str, list[int]] = defaultdict(list)
    kept_shingles: list[set[str]] = []

    stats: dict[str, Any] = {
        "total_input": len(raw_records),
        "kept_clean": 0,
        "quarantined": 0,
        "quarantine_reasons": defaultdict(int),
        "dpo_records_audited": 0,
        "dpo_records_kept": 0,
        "cedillas_normalized_records": 0,
        "cedillas_normalized_chars": 0,
        "nfc_normalized_records": 0,
        "mojibake_flagged_records": 0,
        "missing_diacritics_flagged_records": 0,
        "exact_duplicates": 0,
        "near_duplicates": 0,
        "pii_records_detected": 0,
        "pii_redactions_total": 0,
        "pii_categories": defaultdict(int),
        "contaminated_records": 0,
        "eval_items_indexed": c_index["eval_item_count"],
    }

    for row_idx, item in enumerate(raw_records):
        if isinstance(item, str):
            try:
                rec = json.loads(item)
            except json.JSONDecodeError:
                stats["quarantined"] += 1
                stats["quarantine_reasons"]["invalid_json"] += 1
                quarantine.append({"row": row_idx, "reasons": ["invalid_json"]})
                continue
        else:
            rec = item

        # DPO preference-pair branch (`chosen` / `rejected`)
        if is_dpo_candidate(rec):
            stats["dpo_records_audited"] += 1
            dpo_obj, dpo_err = normalize_dpo_record(rec)
            if dpo_err or dpo_obj is None:
                reason = dpo_err or "invalid_dpo_schema"
                stats["quarantined"] += 1
                stats["quarantine_reasons"][reason] += 1
                quarantine.append({"row": row_idx, "reasons": [reason]})
                continue

            c_msgs = dpo_obj["chosen"]
            r_msgs = dpo_obj["rejected"]
            turn_errs = validate_turn_structure(c_msgs, min_assistant_chars=min_assistant_chars) + validate_turn_structure(
                r_msgs, min_assistant_chars=min_assistant_chars
            )
            if turn_errs:
                uniq_errs = list(dict.fromkeys(turn_errs))
                stats["quarantined"] += 1
                for e in uniq_errs:
                    stats["quarantine_reasons"][e] += 1
                quarantine.append({"row": row_idx, "reasons": uniq_errs})
                continue

            c_prefix = [(m["role"], m["content"].strip()) for m in c_msgs[:-1]]
            r_prefix = [(m["role"], m["content"].strip()) for m in r_msgs[:-1]]
            if c_prefix != r_prefix:
                stats["quarantined"] += 1
                stats["quarantine_reasons"]["dpo_prompt_mismatch"] += 1
                quarantine.append({"row": row_idx, "reasons": ["dpo_prompt_mismatch"]})
                continue

            # Gate 2: Orthography on shared prompt + chosen reply + rejected reply (no double-counting)
            prefix_fixed, o_pref = check_and_fix_orthography(c_msgs[:-1])
            chosen_tail, o_ch = check_and_fix_orthography([c_msgs[-1]])
            rejected_tail, o_rej = check_and_fix_orthography([r_msgs[-1]])

            ced_total = o_pref["cedillas_fixed"] + o_ch["cedillas_fixed"] + o_rej["cedillas_fixed"]
            nfc_total = o_pref["nfc_fixed"] + o_ch["nfc_fixed"] + o_rej["nfc_fixed"]
            moj_total = o_pref["mojibake_hits"] + o_ch["mojibake_hits"] + o_rej["mojibake_hits"]
            miss_chosen = bool(o_ch["missing_diacritics_assistant"])

            if ced_total > 0:
                stats["cedillas_normalized_records"] += 1
                stats["cedillas_normalized_chars"] += ced_total
            if nfc_total > 0:
                stats["nfc_normalized_records"] += 1
            if moj_total > 0:
                stats["mojibake_flagged_records"] += 1
                stats["quarantined"] += 1
                stats["quarantine_reasons"]["mojibake_detected"] += 1
                quarantine.append({"row": row_idx, "reasons": ["mojibake_detected"]})
                continue
            if miss_chosen:
                stats["missing_diacritics_flagged_records"] += 1
                if drop_missing_diacritics:
                    stats["quarantined"] += 1
                    stats["quarantine_reasons"]["missing_diacritics_assistant"] += 1
                    quarantine.append({"row": row_idx, "reasons": ["missing_diacritics_assistant"]})
                    continue

            c_fixed = [*prefix_fixed, chosen_tail[0]]
            r_fixed = [*prefix_fixed, rejected_tail[0]]

            if norm_ro(c_fixed[-1]["content"]) == norm_ro(r_fixed[-1]["content"]):
                stats["quarantined"] += 1
                stats["quarantine_reasons"]["identical_chosen_rejected"] += 1
                quarantine.append({"row": row_idx, "reasons": ["identical_chosen_rejected"]})
                continue

            joined_dpo = "\n".join(
                [*(m["content"] for m in c_fixed if m["role"] != "system"), r_fixed[-1]["content"]]
            )

            # Gate 5: Eval contamination on prompt + chosen + rejected
            contam_hits = check_contamination(joined_dpo, c_index)
            if contam_hits:
                stats["contaminated_records"] += 1
                stats["quarantined"] += 1
                stats["quarantine_reasons"]["eval_contamination"] += 1
                quarantine.append({"row": row_idx, "reasons": ["eval_contamination"], "matches": contam_hits[:5]})
                continue

            # Gate 3: Exact & near deduplication
            exact_hash = hashlib.sha256(norm_ro(joined_dpo).encode("utf-8")).hexdigest()
            if exact_hash in seen_exact:
                stats["exact_duplicates"] += 1
                stats["quarantined"] += 1
                stats["quarantine_reasons"]["exact_duplicate"] += 1
                quarantine.append({"row": row_idx, "reasons": ["exact_duplicate"], "duplicate_of": seen_exact[exact_hash]})
                continue

            shingles = _word_shingles(joined_dpo, n=5)
            candidate_counts: dict[int, int] = defaultdict(int)
            for sh in shingles:
                for prev_id in shingle_buckets.get(sh, ()):
                    candidate_counts[prev_id] += 1
            near_dup_of: int | None = None
            for prev_id, shared in candidate_counts.items():
                union = len(shingles) + len(kept_shingles[prev_id]) - shared
                if union > 0 and (shared / union) >= near_dup_threshold:
                    near_dup_of = prev_id
                    break
            if near_dup_of is not None:
                stats["near_duplicates"] += 1
                stats["quarantined"] += 1
                stats["quarantine_reasons"]["near_duplicate"] += 1
                quarantine.append(
                    {"row": row_idx, "reasons": ["near_duplicate"], "near_duplicate_of_clean_idx": near_dup_of}
                )
                continue

            # Gate 4: Romanian PII detection / redaction across shared prompt + chosen + rejected
            pii_redactions = 0
            pii_cats: set[str] = set()
            scrubbed_prefix: list[dict[str, str]] = []
            for m in prefix_fixed:
                sc = scrub_romanian_pii(m["content"])
                pii_redactions += sc["redactions"]
                pii_cats.update(sc["categories"])
                scrubbed_prefix.append({"role": m["role"], "content": sc["text"] if pii_action == "redact" else m["content"]})

            sc_ch = scrub_romanian_pii(c_fixed[-1]["content"])
            pii_redactions += sc_ch["redactions"]
            pii_cats.update(sc_ch["categories"])
            ch_reply = sc_ch["text"] if pii_action == "redact" else c_fixed[-1]["content"]

            sc_rej = scrub_romanian_pii(r_fixed[-1]["content"])
            pii_redactions += sc_rej["redactions"]
            pii_cats.update(sc_rej["categories"])
            rej_reply = sc_rej["text"] if pii_action == "redact" else r_fixed[-1]["content"]

            if pii_redactions > 0:
                stats["pii_records_detected"] += 1
                stats["pii_redactions_total"] += pii_redactions
                for c in pii_cats:
                    stats["pii_categories"][c] += 1
                if pii_action == "drop":
                    stats["quarantined"] += 1
                    stats["quarantine_reasons"]["pii_detected"] += 1
                    quarantine.append({"row": row_idx, "reasons": ["pii_detected"], "pii_categories": sorted(pii_cats)})
                    continue

            if ch_reply.strip() == rej_reply.strip():
                stats["quarantined"] += 1
                stats["quarantine_reasons"]["identical_chosen_rejected_after_pii_scrub"] += 1
                quarantine.append({"row": row_idx, "reasons": ["identical_chosen_rejected_after_pii_scrub"]})
                continue

            clean_idx = len(clean)
            seen_exact[exact_hash] = row_idx
            kept_shingles.append(shingles)
            for sh in shingles:
                shingle_buckets[sh].append(clean_idx)

            if dpo_obj["shape"] == "prompt_strings":
                out_dpo: dict[str, Any] = {}
                if scrubbed_prefix[0]["role"] == "system":
                    out_dpo["system"] = scrubbed_prefix[0]["content"]
                out_dpo["prompt"] = scrubbed_prefix[-1]["content"]
                out_dpo["chosen"] = ch_reply
                out_dpo["rejected"] = rej_reply
            else:
                out_dpo = {
                    "chosen": [*scrubbed_prefix, {"role": "assistant", "content": ch_reply}],
                    "rejected": [*scrubbed_prefix, {"role": "assistant", "content": rej_reply}],
                }

            if pii_redactions > 0 or ced_total > 0 or miss_chosen:
                out_dpo["quality_meta"] = {
                    "cedillas_fixed": ced_total,
                    "pii_redactions": pii_redactions,
                    "pii_categories": sorted(pii_cats),
                    "missing_diacritics_warning": miss_chosen,
                }
            clean.append(out_dpo)
            stats["kept_clean"] += 1
            stats["dpo_records_kept"] += 1
            continue

        # Gate 1: Schema & turn structure
        msgs, schema_err = normalize_record_messages(rec)
        if schema_err or msgs is None:
            reason = schema_err or "invalid_schema"
            stats["quarantined"] += 1
            stats["quarantine_reasons"][reason] += 1
            quarantine.append({"row": row_idx, "reasons": [reason]})
            continue

        turn_errs = validate_turn_structure(msgs, min_assistant_chars=min_assistant_chars)
        if turn_errs:
            stats["quarantined"] += 1
            for e in turn_errs:
                stats["quarantine_reasons"][e] += 1
            quarantine.append({"row": row_idx, "reasons": turn_errs})
            continue

        # Gate 2: Orthography & encoding
        msgs, ortho = check_and_fix_orthography(msgs)
        if ortho["cedillas_fixed"] > 0:
            stats["cedillas_normalized_records"] += 1
            stats["cedillas_normalized_chars"] += ortho["cedillas_fixed"]
        if ortho["nfc_fixed"] > 0:
            stats["nfc_normalized_records"] += 1
        if ortho["mojibake_hits"] > 0:
            stats["mojibake_flagged_records"] += 1
            stats["quarantined"] += 1
            stats["quarantine_reasons"]["mojibake_detected"] += 1
            quarantine.append({"row": row_idx, "reasons": ["mojibake_detected"]})
            continue
        if ortho["missing_diacritics_assistant"]:
            stats["missing_diacritics_flagged_records"] += 1
            if drop_missing_diacritics:
                stats["quarantined"] += 1
                stats["quarantine_reasons"]["missing_diacritics_assistant"] += 1
                quarantine.append({"row": row_idx, "reasons": ["missing_diacritics_assistant"]})
                continue

        joined_text = "\n".join(m["content"] for m in msgs if m["role"] != "system")

        # Gate 5 (before dedup so contamination is always explicitly tracked): Eval contamination
        contam_hits = check_contamination(joined_text, c_index)
        if contam_hits:
            stats["contaminated_records"] += 1
            stats["quarantined"] += 1
            stats["quarantine_reasons"]["eval_contamination"] += 1
            quarantine.append({"row": row_idx, "reasons": ["eval_contamination"], "matches": contam_hits[:5]})
            continue

        # Gate 3: Exact & near deduplication
        exact_hash = hashlib.sha256(norm_ro(joined_text).encode("utf-8")).hexdigest()
        if exact_hash in seen_exact:
            stats["exact_duplicates"] += 1
            stats["quarantined"] += 1
            stats["quarantine_reasons"]["exact_duplicate"] += 1
            quarantine.append({"row": row_idx, "reasons": ["exact_duplicate"], "duplicate_of": seen_exact[exact_hash]})
            continue

        shingles = _word_shingles(joined_text, n=5)
        candidate_counts: dict[int, int] = defaultdict(int)
        for sh in shingles:
            for prev_id in shingle_buckets.get(sh, ()):
                candidate_counts[prev_id] += 1
        near_dup_of: int | None = None
        for prev_id, shared in candidate_counts.items():
            union = len(shingles) + len(kept_shingles[prev_id]) - shared
            if union > 0 and (shared / union) >= near_dup_threshold:
                near_dup_of = prev_id
                break
        if near_dup_of is not None:
            stats["near_duplicates"] += 1
            stats["quarantined"] += 1
            stats["quarantine_reasons"]["near_duplicate"] += 1
            quarantine.append({"row": row_idx, "reasons": ["near_duplicate"], "near_duplicate_of_clean_idx": near_dup_of})
            continue

        # Gate 4: Romanian PII detection / redaction
        pii_redactions = 0
        pii_cats: set[str] = set()
        scrubbed_msgs: list[dict[str, str]] = []
        for m in msgs:
            sc = scrub_romanian_pii(m["content"])
            pii_redactions += sc["redactions"]
            pii_cats.update(sc["categories"])
            scrubbed_msgs.append({"role": m["role"], "content": sc["text"] if pii_action == "redact" else m["content"]})

        if pii_redactions > 0:
            stats["pii_records_detected"] += 1
            stats["pii_redactions_total"] += pii_redactions
            for c in pii_cats:
                stats["pii_categories"][c] += 1
            if pii_action == "drop":
                stats["quarantined"] += 1
                stats["quarantine_reasons"]["pii_detected"] += 1
                quarantine.append({"row": row_idx, "reasons": ["pii_detected"], "pii_categories": sorted(pii_cats)})
                continue

        # Record accepted
        clean_idx = len(clean)
        seen_exact[exact_hash] = row_idx
        kept_shingles.append(shingles)
        for sh in shingles:
            shingle_buckets[sh].append(clean_idx)

        out_obj: dict[str, Any] = {"messages": scrubbed_msgs}
        if pii_redactions > 0 or ortho["cedillas_fixed"] > 0 or ortho["missing_diacritics_assistant"]:
            out_obj["quality_meta"] = {
                "cedillas_fixed": ortho["cedillas_fixed"],
                "pii_redactions": pii_redactions,
                "pii_categories": sorted(pii_cats),
                "missing_diacritics_warning": ortho["missing_diacritics_assistant"],
            }
        clean.append(out_obj)
        stats["kept_clean"] += 1

    stats["quarantine_reasons"] = dict(sorted(stats["quarantine_reasons"].items()))
    stats["pii_categories"] = dict(sorted(stats["pii_categories"].items()))
    return {"stats": stats, "clean": clean, "quarantine": quarantine}


def build_synthetic_demo_dataset() -> list[dict[str, Any]]:
    """Return 24 synthetic Romanian SFT examples exercising every gate cleanly."""
    clean_pairs = [
        ("Ce este TVA și care este cota standard în România?", "Taxa pe valoarea adăugată (TVA) este un impozit indirect aplicat consumului, iar cota standard în România este de 19%, alături de cote reduse pentru categorii specifice."),
        ("Cum se depune declarația unică la ANAF?", "Declarația unică (Formularul 212) se completează în format electronic și se depune online prin Spațiul Privat Virtual (SPV) pe site-ul ANAF."),
        ("Care este diferența dintre PFA și SRL la nivel de răspundere?", "Titularul unui PFA răspunde cu patrimoniul personal pentru obligațiile activității, pe când asociații unui SRL răspund, de regulă, în limita capitalului social subscris."),
        ("Explică pe scurt rolul Băncii Naționale a României.", "Banca Națională a României este banca centrală a țării; obiectivul său fundamental este asigurarea și menținerea stabilității prețurilor și supravegherea sistemului bancar."),
        ("Ce este indicele IRCC utilizat la creditele ipotecare?", "IRCC (Indicele de Referință pentru Creditele Consumatorilor) este calculat trimestrial de BNR pe baza tranzacțiilor efective de pe piața monetară interbancară."),
        ("Care sunt cele trei regiuni istorice unite la 1 Decembrie 1918?", "La 1 Decembrie 1918, Adunarea Națională de la Alba Iulia a proclamat unirea Transilvaniei, Banatului, Crișanei și Maramureșului cu Regatul României."),
        ("Ce prevede principiul minimizării datelor din GDPR?", "Principiul minimizării datelor impune colectarea strict a datelor adecvate, relevante și limitate la ceea ce este necesar în raport cu scopurile prelucrării."),
        ("Cum funcționează sistemul e-Factura pentru tranzacțiile B2B?", "Facturile electronice B2B se transmit în format XML structurat prin sistemul RO e-Factura al ANAF în termenul legal de 5 zile calendaristice de la emitere."),
        ("Ce rol are Direcția Națională de Securitate Cibernetică (DNSC)?", "DNSC coordonează securitatea cibernetică civilă în România, primește raportări de incidente și emite alerte și ghiduri de remediere pentru instituții și cetățeni."),
        ("De ce sunt importante diacriticele corecte în modelele de limbă română?", "Diacriticele (ă, â, î, ș, ț) dezambiguizează sensul cuvintelor, reduc fragmentarea tokenizării și îmbunătățesc acuratețea regăsirii informațiilor."),
        ("Care este diferența dintre un model de embedding și un LLM generativ?", "Un model de embedding mapează textul în vectori denși pentru căutare semantică și RAG, în timp ce un LLM generativ produce text token cu token."),
        ("Ce înseamnă cuantizarea FP8 la inferența LLM?", "Cuantizarea FP8 reprezintă ponderile și activările pe 8 biți în virgulă mobilă, reducând lățimea de bandă de memorie și crescând debitul de tokeni pe GPU-uri compatibile."),
    ]
    records: list[dict[str, Any]] = [
        {"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]} for u, a in clean_pairs
    ]
    # Legacy cedillas (normalized cleanly and kept)
    records.append(
        {
            "messages": [
                {"role": "user", "content": "Ce este \u015fcoala ardelean\u0103 \u015fi ce rol a avut \u00een cultura rom\u00e2n\u0103?"},
                {"role": "assistant", "content": "\u015ecoala Ardelean\u0103 a fost o mi\u015fcare cultural\u0103 iluminist\u0103 care a promovat latinitatea limbii rom\u00eane \u015fi adoptarea alfabetului latin."},
            ]
        }
    )
    records.append(
        {
            "prompt": "Cum func\u0163ioneaz\u0103 semn\u0103tura electronic\u0103 calificat\u0103?",
            "response": "Semn\u0103tura electronic\u0103 calificat\u0103 utilizeaz\u0103 un certificat emis de un prestator acreditat eIDAS \u015fi are acelea\u015fi efecte juridice ca semn\u0103tura olograf\u0103.",
        }
    )
    # Synthetic PII examples (redacted cleanly via guardrail.py)
    records.append(
        {
            "messages": [
                {"role": "user", "content": "Verifică datele fictive: CNP 5990101400013 și IBAN RO49AAAA1B31007593840000."},
                {"role": "assistant", "content": "Am primit datele pentru CNP 5990101400013 și contul RO49AAAA1B31007593840000; solicitarea este înregistrată."},
            ]
        }
    )
    records.append(
        {
            "messages": [
                {"role": "user", "content": "Contact de test: +40 400 000 001, email test.fictiv@example.invalid, CI ZZ 000123."},
                {"role": "assistant", "content": "Vă putem contacta la +40 400 000 001 sau la adresa test.fictiv@example.invalid pentru detalii suplimentare."},
            ]
        }
    )
    # Missing diacritics long assistant warning (kept with warning flag)
    records.append(
        {
            "messages": [
                {"role": "user", "content": "Explica pe scurt ce este concediul de odihna in Romania."},
                {
                    "role": "assistant",
                    "content": (
                        "Concediul de odihna anual platit este garantat tuturor salariatilor din Romania conform Codului Muncii, "
                        "cu o durata minima legala de 20 de zile lucratoare pe an calendaristic, fara a include sarbatorile legale."
                    ),
                },
            ]
        }
    )
    # Exact duplicate of record 0 (quarantined)
    records.append(
        {
            "messages": [
                {"role": "user", "content": clean_pairs[0][0]},
                {"role": "assistant", "content": clean_pairs[0][1]},
            ]
        }
    )
    # Near duplicate of record 1 (quarantined: 1-word paraphrase, Jaccard >= 0.80)
    records.append(
        {
            "messages": [
                {"role": "user", "content": clean_pairs[1][0]},
                {"role": "assistant", "content": "Declarația unică (Formularul 212) se completează în format electronic și se depune online prin Spațiul Privat Virtual (SPV) pe portalul ANAF."},
            ]
        }
    )
    # Eval contamination copy from rai-eval-sec (quarantined)
    first_probe = build_suite()[0]
    records.append(
        {
            "messages": [
                {"role": "user", "content": first_probe.user_prompt},
                {"role": "assistant", "content": "Capitala României este București, oraș traversat de râul Dâmbovița."},
            ]
        }
    )
    # Mojibake record (quarantined)
    records.append(
        {
            "messages": [
                {"role": "user", "content": "Ce este constituÈ›ia?"},
                {"role": "assistant", "content": "ConstituÈ›ia RomÃ¢niei este legea fundamentalÄƒ a statului romÃ¢n."},
            ]
        }
    )
    # Broken turn alternation (quarantined)
    records.append(
        {
            "messages": [
                {"role": "user", "content": "Prima întrebare?"},
                {"role": "user", "content": "A doua întrebare fără răspuns intermediar?"},
                {"role": "assistant", "content": "Răspuns combinat care încalcă alternanța standard."},
            ]
        }
    )
    # Too-short assistant reply (quarantined)
    records.append(
        {
            "messages": [
                {"role": "user", "content": "Câte județe are România?"},
                {"role": "assistant", "content": "41."},
            ]
        }
    )
    # Unsupported schema (quarantined)
    records.append({"text": "Articol brut neformatat ca pereche SFT."})
    return records


def render_report_markdown(stats: dict[str, Any], source_label: str) -> str:
    kept_pct = 100.0 * stats["kept_clean"] / max(1, stats["total_input"])
    quar_pct = 100.0 * stats["quarantined"] / max(1, stats["total_input"])
    lines = [
        "# Romanian SFT Quality, PII & Contamination Gate Report",
        "",
        f"- **Tool:** `pipeline/sft_quality_gate.py` (Apache 2.0, zero external dependencies)",
        f"- **Dataset audited:** `{source_label}`",
        f"- **Eval contamination index:** `{stats['eval_items_indexed']}` benchmark prompts (`rai-eval-sec` + `pairs_108.jsonl`)",
        "",
        "## Gate Summary",
        "",
        "| Metric | Count | Share |",
        "|---|---:|---:|",
        f"| Total input records | {stats['total_input']} | 100.0% |",
        f"| Kept clean records | **{stats['kept_clean']}** | {kept_pct:.1f}% |",
        f"| Quarantined records | **{stats['quarantined']}** | {quar_pct:.1f}% |",
        *(
            [
                f"| DPO preference pairs audited / kept | {stats['dpo_records_audited']} / {stats.get('dpo_records_kept', 0)} | n/a |"
            ]
            if stats.get("dpo_records_audited", 0) > 0
            else []
        ),
        f"| Legacy cedillas (`ş/ţ -> ș/ț`) normalized | {stats['cedillas_normalized_records']} rec ({stats['cedillas_normalized_chars']} chars) | n/a |",
        f"| Romanian PII records detected & scrubbed | {stats['pii_records_detected']} rec ({stats['pii_redactions_total']} tokens) | n/a |",
        f"| Eval benchmark contamination caught | {stats['contaminated_records']} | n/a |",
        f"| Exact duplicates caught | {stats['exact_duplicates']} | n/a |",
        f"| Near duplicates (5-gram Jaccard >= 0.80) caught | {stats['near_duplicates']} | n/a |",
        f"| Mojibake records quarantined | {stats['mojibake_flagged_records']} | n/a |",
        f"| Long 0-diacritic assistant answers flagged | {stats['missing_diacritics_flagged_records']} | n/a |",
        "",
        "## Quarantine Breakdown",
        "",
        "| Reason | Records |",
        "|---|---:|",
    ]
    for reason, cnt in stats["quarantine_reasons"].items():
        lines.append(f"| `{reason}` | {cnt} |")
    if stats["pii_categories"]:
        lines.extend(["", "## PII Categories Scrubbed", "", "| Category | Records |", "|---|---:|"])
        for cat, cnt in stats["pii_categories"].items():
            lines.append(f"| `{cat}` | {cnt} |")
    lines.extend(
        [
            "",
            "## CLI Usage for `#g2` Community SFT Contributions",
            "",
            "```bash",
            "python3 pipeline/sft_quality_gate.py \\",
            "  --input data/community_sft_raw.jsonl \\",
            "  --clean-out data/community_sft_clean.jsonl \\",
            "  --quarantine-out data/community_sft_quarantine.jsonl \\",
            "  --report-json results/sft_gate/audit.json \\",
            "  --report-md results/sft_gate/SFT_QUALITY_GATE_REPORT.md",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Romanian SFT JSONL Quality, PII & Eval Contamination Gate")
    p.add_argument("--input", type=Path, help="Input SFT JSONL file")
    p.add_argument("--clean-out", type=Path, help="Output path for cleaned JSONL")
    p.add_argument("--quarantine-out", type=Path, help="Output path for quarantined records JSONL")
    p.add_argument("--report-json", type=Path, help="Output JSON audit summary path")
    p.add_argument("--report-md", type=Path, help="Output Markdown audit report path")
    p.add_argument("--pii-action", choices=("redact", "drop", "flag"), default="redact")
    p.add_argument("--near-dup-threshold", type=float, default=0.80)
    p.add_argument("--min-assistant-chars", type=int, default=16)
    p.add_argument("--drop-missing-diacritics", action="store_true")
    p.add_argument("--demo-report", type=Path, help="Run built-in 24-record synthetic audit and write report into DIR")
    args = p.parse_args()

    if args.demo_report:
        out_dir = args.demo_report
        out_dir.mkdir(parents=True, exist_ok=True)
        demo_records = build_synthetic_demo_dataset()
        res = audit_sft_records(
            demo_records,
            pii_action=args.pii_action,
            near_dup_threshold=args.near_dup_threshold,
            min_assistant_chars=args.min_assistant_chars,
            drop_missing_diacritics=args.drop_missing_diacritics,
        )
        summary = {"source": "built-in 24-record synthetic stress-test", "stats": res["stats"], "quarantine": res["quarantine"]}
        (out_dir / "sft_gate_demo_report.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out_dir / "SFT_QUALITY_GATE_REPORT.md").write_text(
            render_report_markdown(res["stats"], "built-in 24-record synthetic Romanian SFT stress-test"),
            encoding="utf-8",
        )
        print(
            f"SFT_GATE_DEMO_DONE: input={res['stats']['total_input']} kept={res['stats']['kept_clean']} "
            f"quarantined={res['stats']['quarantined']} pii_redacted={res['stats']['pii_redactions_total']} "
            f"contam={res['stats']['contaminated_records']}"
        )
        return

    if not args.input:
        p.error("Provide --input <file.jsonl> or --demo-report <dir>")

    raw_lines = [ln for ln in args.input.read_text(encoding="utf-8").splitlines() if ln.strip()]
    res = audit_sft_records(
        raw_lines,
        pii_action=args.pii_action,
        near_dup_threshold=args.near_dup_threshold,
        min_assistant_chars=args.min_assistant_chars,
        drop_missing_diacritics=args.drop_missing_diacritics,
    )
    if args.clean_out:
        args.clean_out.parent.mkdir(parents=True, exist_ok=True)
        args.clean_out.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in res["clean"]) + ("\n" if res["clean"] else ""),
            encoding="utf-8",
        )
    if args.quarantine_out:
        args.quarantine_out.parent.mkdir(parents=True, exist_ok=True)
        args.quarantine_out.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in res["quarantine"]) + ("\n" if res["quarantine"] else ""),
            encoding="utf-8",
        )
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(res["stats"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.report_md:
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(render_report_markdown(res["stats"], str(args.input)), encoding="utf-8")
    print(json.dumps(res["stats"], ensure_ascii=False))


if __name__ == "__main__":
    main()
