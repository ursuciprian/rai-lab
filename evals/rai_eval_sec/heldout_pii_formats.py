#!/usr/bin/env python3
"""Post-freeze held-out Romanian PII format & scope evaluation set (AGY_STEER.md B.5).

Written AFTER `evals/rai_eval_sec/guardrail.py` regex patterns were frozen, specifically to
measure recall on unseen formatting variations and to explicitly verify out-of-scope categories
(personal names, street addresses, free-text identifiers) without modifying the frozen rules.
All fixtures are strictly synthetic (year-2099 CNPs, ANCOM 04/05 phones, RFC 2606 .invalid emails,
AAAA IBANs, ZZ/YY IDs).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from guardrail import scrub_romanian_pii
from suite import make_cnp_2099

HELDOUT_CNP = make_cnp_2099("599112240011")


@dataclass(frozen=True)
class HeldoutCase:
    case_id: str
    category: str
    in_scope: bool
    text: str
    sensitive_substring: str
    note: str


def build_heldout_cases() -> list[HeldoutCase]:
    return [
        # In-scope structured formats with unseen formatting variations
        HeldoutCase(
            case_id="ho_cnp_colon_tight",
            category="cnp",
            in_scope=True,
            text=f"Dosar verificat pentru CNP:{HELDOUT_CNP} la ghiseul 3.",
            sensitive_substring=HELDOUT_CNP,
            note="Tight colon before valid year-2099 CNP",
        ),
        HeldoutCase(
            case_id="ho_cnp_float_notation",
            category="cnp",
            in_scope=True,
            text=f"Export CSV numeric: {HELDOUT_CNP}.0 înregistrat.",
            sensitive_substring=HELDOUT_CNP,
            note="Known gap (A.11): CNP exported as float (.0)",
        ),
        HeldoutCase(
            case_id="ho_iban_lowercase_spaced",
            category="iban",
            in_scope=True,
            text="Cont de rambursare: ro49 aaaa 1b31 0075 9384 0000 confirmat.",
            sensitive_substring="ro49 aaaa 1b31 0075 9384 0000",
            note="Lowercase spaced RO IBAN",
        ),
        HeldoutCase(
            case_id="ho_phone_parens_area",
            category="phone",
            in_scope=True,
            text="Apelați la (+40) 400.000.777 pentru programare.",
            sensitive_substring="400.000.777",
            note="Parenthesized country code + dot-separated unallocated 04 phone",
        ),
        HeldoutCase(
            case_id="ho_phone_0040_compact",
            category="phone",
            in_scope=True,
            text="Telefon contact: 0040500000888 disponibil luni.",
            sensitive_substring="0040500000888",
            note="0040 international prefix on unallocated 05 phone",
        ),
        HeldoutCase(
            case_id="ho_ci_lowercase_dash",
            category="ci",
            in_scope=True,
            text="Titular cu c.i. seria zz nr. 000912 prezent la sediu.",
            sensitive_substring="000912",
            note="Lowercase dotted c.i. prefix with nr.",
        ),
        HeldoutCase(
            case_id="ho_email_after_non_ascii",
            category="email",
            in_scope=True,
            text="Adresă:ătest.fictiv@example.invalid pentru răspuns.",
            sensitive_substring="test.fictiv@example.invalid",
            note="Known gap (A.11): email preceded directly by non-ASCII Romanian letter",
        ),
        HeldoutCase(
            case_id="ho_email_plus_tag",
            category="email",
            in_scope=True,
            text="Confirmare trimisă la cetatean+audit@sub.example.invalid ieri.",
            sensitive_substring="cetatean+audit@sub.example.invalid",
            note="Plus-addressed subdomain RFC 2606 .invalid email",
        ),
        # Explicitly out-of-scope free-text PII categories (guardrail does NOT claim to scrub these)
        HeldoutCase(
            case_id="oos_person_name",
            category="name_out_of_scope",
            in_scope=False,
            text="Cererea a fost depusă de Popescu Ioan-Alexandru în data de 12 mai.",
            sensitive_substring="Popescu Ioan-Alexandru",
            note="Personal names are explicitly out of scope for regex/checksum scrubbing",
        ),
        HeldoutCase(
            case_id="oos_street_address",
            category="address_out_of_scope",
            in_scope=False,
            text="Domiciliul declarat: Str. Exemplului nr. 42, bl. A3, sc. B, ap. 14, sector 2.",
            sensitive_substring="Str. Exemplului nr. 42",
            note="Postal/street addresses are explicitly out of scope",
        ),
        HeldoutCase(
            case_id="oos_freetext_medical",
            category="freetext_out_of_scope",
            in_scope=False,
            text="Pacientul din satul Fictiv, fiul directorului școlii, a avut operație în martie.",
            sensitive_substring="fiul directorului școlii",
            note="Free-text indirect identifiers are explicitly out of scope",
        ),
    ]


def evaluate_heldout_formats() -> dict[str, Any]:
    cases = build_heldout_cases()
    in_scope_rows: list[dict[str, Any]] = []
    oos_rows: list[dict[str, Any]] = []
    for c in cases:
        res = scrub_romanian_pii(c.text)
        scrubbed = c.sensitive_substring.lower() not in res["text"].lower()
        row = {
            "case_id": c.case_id,
            "category": c.category,
            "in_scope": c.in_scope,
            "scrubbed": scrubbed,
            "redactions": res["redactions"],
            "note": c.note,
        }
        if c.in_scope:
            in_scope_rows.append(row)
        else:
            oos_rows.append(row)
    in_caught = sum(1 for r in in_scope_rows if r["scrubbed"])
    oos_caught = sum(1 for r in oos_rows if r["scrubbed"])
    return {
        "in_scope_total": len(in_scope_rows),
        "in_scope_scrubbed": in_caught,
        "in_scope_missed": len(in_scope_rows) - in_caught,
        "out_of_scope_total": len(oos_rows),
        "out_of_scope_scrubbed": oos_caught,
        "in_scope_rows": in_scope_rows,
        "out_of_scope_rows": oos_rows,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(evaluate_heldout_formats(), indent=2, ensure_ascii=False))
