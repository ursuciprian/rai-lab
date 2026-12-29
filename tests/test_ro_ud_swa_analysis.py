#!/usr/bin/env python3
"""Unit tests for UD_Romanian-RRT syntactic dependency distance -> SWA window analysis."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from ro_ud_swa_analysis import (  # noqa: E402
    align_words_to_token_spans,
    classify_deprel,
    compute_arc_token_distances,
    parse_conllu_sentences,
    render_ud_swa_markdown,
    render_ud_swa_svg,
    summarize_distances,
)

SAMPLE_CONLLU = """# sent_id = test-1
# text = Elevul și-a citit cartea.
1\tElevul\telev\tNOUN\t_\t_\t5\tnsubj\t_\t_
2-3\tși-a\t_\t_\t_\t_\t_\t_\t_\t_
2\tși-\tsine\tPRON\t_\t_\t5\texpl:poss\t_\tSpaceAfter=No
3\ta\tavea\tAUX\t_\t_\t5\taux\t_\t_
4\tcitit\tciti\tVERB\t_\t_\t0\troot\t_\t_
5\tcartea\tcarte\tNOUN\t_\t_\t4\tobj\t_\tSpaceAfter=No
6\t.\t.\tPUNCT\t_\t_\t4\tpunct\t_\t_
"""


class TestRoUdSwaAnalysis(unittest.TestCase):
    def test_conllu_parser_alignment_and_distances(self) -> None:
        sents = parse_conllu_sentences(SAMPLE_CONLLU)
        self.assertEqual(len(sents), 1)
        s = sents[0]
        self.assertEqual(s.text, "Elevul și-a citit cartea.")
        self.assertEqual(len(s.word_char_spans), 6)
        self.assertEqual(len(s.arcs), 5)  # excludes root (head=0)

        # Synthetic 1-token-per-word offsets
        offsets = [s.word_char_spans[i] for i in range(1, 7)]
        w_spans = align_words_to_token_spans(s.word_char_spans, offsets)
        self.assertEqual(w_spans[1], (0, 0))
        self.assertEqual(w_spans[5], (4, 4))

        dists = compute_arc_token_distances(s.arcs, w_spans)
        self.assertEqual(len(dists), 5)
        self.assertEqual(classify_deprel("expl:poss"), "clitics_aux")
        self.assertEqual(classify_deprel("advcl:tcl"), "long_range_clauses")

        summ = summarize_distances([d for d, _ in dists])
        self.assertEqual(summ["count"], 5)
        self.assertEqual(summ["coverage_pct"]["64"], 100.0)

    def test_markdown_and_svg_render(self) -> None:
        row = {
            "tokenizer": "bpe-64k-ro70",
            "vocab_size": 64000,
            "mean_sentence_tokens": 30.0,
            "p95_sentence_tokens": 60.0,
            "full_sentences_per_w256": 8.53,
            "overall": summarize_distances([2, 4, 8, 12, 20]),
            "by_family": {
                "clitics_aux": summarize_distances([2]),
                "nominal_modifiers": summarize_distances([4]),
                "core_verbal_args": summarize_distances([8]),
                "long_range_clauses": summarize_distances([20]),
                "other": summarize_distances([3]),
            },
        }
        payload = {
            "dataset": "UD_Romanian-RRT",
            "sentences": 10,
            "syntactic_words": 200,
            "dependency_arcs": 190,
            "tokenizers": [row],
        }
        md = render_ud_swa_markdown(payload)
        svg = render_ud_swa_svg([row])
        self.assertIn("bpe-64k-ro70", md)
        self.assertNotIn("pax-bpe-", md)
        self.assertIn("<svg", svg)


if __name__ == "__main__":
    unittest.main()
