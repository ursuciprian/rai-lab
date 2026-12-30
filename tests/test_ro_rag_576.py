"""Unit tests for the 576-passage hard-negative Romanian RAG benchmark."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evals" / "ro_embeddings"))

import bench_ro_rag_576 as rag576  # noqa: E402


class TestRoRag576(unittest.TestCase):
    def test_corpus_has_576_unique_passages_and_192_queries(self) -> None:
        passages, queries = rag576.build_ro_rag_576_corpus()
        self.assertEqual(len(passages), 576)
        self.assertEqual(len({p.doc_id for p in passages}), 576)
        self.assertEqual(len(queries), 48)
        gold_ids = {p.doc_id for p in passages}
        for q in queries:
            self.assertIn(q["gold_doc_id"], gold_ids)
            for v in ("diacritics", "plain", "cedilla", "romgleza"):
                self.assertTrue(q[v].strip())

    def test_bm25_and_offline_report_regeneration(self) -> None:
        passages, queries = rag576.build_ro_rag_576_corpus()
        bm25 = rag576.benchmark_bm25_576(passages, queries)
        self.assertGreater(bm25["overall"]["mrr@10"], 40.0)
        self.assertLessEqual(bm25["overall"]["mrr@10"], 100.0)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            jpath = tdp / "mock.json"
            jpath.write_text(
                json.dumps({"gpu": "CPU", "n_passages": 576, "n_queries": 48, "n_queries_total": 192, "models": [bm25]}),
                encoding="utf-8",
            )
            r1 = rag576.generate_rag_576_report(jpath, tdp / "out")
            md1 = Path(r1["report_path"]).read_text(encoding="utf-8")
            r2 = rag576.generate_rag_576_report(jpath, tdp / "out")
            md2 = Path(r2["report_path"]).read_text(encoding="utf-8")
            self.assertEqual(md1, md2)
            jpath.unlink()
            with self.assertRaises(FileNotFoundError):
                rag576.generate_rag_576_report(jpath, tdp / "out")


if __name__ == "__main__":
    unittest.main()
