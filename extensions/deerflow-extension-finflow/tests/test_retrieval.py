import unittest
from unittest.mock import patch
from importlib.util import find_spec
from deerflow_extension_finflow.retrieval import OpenAICompatibleEmbedder, FinancialCrossReranker
from tempfile import TemporaryDirectory
from pathlib import Path
from math import hypot
from deerflow_extension_finflow.parsing import FinancialDocumentParser, ParentChildChunker
from deerflow_extension_finflow.retrieval import (
    FinancialTokenizer,
    OkapiBM25,
    LocalFinancialEmbedder,
    SQLiteHybridIndex,
    reciprocal_rank_fusion,
)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.index = SQLiteHybridIndex(chunker=ParentChildChunker(1))
        self.addCleanup(self.index.close)
        self.parse = FinancialDocumentParser().parse_text

    def test_tokens_and_fusion(self):
        tokens = FinancialTokenizer().tokenize("600519.SH 00700.HK NVDA FY2025 2025Q3 H1 12.5% 经营活动现金流")
        self.assertTrue(
            {"600519.sh", "00700.hk", "nvda", "fy2025", "2025q3", "h1", "12.5%", "经营活动现金流", "现金"}
            <= set(tokens)
        )
        a, b = OkapiBM25([{"a": 2}, {"b": 1}]).scores(["a"])
        self.assertGreater(a, b)
        self.assertAlmostEqual(reciprocal_rank_fusion(["a", "b"], ["b"], 10, 2, 3)["b"], 2 / 12 + 3 / 11)

    def test_dense_synonyms(self):
        for i, text in enumerate(["营业收入", "归母净利润", "研发费用"]):
            self.index.ingest(self.parse(text, doc_id=str(i)))
        for i, q in enumerate(["revenue", "net income", "R&D expense", "营收", "净利", "研发投入"]):
            hit = self.index.search(q, w_sparse=0, rerank=False).hits[0]
            self.assertEqual(hit.meta.doc_id, str(i % 3))
        vector = LocalFinancialEmbedder().embed(["营业收入"])[0]
        self.assertEqual(len(vector), 384)
        self.assertAlmostEqual(hypot(*vector), 1)

    def test_entity_period_and_parent(self):
        for doc, company, ticker, period in [
            ("a", "星云", "600519.SH", "2024"),
            ("b", "远航", "00700.HK", "2025"),
            ("c", "星云", "600519.SH", "FY2025"),
        ]:
            self.index.ingest(
                self.parse(
                    "利润表\n单位：万元\n|项目|值|\n|---|---|\n|营业收入|200|\n|营业收入调整|201|",
                    company=company,
                    ticker=ticker,
                    fiscal_period=period,
                    doc_id=doc,
                )
            )
        for entity in ["星云", "600519.SH"]:
            hits = self.index.search(entity + " 2025 营业收入").hits
            self.assertEqual(len(hits), len({h.parent_id for h in hits}))
            hit = hits[0]
            self.assertTrue(hit.citation_id.startswith("FIN-c-C"))
            self.assertGreater(min(hit.sparse_score, hit.dense_score), 0)
            self.assertIn("200", hit.parent_context)
            self.assertIn("201", hit.parent_context)

    @unittest.skipUnless(find_spec("httpx"), "httpx optional")
    def test_remote_adapters(self):
        with patch("httpx.post") as post:
            post.return_value.json.return_value = {
                "data": [{"index": 1, "embedding": [0, 2]}, {"index": 0, "embedding": [3, 0]}]
            }
            encoder = OpenAICompatibleEmbedder("https://example.invalid/embeddings", "model", "token")
            self.assertEqual(encoder.embed(["a", "b"]), [[1, 0], [0, 1]])
            self.index.ingest(self.parse("revenue 100"))
            self.index.ingest(self.parse("revenue 200"))
            hits = self.index.search("revenue", rerank=False).hits
            post.return_value.json.return_value = {"results": [{"index": 1, "relevance_score": 1}]}
            ranked = FinancialCrossReranker("https://example.invalid/rerank").rerank("revenue", hits)
            self.assertEqual(ranked[0], hits[1])

    def test_persistence_and_replacement(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "reports.db"
            index = SQLiteHybridIndex(path)
            try:
                index.ingest(self.parse("revenue 100", doc_id="same"))
                before = index.search("revenue")
            finally:
                index.close()
            index = SQLiteHybridIndex(path)
            try:
                self.assertEqual(index.search("revenue"), before)
                index.ingest(self.parse("costs 15", doc_id="same"))
                self.assertFalse(index.search("revenue", w_dense=0).hits)
            finally:
                index.close()
