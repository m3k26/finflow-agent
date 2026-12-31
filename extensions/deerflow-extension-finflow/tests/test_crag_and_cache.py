import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from deerflow_extension_finflow.parsing import FinancialDocumentParser
from deerflow_extension_finflow.retrieval import SQLiteHybridIndex


class RetrievalControlTests(unittest.TestCase):
    def setUp(self):
        self.index = SQLiteHybridIndex()
        self.addCleanup(self.index.close)
        self.search = self.index.search
        for year in ("2023", "2024", "2025"):
            self.ingest(year)

    def ingest(self, year, company="星云算力", ticker="688901.SH", amount=120):
        self.index.ingest(
            FinancialDocumentParser().parse_text(
                f"{company} {year} 营业收入 {amount}万元",
                company=company,
                ticker=ticker,
                fiscal_period=year,
                doc_id=ticker + year,
            )
        )

    def test_identical_vectors_cannot_cross_partitions(self):
        self.ingest("2024", "远航新能", "300812.SZ")
        self.index.embedder = Mock(embed=lambda texts: [[1] * 384 for _ in texts])
        first = "星云算力2024年营收"
        self.assertFalse(self.search(first).cache_hit)
        self.assertTrue(self.search("  " + first + "？").cache_hit)
        self.assertTrue(self.search("星云算力2024年营业收入").semantic_hit)
        for query in (
            "星云算力2025年营收",
            "远航新能2024年营收",
            "688901.SH 2024 营收",
            "300812.SZ 2024 营收",
            "NVDA revenue",
            "MSFT revenue",
            "2024Q1",
            "2024Q2",
            "2024Q3",
            "2024Q4",
            "2024H1",
        ):
            with self.subTest(query=query):
                self.assertFalse(self.search(query).cache_hit)
        self.assertFalse(self.search(first, scope_filter={"company": "星云算力"}).cache_hit)
        self.assertFalse(self.search(first, use_cache=False).cache_hit)
        stats = self.index.cache.stats()
        self.assertEqual((stats["hits"], stats["semantic_hits"]), (2, 1))
        self.assertGreater(stats["avg_hit_ms"], 0)
        self.assertGreater(stats["avg_miss_ms"], 0)

    def test_redis_layer_and_eviction(self):
        redis = Mock()
        self.index.cache.redis = redis
        self.index.cache.max_entries = 1
        first = self.search("星云算力 2024 营收")
        redis.get.return_value = redis.setex.call_args.args[2]
        self.assertEqual(first, self.search(first.query))
        redis.get.assert_called_once_with(redis.setex.call_args.args[0])
        redis.get.side_effect = ConnectionError()
        self.assertEqual(first, self.search(first.query))
        self.assertEqual(self.index.cache.stats()["redis_errors"], 1)
        self.search("星云算力 2025 营收")
        self.assertEqual(self.index.cache.stats()["evictions"], 1)
        self.assertFalse(self.search(first.query).cache_hit)
        self.index.cache.clear()
        self.assertFalse(self.search(first.query).cache_hit)

    def test_disk_cache_survives_restart_and_failed_ingestion(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "reports.sqlite"
            report = FinancialDocumentParser().parse_text("revenue 120", company="Acme", doc_id="a")
            first = SQLiteHybridIndex(path)
            try:
                first.ingest(report)
                first.search("ACME revenue")
                version = first.corpus_version
            finally:
                first.close()
            reopened = SQLiteHybridIndex(path)
            try:
                self.assertTrue(reopened.search("acme Revenue").cache_hit)
                with (
                    patch.object(reopened.embedder, "embed", side_effect=RuntimeError("offline")),
                    self.assertRaises(RuntimeError),
                ):
                    reopened.ingest(report)
                self.assertEqual(reopened.corpus_version, version)
                self.assertTrue(reopened.search("ACME revenue").cache_hit)
                reopened.ingest(report)
                self.assertFalse(reopened.search("ACME revenue").cache_hit)
            finally:
                reopened.close()

    def test_replacement_and_scope(self):
        query = "营业收入"
        scope = {"ticker": "688901.SH", "fiscal_period": "FY2024"}
        self.assertEqual(len(self.search(query, scope_filter=scope).hits), 1)
        self.assertTrue(self.search(query, scope_filter=scope).cache_hit)
        version = self.index.corpus_version
        self.ingest("2024", amount=900)
        self.assertGreater(self.index.corpus_version, version)
        result = self.search(query, scope_filter=scope)
        self.assertFalse(result.cache_hit)
        self.assertIn("900", result.hits[0].text)
        self.assertEqual(self.index.cache.stats()["evictions"], 1)

    def test_rewrite_recovers_missing_pairs(self):
        for year in ("2023", "2024", "2025"):
            self.ingest(year, "远航新能", "300812.SZ")
        query = "星云算力 vs 远航新能 2023 2024 2025 营业收入"
        self.assertLess(len(self.search(query, 6, candidate_k=1, use_crag=False).hits), 6)
        result = self.search(query, 6, candidate_k=1)
        self.assertEqual(result.quality, "CORRECT")
        self.assertEqual(len(set(result.subqueries)), 6)
        self.assertEqual(len({h.parent_id for h in result.hits}), 6)
        self.assertTrue(all("营业收入" in q for q in result.subqueries))

    def test_unknown_issuer_and_local_synonyms(self):
        self.search("星云算力2024年营收")
        self.assertTrue(self.search("星云算力2024年营业收入").semantic_hit)
        for issuer in ("远航新能", "UnknownCorp", "NVDA", "00999.HK"):
            result = self.search(issuer + " 2024 营收")
            self.assertFalse(result.cache_hit)
            self.assertEqual(result.quality, "INCORRECT")
            self.assertTrue(result.abstention_notice)

    def test_period_range_and_distinct_metrics(self):
        result = self.search("星云算力2023至2025年营收")
        self.assertEqual(len(result.subqueries), 3)
        self.assertEqual(result.quality, "CORRECT")
        result = self.search("星云算力2024年营收和净利润")
        self.assertEqual(len(result.subqueries), 2)
        self.assertEqual(result.quality, "AMBIGUOUS")
        self.assertIn("profit", result.abstention_notice)

    def test_missing_evidence(self):
        partial = self.search("星云算力 2024 2026 营业收入")
        self.assertEqual(partial.quality, "AMBIGUOUS")
        self.assertIn("2026", partial.abstention_notice)
        result = self.search("星云算力2026年净利润")
        self.assertEqual(result.quality, "INCORRECT")
        self.assertTrue(result.subqueries)
        self.assertIn("Do not fabricate", result.abstention_notice)
