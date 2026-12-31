import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "extensions/deerflow-extension-finflow"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deerflow_extension_finflow.domain import SearchHit, SearchResponse

from finflow_bench import run_benchmark as bench


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = bench.run()

    def test_repeatable(self):
        other = bench.run()
        self.assertEqual(self.report["dataset_sha256"], other["dataset_sha256"])
        self.assertEqual(self.report["manifest"], other["manifest"])
        for name, result in self.report["results"].items():
            self.assertEqual(result["cases"], other["results"][name]["cases"])
            self.assertEqual(len(result["cases"]), 36)
            for key, value in result["metrics"].items():
                if not key.endswith("Ms"):
                    self.assertEqual(value, other["results"][name]["metrics"][key])

    def test_ablation(self):
        results = self.report["results"]
        full = results["finflow_full"]
        self.assertEqual(full["cache_hits"], 36)
        self.assertGreater(full["metrics"]["AvgCacheHitLatencyMs"], 0)
        self.assertEqual(full["metrics"]["NumericalVerificationAccuracy"], 1)
        for key in ("Recall@5", "TableHeaderRetentionRate", "MultiHopCompleteness"):
            self.assertGreater(full["metrics"][key] - results["baseline_naive_dense"]["metrics"][key], 0.25)
        for group in "ABC":
            subset = [d for d in full["cases"] if d["id"].startswith(group)]
            self.assertEqual(len(subset), 12)
            if group == "B":
                self.assertTrue(all(d["subqueries"] >= 3 for d in subset))

    def test_round_trip(self):
        with TemporaryDirectory() as tmp:
            files = list(bench.generate(Path(tmp)))
            self.assertEqual(len(files), 18)
            for path, meta in files:
                report = bench.FinancialDocumentParser().parse(path, **meta)
                parents, _ = bench.ParentChildChunker().chunk(report)
                tables = [p for p in parents if p.is_table]
                self.assertEqual(len(tables), 1)
                self.assertEqual(len(bench.ROW.findall(tables[0].text)), 26)
                if path.suffix == ".pdf":
                    self.assertTrue(path.read_bytes().startswith(b"%PDF"))
                    self.assertEqual(len(report.pages), 2)
                    self.assertEqual(tables[0].page_end, 2)
                    self.assertIn("Operating cash flow", report.pages[1])

    def test_missing_and_mislabelled_evidence(self):
        case = next(c for c in bench.cases() if c.id == "C04")
        with TemporaryDirectory() as tmp:
            path, meta = next(
                (p, m) for p, m in bench.generate(Path(tmp)) if p.name == case.facts[0].document
            )
            report = bench.FinancialDocumentParser().parse(path, **meta)
        parents, children = bench.ParentChildChunker().chunk(report)
        table = next(p for p in parents if p.is_table)
        hit = SearchHit("FIN-test", table.parent_id, "", table.text, 1, report.meta, 1, 2, True, 0, 1)

        def score(group):
            return bench.grade(case, SearchResponse(case.query, [hit]), {table.parent_id: group})["scores"]

        rows = [c for c in children if c.parent_id == table.parent_id]
        self.assertEqual(score(rows)["NumericalVerificationAccuracy"], 1)
        self.assertEqual(score([c for c in rows if "Capital expenditure" not in c.text])["Recall@5"], 0.5)
        wrong = [replace(c, text=c.text.replace("million", "thousand")) for c in rows]
        self.assertEqual(score(wrong)["NumericalVerificationAccuracy"], 0)


if __name__ == "__main__":
    unittest.main()
