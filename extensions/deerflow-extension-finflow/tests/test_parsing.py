import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.util import find_spec

from deerflow_extension_finflow.parsing import FinancialDocumentParser, ParentChildChunker, NaiveFixedWindowChunker


class ParsingTests(unittest.TestCase):
    def test_long_table(self):
        header = "## 利润表\n单位：百万元\n| 项目 | FY2025 |\n| :--- | ---: |"
        text = "# 星云 (688901.SH) FY2025\n" + header + "\n" + "\n".join(f"| 收入{i} | {100+i} |" for i in range(25))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "report.md"
            path.write_text(text, encoding="utf-8")
            report = FinancialDocumentParser().parse(path, doc_id="nebula")
        self.assertEqual(
            (report.meta.company, report.meta.ticker, report.meta.fiscal_period, report.meta.currency_unit),
            ("星云", "688901.SH", "FY2025", "百万元"),
        )
        parents, children = ParentChildChunker().chunk(report)
        (table,) = [p for p in parents if p.is_table]
        groups = [c for c in children if c.parent_id == table.parent_id]
        self.assertEqual(len(groups), 5)
        self.assertEqual(table.text.count("| 收入"), 25)
        self.assertTrue(all(header in c.text for c in groups))
        self.assertIn("收入24", groups[-1].text)
        _, windows = NaiveFixedWindowChunker(80).chunk(report)
        self.assertEqual("".join(w.text for w in windows), text)
        self.assertNotIn("百万元", windows[-1].text)

    def test_numbered_heading_and_continuation_without_header(self):
        report = FinancialDocumentParser().parse_text(
            "Table 1\n|Metric|FY2025|\n|---|---|\n|Revenue|13|\f|Profit|4|", currency_unit="million"
        )
        parents, children = ParentChildChunker(1).chunk(report)
        (table,) = [p for p in parents if p.is_table]
        self.assertEqual(table.page_end, 2)
        self.assertIn("Table 1\n单位：million\n|Metric|FY2025|\n|---|---|\n|Profit|4|", children[-1].text)

    def test_plain_text(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "report.txt"
            path.write_text(
                "Company: Test\nTicker: NVDA\nIncome statement\nUnits: million\nItem    FY2025    FY2024\nNet income    20    15",
                encoding="utf-8",
            )
            report = FinancialDocumentParser().parse(path, company="Override")
        self.assertEqual(report.meta.company, "Override")
        self.assertEqual(report.meta.ticker, "NVDA")
        self.assertIn("| Net income | 20 | 15 |", ParentChildChunker().chunk(report)[1][-1].text)

    @unittest.skipUnless(find_spec("reportlab"), "reportlab optional")
    def test_pdf_roundtrip(self):
        from reportlab.pdfgen.canvas import Canvas

        with TemporaryDirectory() as folder:
            path = Path(folder) / "report.pdf"
            canvas = Canvas(str(path))
            for page in range(2):
                canvas.setFont("Courier", 10)
                for i, line in enumerate(
                    [
                        "Income Statement",
                        "Units: million",
                        "Item         FY2025    FY2024",
                        "Revenue      123       111" if not page else "Net income   51        42",
                    ]
                ):
                    canvas.drawString(50, 750 - i * 20, line)
                canvas.showPage()
            canvas.save()
            report = FinancialDocumentParser().parse(path)
        parents, children = ParentChildChunker(1).chunk(report)
        (table,) = [p for p in parents if p.is_table]
        self.assertEqual((table.page_start, table.page_end), (1, 2))
        self.assertIn("Revenue", table.text)
        self.assertIn("Net income", table.text)
        self.assertEqual(children[-1].page_start, 2)
        self.assertIn("Units: million\n| Item | FY2025 | FY2024 |", children[-1].text)
