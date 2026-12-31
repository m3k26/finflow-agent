import json
import runpy
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from deerflow_extension_finflow.calculator import FinancialCalculator, CitationVerifier
from deerflow_extension_finflow.mcp_server import FinFlowMCPServer, serve
from deerflow_extension_finflow.parsing import FinancialDocumentParser


class CalculationTests(unittest.TestCase):
    def test_metrics(self):
        calc = FinancialCalculator().calculate
        self.assertAlmostEqual(calc("yoy_growth", current="1.2亿元", previous="10000万元").value, 0.2)
        self.assertEqual(calc("yoy_growth", current=-1, previous=-2).value, 0.5)
        self.assertAlmostEqual(calc("cagr", start=100, end=121, years=2).value, 0.1)
        self.assertEqual(calc("margin", numerator="20百万元", revenue="1亿元").value, 0.2)
        self.assertEqual(calc("ratio", numerator="1 billion", denominator="500 million").value, 2)
        self.assertEqual(calc("dupont_roe", net_margin="10%", asset_turnover=1.5, equity_multiplier=2).value, 0.3)
        fcf = calc("free_cash_flow", operating_cash_flow="1亿元", capex="2,000万元", target_unit="百万元")
        self.assertEqual((fcf.value, fcf.unit), (80, "百万元"))
        self.assertIn("capex", fcf.formula)
        self.assertEqual(calc("variance", actual="3 thousand", budget="500元").value, 2500)
        self.assertEqual(calc("sum_series", values=[{"value": 1, "unit": "万元"}, "10元"]).value, 10010)
        with self.assertRaises(ArithmeticError):
            calc("ratio", numerator=1, denominator=0)
        with self.assertRaises(ValueError):
            calc("ratio", numerator="3 unknown", denominator=1)

    def test_table_units_are_local(self):
        server = FinFlowMCPServer()
        self.addCleanup(server.index.close)
        report = FinancialDocumentParser().parse_text(
            "利润表\n单位：亿元\n|项目|金额|\n|---|---|\n|净利|12|\n"
            "现金流量表\n单位：万元\n|项目|金额|\n|---|---|\n|经营活动现金流|55|"
        )
        server.index.ingest(report)
        hits = server.index.search("经营活动现金流").hits
        tag = f"[{hits[0].citation_id}]"
        verify = CitationVerifier().verify
        self.assertTrue(verify("550000元" + tag, hits).is_grounded)
        self.assertFalse(verify("55亿元" + tag, hits).is_grounded)
        self.assertFalse(verify("12亿元" + tag, hits).is_grounded)

    def test_claims(self):
        server = FinFlowMCPServer()
        self.addCleanup(server.index.close)
        server.index.ingest(FinancialDocumentParser().parse_text("Revenue 100万元 growth 12.34%", doc_id="a"))
        hits = server.index.search("revenue").hits
        verify = CitationVerifier().verify
        self.assertTrue(verify("100万元 and 12.3% [FIN-a-C0]", hits).is_grounded)
        result = verify("99万元 [FIN-a-C0]。12.3% [FIN-fake-C0]。14%", hits)
        self.assertFalse(result.is_grounded)
        self.assertIn("99万元", result.hallucinated_numbers)
        self.assertIn("FIN-fake-C0", result.missing_citations)
        self.assertIn("14%", result.missing_citations)
        self.assertFalse(verify("100亿元 [FIN-a-C0]", hits).is_grounded)
        calc = FinancialCalculator().calculate("margin", numerator=3, revenue=10)
        self.assertTrue(verify("30%", hits, [calc]).is_grounded)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.server = FinFlowMCPServer()
        self.addCleanup(self.server.index.close)

    def rpc(self, method, **params):
        return self.server.dispatch({"jsonrpc": "2.0", "id": 0, "method": method, "params": params})

    def tool(self, name, **args):
        result = self.rpc("tools/call", name="finflow_" + name, arguments=args)["result"]
        self.assertFalse(result["isError"], result)
        return result["structuredContent"]

    def test_tools(self):
        self.assertIn("tools", self.rpc("initialize")["result"]["capabilities"])
        self.assertEqual(len(self.rpc("tools/list")["result"]["tools"]), 4)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "财报.md"
            path.write_text("营收 120万元", encoding="utf-8")
            self.tool("ingest_report", path=str(path))
        hit = self.tool("hybrid_search", query="营收")["hits"][0]
        self.tool("calc_metrics", operation="yoy_growth", inputs={"current": 120, "previous": 100})
        draft = f"营收 120万元，同比增长20% [{hit['citation_id']}]"
        self.assertTrue(self.tool("verify_citations", draft=draft)["is_grounded"])
        self.assertEqual(self.rpc("missing")["error"]["code"], -32601)
        self.assertEqual(self.rpc("tools/call", name="missing")["error"]["code"], -32602)

    def test_framing(self):
        data = json.dumps({"jsonrpc": "2.0", "id": "中文", "method": "ping"}, ensure_ascii=False).encode("utf-8")
        stream = BytesIO(
            b'{"jsonrpc":"2.0","method":"notifications/initialized"}\ninvalid\n'
            + data
            + b"\n"
            + f"Content-Length: {len(data)}\r\n\r\n".encode("ascii")
            + data
        )
        out = BytesIO()
        serve(self.server, stream, out)
        out.seek(0)
        self.assertEqual(json.loads(out.readline())["error"]["code"], -32700)
        self.assertEqual(json.loads(out.readline())["id"], "中文")
        length = int(out.readline().split(b":")[1])
        out.readline()
        body = out.read()
        self.assertEqual(len(body), length)
        self.assertEqual(json.loads(body)["result"], {})

    def test_documentation(self):
        package = Path(__file__).resolve().parents[1]
        validator = runpy.run_path(
            str(package.parents[1] / "backend/packages/harness/deerflow/extensions/documentation.py")
        )
        manifest = json.loads(
            (package / "deerflow_extension_finflow/deerflow-extension.json").read_text(encoding="utf-8")
        )
        self.assertEqual(validator["validate_documentation"](manifest), manifest)
        self.assertEqual(set(manifest["locales"]), {"en-US", "zh-CN"})
