import asyncio
import json
import sys
import unittest
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock, patch

from deerflow_extension_finflow.guardrails import LoopCircuitBreaker, NumericalGuardrail

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend/packages/extension-api"))
from deerflow_extension_api import (
    ExtensionData,
    ExtensionPrincipal,
    SystemModelResult,
    TaskInfo,
    ToolContext,
)
from deerflow_extension_api.testing import TestRegistry
from deerflow_extension_finflow import install


class GuardrailTests(unittest.TestCase):
    def test_loop(self):
        breaker = LoopCircuitBreaker()

        def call(q, run="r", thread="t"):
            return breaker.check(thread, run, "finflow_hybrid_search", {"query": q})

        self.assertFalse(call("NVDA 2024 revenue").hint)
        self.assertTrue(call("nvda 2024 revenue?").hint)
        self.assertTrue(call("NVDA 2024 revenue").tripped)
        self.assertEqual(call("NVDA 2025 revenue").count, 1)
        self.assertEqual(call("NVDA 2024 revenue", run="other").count, 1)
        self.assertEqual(call("NVDA 2024 revenue", thread="other").count, 1)

    def test_numbers(self):
        guard = NumericalGuardrail()
        for text in ("营收从100增长到120，同比增长20%", "Sales grew from 100 to 120"):
            self.assertIn("finflow_calc_metrics", guard.check(text))
            self.assertIsNone(guard.check(text, ["finflow_calc_metrics"]))
        self.assertIsNone(guard.check("Margin 20% [FIN-2025-C0]"))

    def test_install(self):
        with TemporaryDirectory() as tmp:
            Path(tmp, "a.md").write_text("星云算力 2024 营业收入 120万元", encoding="utf-8")
            registry = TestRegistry()
            # Only service registrations are retained by the API's default test double.
            registry.plugin = Mock(return_value=True)
            registry.task_lifecycle = Mock()
            registry.system_model_observer = Mock()
            install(registry, {"report_root": tmp})
            (service,) = registry.services
            self.addCleanup(lambda: asyncio.run(service.stop()))
            registry.task_lifecycle.assert_called_once_with(service)
            registry.system_model_observer.assert_called_once_with(service)
            plugin = registry.plugin.call_args.args[0]
            self.assertTrue(plugin.enabled)
            self.assertEqual(plugin.namespace, "finflow")
            tools = {t.name: t for t in plugin.tools}
            self.assertEqual(len(tools), 4)
            ctx = ToolContext(ExtensionPrincipal("user"), {}, "t", run_id="r")
            app, task = ExtensionData("app"), ExtensionData("task")
            info = TaskInfo("task", "r", "t", "lead")
            asyncio.run(service.on_task_start(app, task, info))

            def call(name, **args):
                tool = tools["finflow_" + name]
                self.assertEqual(tool.response_format, "content_and_artifact")
                result = asyncio.run(tool.handler(MappingProxyType(args), ctx))
                self.assertEqual(json.loads(result.content), result.artifact)
                return result.artifact

            call("ingest_report", path="a.md", metadata={"company": "星云算力", "doc_id": "a"})
            hit = call("hybrid_search", query="星云算力2024年营收")["hits"][0]
            self.assertTrue(call("hybrid_search", query="星云算力2024年营收")["cache_hit"])
            result = call("calc_metrics", operation="yoy_growth", inputs={"current": 120, "previous": 100})
            self.assertAlmostEqual(result["value"], 0.2)
            self.assertTrue(call("verify_citations", draft=f"120万元 [{hit['citation_id']}]")["is_grounded"])
            asyncio.run(service.on_system_model_call(app, task, None, None, SystemModelResult(duration_ms=10)))
            self.assertEqual(service.telemetry.tool_calls, 5)
            self.assertEqual(service.runs["t", "r"].cache_hits, 1)
            self.assertEqual(service.telemetry.model_calls, 1)
            asyncio.run(service.on_task_stop(app, task, info, "success"))
            self.assertFalse(service.sessions)

    def test_gateway_adapters(self):
        registry = TestRegistry()
        registry.middlewares = Mock()
        registry.routers = Mock()
        modules = {}
        try:
            import_module("fastapi")
        except ImportError:

            class Router:
                def __init__(self, prefix, tags):
                    self.prefix = prefix
                    self.routes = []

                def add_api_route(self, path, endpoint, methods, name=None):
                    self.routes.append(SimpleNamespace(path=self.prefix + path, endpoint=endpoint, methods=methods))

                def get(self, path):
                    return lambda fn: self.add_api_route(path, fn, ["GET"])

                def post(self, path):
                    return lambda fn: self.add_api_route(path, fn, ["POST"])

            modules["fastapi"] = SimpleNamespace(APIRouter=Router, HTTPException=ValueError)
        try:
            import_module("langgraph")
            import_module("langchain.agents.middleware")
            from langchain_core.messages import ToolMessage
        except ImportError:

            class ToolMessage(SimpleNamespace):
                @property
                def text(self):
                    return self.content

                def model_copy(self, update):
                    return ToolMessage(**(vars(self) | update))

            modules.update(
                {
                    "langgraph": SimpleNamespace(),
                    "langchain.agents.middleware": SimpleNamespace(AgentMiddleware=object),
                    "langchain_core.messages": SimpleNamespace(ToolMessage=ToolMessage),
                }
            )
        with patch.dict(sys.modules, modules):
            install(registry, {})
            (service,) = registry.services
            self.addCleanup(lambda: asyncio.run(service.stop()))
            (router,) = registry.routers.call_args.args[0]
            routes = {(method, route.path): route.endpoint for route in router.routes for method in route.methods}
            self.assertEqual(len(routes), 7)
            self.assertEqual(routes["GET", "/api/finflow/health"]()["status"], "ok")
            search = routes["POST", "/api/finflow/search"]
            self.assertFalse(search({"query": "revenue"})["cache_hit"])
            self.assertTrue(search({"query": "revenue"})["cache_hit"])
            routes["POST", "/api/finflow/cache/clear"]()
            self.assertFalse(search({"query": "revenue"})["cache_hit"])
            (placement,) = registry.middlewares.call_args.args[0].contribute_middlewares(None, None)
            middleware = placement.middleware
            request = SimpleNamespace(
                runtime=SimpleNamespace(context={"thread_id": "t", "run_id": "r"}),
                tool_call={"name": "finflow_hybrid_search", "args": {"query": "revenue"}, "id": "1"},
            )
            handler = Mock(return_value=ToolMessage(content="result", tool_call_id="1"))
            self.assertEqual(middleware.wrap_tool_call(request, handler).content, "result")
            self.assertIn("Repeated", middleware.wrap_tool_call(request, handler).content)
            self.assertTrue(json.loads(middleware.wrap_tool_call(request, handler).content)["blocked"])
            self.assertEqual(handler.call_count, 2)
            self.assertEqual(service.telemetry.loop_breaks, 1)

    def test_skill_and_routing(self):
        path = ROOT / "skills/public/financial-deep-research/SKILL.md"
        text = path.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("---\n"))
        _, header, body = text.split("---", 2)
        import yaml

        metadata = yaml.safe_load(header)
        self.assertEqual(metadata["name"], path.parent.name)
        self.assertTrue(metadata["description"])
        self.assertEqual(body.count("## "), 4)
        config = json.loads((ROOT / "extensions_config.finflow.example.json").read_text(encoding="utf-8"))
        self.assertEqual(config["mcpServers"]["finflow-mcp"]["routing"]["priority"], 100)
