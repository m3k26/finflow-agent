"""Trusted DeerFlow installation and optional Gateway adapters."""

import asyncio
import json
import time
from importlib import import_module
from pathlib import Path
from threading import RLock

from deerflow_extension_api import (
    ModelTool,
    PluginContribution,
    PluginToolResult,
    extension,
)

from .guardrails import LoopCircuitBreaker, NumericalGuardrail
from .mcp_server import TOOLS, FinFlowMCPServer
from .retrieval import SQLiteHybridIndex
from .telemetry import FinFlowTelemetry


class FinFlowService:
    def __init__(self, config):
        self.redis = None
        if config.get("redis_url"):
            from redis import Redis

            self.redis = Redis.from_url(config["redis_url"], socket_timeout=2)
        self.index = SQLiteHybridIndex(config.get("db_path", ":memory:"), redis=self.redis)
        self.root = Path(config.get("report_root", ".")).resolve()
        self.telemetry = FinFlowTelemetry()
        self.runs = {}
        self.sessions = {}
        self.breaker = LoopCircuitBreaker()
        self.lock = RLock()

    async def start(self, deps):
        if deps.app_store is not None:
            deps.app_store.set(self.telemetry)

    async def stop(self):
        with self.index.lock:
            self.index.close()
            if self.redis is not None:
                self.redis.close()

    def record(self, key, **values):
        with self.lock:
            self.telemetry.record(**values)
            run = self.runs.setdefault(key, FinFlowTelemetry())
            run.record(**values)
            return run

    async def on_task_start(self, app_store, task_store, info):
        key = (info.thread_id, info.run_id)
        app_store.set(self.telemetry)
        task_store.set(self.record(key, tasks_started=1))

    async def on_task_stop(self, app_store, task_store, info, outcome):
        key = (info.thread_id, info.run_id)
        self.record(key, tasks_stopped=1)
        if info.kind == "lead":
            self.breaker.reset(*key)
            with self.lock:
                self.runs.pop(key, None)
                self.sessions.pop(key, None)

    async def on_system_model_call(self, app_store, task_store, kind, request, result):
        values = {"model_calls": 1, "latency_ms": result.duration_ms or 0}
        with self.lock:
            self.telemetry.record(**values)
            run = task_store.get(FinFlowTelemetry) if task_store else None
            if run is not None:
                run.record(**values)

    def execute(self, name, payload, key):
        start = time.perf_counter()
        args = dict(payload)
        data = {}
        try:
            if name == "finflow_ingest_report":
                path = (self.root / args["path"]).resolve()
                if not path.is_relative_to(self.root):
                    raise ValueError("Report must be inside the configured report_root")
                args["path"] = str(path)
            with self.index.lock:
                with self.lock:
                    if key not in self.sessions:
                        self.sessions[key] = FinFlowMCPServer(index=self.index)
                    session = self.sessions[key]
                data = session.call_tool(name, args)
                if name == "finflow_verify_citations":
                    used = ["finflow_calc_metrics"] if session.calculations else []
                    guidance = NumericalGuardrail().check(args["draft"], used)
                    if guidance:
                        data["verification_guidance"] = guidance
                return data
        finally:
            self.record(
                key,
                tool_calls=1,
                cache_hits=int(data.get("cache_hit", False)),
                crag_rewrites=int(bool(data.get("subqueries")) and not data.get("cache_hit")),
                citation_checks=int(name == "finflow_verify_citations"),
                latency_ms=(time.perf_counter() - start) * 1000,
            )

    def tool(self, name, spec):
        async def handler(payload, context):
            key = (context.thread_id, context.run_id)
            data = await asyncio.to_thread(self.execute, name, payload, key)
            return PluginToolResult(json.dumps(data, ensure_ascii=False), data)

        return ModelTool(
            name, spec["description"], spec["inputSchema"], handler, response_format="content_and_artifact"
        )


def build_router(service, APIRouter, HTTPException):
    router = APIRouter(prefix="/api/finflow", tags=["finflow"])

    @router.get("/health")
    def health():
        return {"status": "ok"}

    @router.get("/stats")
    def stats():
        with service.index.lock:
            return {**service.telemetry.snapshot(), "cache": service.index.cache.stats()}

    @router.post("/cache/clear")
    def clear():
        with service.index.lock:
            service.index.cache.clear()
        return {"cleared": True}

    def endpoint(name):
        def handle(payload: dict):
            try:
                return service.execute(name, payload, ("http", "default"))
            except (KeyError, ValueError, TypeError, OSError, ArithmeticError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        return handle

    for path, tool in {
        "ingest": "ingest_report",
        "search": "hybrid_search",
        "calc": "calc_metrics",
        "verify": "verify_citations",
    }.items():
        router.add_api_route("/" + path, endpoint("finflow_" + tool), methods=["POST"], name="finflow_" + path)
    return router


@extension(api="0.2.0", name="finflow")
def install(registry, config):
    service = FinFlowService(config)
    registry.service(service)
    registry.task_lifecycle(service)
    registry.system_model_observer(service)
    registry.plugin(
        PluginContribution(
            namespace="finflow",
            title="FinFlow Financial Hybrid RAG & Guardrails",
            enabled=True,
            tools=tuple(service.tool(name, spec) for name, spec in TOOLS.items()),
        )
    )
    try:
        from fastapi import APIRouter, HTTPException
    except ImportError:
        pass
    else:
        registry.routers([build_router(service, APIRouter, HTTPException)])
    try:
        import_module("langgraph")
        from .middleware import GuardrailContributor
    except ImportError:
        pass
    else:
        registry.middlewares(GuardrailContributor(service))
