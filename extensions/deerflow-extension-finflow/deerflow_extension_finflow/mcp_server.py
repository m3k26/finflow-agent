"""Synchronous MCP tools over binary stdio."""

import argparse
import json
import sys
from dataclasses import asdict

from .calculator import CitationVerifier, FinancialCalculator, FORMULAS
from .parsing import FinancialDocumentParser
from .retrieval import SQLiteHybridIndex

STRING = {"type": "string"}


def tool(name, description, properties, required):
    return {
        "name": "finflow_" + name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


TOOLS = {
    t["name"]: t
    for t in [
        tool(
            "ingest_report",
            "Index one local PDF, Markdown or text file. Optional metadata overrides report headers.",
            {
                "path": STRING,
                "metadata": {
                    "type": "object",
                    "properties": dict.fromkeys(
                        ["company", "ticker", "fiscal_period", "currency_unit", "doc_id"], STRING
                    ),
                },
            },
            ["path"],
        ),
        tool(
            "hybrid_search",
            "Search financial reports. Cite hits as [FIN-...].",
            {
                "query": STRING,
                "top_k": {"type": "integer", "minimum": 1},
                "use_crag": {"type": "boolean", "default": True},
                "use_cache": {"type": "boolean", "default": True},
                "scope_filter": {
                    "type": "object",
                    "properties": dict.fromkeys(["company", "ticker", "fiscal_period"], STRING),
                    "additionalProperties": False,
                },
            },
            ["query"],
        ),
        tool(
            "calc_metrics",
            "Use named inputs from these formulas. Amounts accept strings with units. " + json.dumps(FORMULAS),
            {"operation": {"enum": list(FORMULAS)}, "inputs": {"type": "object"}, "target_unit": STRING},
            ["operation", "inputs"],
        ),
        tool(
            "verify_citations",
            "Check a Markdown draft against hits and calculations from this session.",
            {"draft": STRING},
            ["draft"],
        ),
    ]
}


class FinFlowMCPServer:
    def __init__(self, db_path=":memory:", *, index=None):
        self.index = index or SQLiteHybridIndex(db_path)
        self.version = self.index.corpus_version
        self.hits = {}
        self.calculations = []

    def call_tool(self, name, arguments):
        if self.version != self.index.corpus_version:
            self.version = self.index.corpus_version
            self.hits.clear()
            self.calculations.clear()
        schema = TOOLS[name]["inputSchema"]
        if (
            not isinstance(arguments, dict)
            or not set(schema["required"]) <= arguments.keys() <= schema["properties"].keys()
        ):
            raise ValueError("Invalid tool arguments")
        for key, value in arguments.items():
            kind = schema["properties"][key].get("type")
            if (
                kind == "string"
                and not isinstance(value, str)
                or kind == "object"
                and not isinstance(value, dict)
                or kind == "boolean"
                and type(value) != bool
                or kind == "integer"
                and (type(value) != int or value < 1)
            ):
                raise ValueError(f"Invalid {key}")
        match name:
            case "finflow_ingest_report":
                report = FinancialDocumentParser().parse(arguments["path"], **arguments.get("metadata", {}))
                result = self.index.ingest(report)
                self.hits.clear()
                self.calculations.clear()
                return result
            case "finflow_hybrid_search":
                response = self.index.search(**arguments)
                self.hits.update((h.citation_id, h) for h in response.hits)
                return asdict(response)
            case "finflow_calc_metrics":
                result = FinancialCalculator().calculate(**arguments)
                self.calculations.append(result)
                return asdict(result)
            case "finflow_verify_citations":
                return asdict(CitationVerifier().verify(arguments["draft"], self.hits.values(), self.calculations))

    def dispatch(self, request):
        if isinstance(request, list) and request:
            return [r for item in request if (r := self.dispatch(item)) is not None] or None
        if (
            not isinstance(request, dict)
            or request.get("jsonrpc") != "2.0"
            or not isinstance(request.get("method"), str)
        ):
            return error(None, -32600, "Invalid Request")
        method = request["method"]
        params = request.get("params", {})
        if "id" not in request:
            return None
        rid = request["id"]
        if not isinstance(params, dict):
            return error(rid, -32602, "Invalid params")
        match method:
            case "initialize":
                version = params.get("protocolVersion")
                if version not in ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"):
                    version = "2025-06-18"
                result = {
                    "protocolVersion": version,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "finflow", "version": "0.1.0"},
                }
            case "ping":
                result = {}
            case "tools/list":
                result = {"tools": list(TOOLS.values())}
            case "tools/call":
                name = params.get("name")
                if not isinstance(name, str) or name not in TOOLS:
                    return error(rid, -32602, "Unknown tool")
                try:
                    data = self.call_tool(name, params.get("arguments", {}))
                    text = json.dumps(data, ensure_ascii=False, allow_nan=False)
                    result = {"content": [{"type": "text", "text": text}], "structuredContent": data, "isError": False}
                except Exception as exc:
                    result = {"isError": True, "content": [{"type": "text", "text": str(exc)}]}
            case _:
                return error(rid, -32601, "Method not found")
        return {"jsonrpc": "2.0", "id": rid, "result": result}


def error(rid, code, message):
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def serve(server, source, sink):
    while line := source.readline():
        if not line.strip():
            continue
        framed = line.lower().startswith(b"content-length:")
        try:
            if framed:
                length = int(line.split(b":", 1)[1])
                while source.readline().strip():
                    pass
                if length < 0:
                    raise ValueError("Negative length")
                line = source.read(length)
            request = json.loads(line.decode("utf-8"))
        except ValueError:
            response = error(None, -32700, "Parse error")
        else:
            response = server.dispatch(request)
        if response is not None:
            data = json.dumps(response, ensure_ascii=False).encode("utf-8")
            if framed:
                sink.write(f"Content-Length: {len(data)}\r\n\r\n".encode("ascii") + data)
            else:
                sink.write(data + b"\n")
            sink.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default=":memory:")
    server = FinFlowMCPServer(parser.parse_args().db_path)
    try:
        serve(server, sys.stdin.buffer, sys.stdout.buffer)
    finally:
        server.index.close()
