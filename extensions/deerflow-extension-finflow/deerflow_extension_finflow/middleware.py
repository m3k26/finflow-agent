"""LangChain adapter, imported only by the full host."""

import json

from deerflow_extension_api import AgentScope, MiddlewarePlacement, Placement
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

from .guardrails import NumericalGuardrail


class FinFlowGuardrailMiddleware(AgentMiddleware):
    def __init__(self, service):
        self.service = service

    def before_call(self, request):
        ctx = request.runtime.context or {}
        key = (ctx.get("thread_id"), ctx.get("run_id"))
        call = request.tool_call
        if not all(key) or "finflow_" not in call["name"]:
            return None
        decision = self.service.breaker.check(*key, call["name"], call["args"])
        if decision.tripped:
            self.service.record(key, loop_breaks=1)
            return ToolMessage(
                content=json.dumps({"blocked": True, "hint": decision.hint}),
                tool_call_id=call["id"],
                name=call["name"],
                status="error",
            )
        return decision.hint

    @staticmethod
    def annotate(result, hint):
        if hint and isinstance(result, ToolMessage):
            return result.model_copy(update={"content": result.text + "\n" + hint})
        return result

    async def awrap_tool_call(self, request, handler):
        hint = self.before_call(request)
        if isinstance(hint, ToolMessage):
            return hint
        return self.annotate(await handler(request), hint)

    def wrap_tool_call(self, request, handler):
        hint = self.before_call(request)
        if isinstance(hint, ToolMessage):
            return hint
        return self.annotate(handler(request), hint)

    def after_model(self, state, runtime):
        messages = state.get("messages", [])
        if not messages or getattr(messages[-1], "tool_calls", None):
            return None
        draft = messages[-1]
        tools = []
        for message in reversed(messages[:-1]):
            if message.type == "human":
                break
            if isinstance(message, ToolMessage) and message.status == "success":
                tools.append(message.name or "")
        if not any("finflow_" in name for name in tools):
            return None
        hint = NumericalGuardrail().check(draft.text, tools)
        if hint:
            return {"messages": [draft.model_copy(update={"content": draft.text + "\n\n" + hint})]}

    async def aafter_model(self, state, runtime):
        return self.after_model(state, runtime)


class GuardrailContributor:
    def __init__(self, service):
        self.service = service

    def contribute_middlewares(self, app_store, ctx):
        return (MiddlewarePlacement(FinFlowGuardrailMiddleware(self.service), Placement.TOOL_VISIBLE, AgentScope.BOTH),)
