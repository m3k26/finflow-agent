"""Run-scoped tool repetition checks and draft verification guidance."""

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from threading import RLock


@dataclass(frozen=True)
class LoopDecision:
    count: int
    tripped: bool = False
    hint: str = ""


class LoopCircuitBreaker:
    def __init__(self, warn_threshold=2, trip_threshold=3):
        self.warn_threshold = warn_threshold
        self.trip_threshold = trip_threshold
        self.history = {}
        self.lock = RLock()

    def reset(self, thread_id, run_id):
        with self.lock:
            self.history.pop((thread_id, run_id), None)

    def check(self, thread_id, run_id, tool_name, arguments):
        text = json.dumps(dict(arguments), ensure_ascii=False, sort_keys=True, default=str)
        text = re.sub(r"\s+|[?？。]", "", text.casefold())
        # A single changed digit may be a new fiscal year or a different input.
        key = (tool_name, tuple(re.findall(r"\d+", text)))
        with self.lock:
            calls = self.history.setdefault((thread_id, run_id), {}).setdefault(key, {})
            previous = text
            if text not in calls and "search" in tool_name:
                previous = next((s for s in calls if SequenceMatcher(None, s, text).ratio() >= 0.95), text)
            count = calls[previous] = calls.get(previous, 0) + 1
        if count >= self.trip_threshold:
            return LoopDecision(
                count, True, "Repeated call blocked. Use existing evidence or report the unresolved gap."
            )
        if count >= self.warn_threshold:
            return LoopDecision(count, False, "Repeated call. Change the scope or metric before trying again.")
        return LoopDecision(count)


class NumericalGuardrail:
    def check(self, draft, tools_used=()):
        if any("finflow_calc_metrics" in name for name in tools_used):
            return None
        text = re.sub(r"\[FIN-[^\]]+\]", "", draft)
        if len(re.findall(r"\d+(?:[.,]\d+)*", text)) >= 2 and re.search(
            r"%|％|百分|同比|环比|增长|下降|增速|growth|grew|declin|increase|percent|yoy|qoq|cagr", text, re.IGNORECASE
        ):
            return (
                "Unverified calculation. Call finflow_calc_metrics with the cited inputs and consistent units, "
                "then run finflow_verify_citations before publishing."
            )
        return None
