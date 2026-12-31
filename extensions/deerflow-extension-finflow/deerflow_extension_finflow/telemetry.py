"""Metrics for the application and each active run."""

from dataclasses import asdict, dataclass


@dataclass
class FinFlowTelemetry:
    tool_calls: int = 0
    cache_hits: int = 0
    crag_rewrites: int = 0
    loop_breaks: int = 0
    citation_checks: int = 0
    latency_ms: float = 0
    model_calls: int = 0
    tasks_started: int = 0
    tasks_stopped: int = 0

    def record(self, **values):
        for name, value in values.items():
            setattr(self, name, getattr(self, name) + value)

    def snapshot(self):
        return asdict(self)
