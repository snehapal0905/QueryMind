"""Shared LangGraph state. Every agent reads what it needs and writes its own keys.

`trace` uses an additive reducer, so each node appends a step and the UI can show the
full execution timeline (agent observability)."""
from __future__ import annotations

import operator
import time
from typing import Annotated, Any, TypedDict

MAX_SQL_RETRIES = 2
ML_TASKS = ("prediction", "anomaly_detection", "clustering", "forecasting")


class AgentState(TypedDict, total=False):
    question: str
    dataset_id: int
    plan: dict[str, Any]
    profile_summary: dict[str, Any]
    rag_context: dict[str, Any]
    sql: dict[str, Any]           # {"attempts": [...], "final": {...} | None}
    sql_retries: int
    ml_results: dict[str, Any]
    ml_errors: list[str]
    insights: dict[str, Any]
    review: dict[str, Any]
    charts: list[dict]
    status: str
    trace: Annotated[list[dict], operator.add]


def step(agent: str, summary: str, started: float, status: str = "completed", detail: Any = None) -> list[dict]:
    return [{"agent": agent, "status": status, "summary": summary, "detail": detail,
             "ms": round((time.perf_counter() - started) * 1000, 1)}]
