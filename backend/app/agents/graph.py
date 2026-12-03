"""The LangGraph workflow.

    START -> planner -> data_analyst ─┬─(sql task)──> rag_retriever -> sql_agent -> validator ─┬─ valid ──┐
                                      │                                         ^              ├─ repair ─> sql_repair
                                      │                                         └──────────────┘          │
                                      │                                              give_up ─────────────┤
                                      ├─(ML only)──────────────────────────────────────────────> ml_agent ─┤
                                      └─(nothing)────────────────────────────────────────────────────────> insight_agent -> reviewer -> END

Pure SQL questions skip the ML agent; ML-only questions skip SQL generation; the
repair loop is bounded by MAX_SQL_RETRIES.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.agents.analyst import make_analyst
from app.agents.context import RunContext
from app.agents.insight_agent import make_insight_agent
from app.agents.ml_agent import make_ml_agent
from app.agents.planner import make_planner
from app.agents.reviewer import make_reviewer
from app.agents.sql_agent import make_repair, make_retriever, make_sql_agent, make_validator, route_after_validation
from app.agents.state import ML_TASKS, AgentState


def _has_ml(state: AgentState) -> bool:
    return any(t in ML_TASKS for t in state["plan"]["tasks"])


def route_after_analyst(state: AgentState) -> str:
    if "sql" in state["plan"]["tasks"]:
        return "sql"
    return "ml" if _has_ml(state) else "insight"


def route_after_sql(state: AgentState) -> str:
    decision = route_after_validation(state)
    if decision == "repair":
        return "repair"
    return "ml" if _has_ml(state) else "insight"


def build_graph(ctx: RunContext):
    g = StateGraph(AgentState)
    g.add_node("planner", make_planner(ctx))
    g.add_node("data_analyst", make_analyst(ctx))
    g.add_node("rag_retriever", make_retriever(ctx))
    g.add_node("sql_agent", make_sql_agent(ctx))
    g.add_node("validator", make_validator(ctx))
    g.add_node("sql_repair", make_repair(ctx))
    g.add_node("ml_agent", make_ml_agent(ctx))
    g.add_node("insight_agent", make_insight_agent(ctx))
    g.add_node("reviewer", make_reviewer(ctx))

    g.add_edge(START, "planner")
    g.add_edge("planner", "data_analyst")
    g.add_conditional_edges("data_analyst", route_after_analyst,
                            {"sql": "rag_retriever", "ml": "ml_agent", "insight": "insight_agent"})
    g.add_edge("rag_retriever", "sql_agent")
    g.add_edge("sql_agent", "validator")
    g.add_conditional_edges("validator", route_after_sql,
                            {"repair": "sql_repair", "ml": "ml_agent", "insight": "insight_agent"})
    g.add_edge("sql_repair", "validator")
    g.add_edge("ml_agent", "insight_agent")
    g.add_edge("insight_agent", "reviewer")
    g.add_edge("reviewer", END)
    return g.compile()


def mermaid() -> str:
    """Graph diagram for docs/UI."""
    class _Dummy:
        dataset = None
    return build_graph(_Dummy()).get_graph().draw_mermaid()
