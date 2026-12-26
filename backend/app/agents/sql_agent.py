"""RAG Retriever + SQL Agent + Result Validator + SQL Repair.

retriever  -> hybrid search over schema/metric/example chunks
sql_agent  -> generate SQL grounded in that context
validator  -> SQLGlot policy check + execute + sanity checks on the result
repair     -> regenerate with the error messages (LLM), or fall back to the rule-based
              generator; bounded by MAX_SQL_RETRIES, then an explicit failure state.
"""
from __future__ import annotations

import time

from app.agents.context import RunContext
from app.agents.state import MAX_SQL_RETRIES, AgentState, step
from app.rag import ingestion, retrieval
from app.sql.executor import safe_execute
from app.sql.generator import generate_sql


def sql_question(state: AgentState) -> str:
    """The planner may rewrite broad requests ("analyse this dataset") into a concrete SQL question."""
    return (state.get("plan") or {}).get("sql_question") or state["question"]


def make_retriever(ctx: RunContext):
    def retriever(state: AgentState) -> dict:
        t0 = time.perf_counter()
        ingestion.ensure_indexed(ctx.dataset)
        context = retrieval.build_context(ctx.dataset.id, sql_question(state))
        found = [h.get("column_name") or h["content_type"] for h in context["hits"][:5]]
        summary = f"Retrieved {len(context['hits'])} chunks (hybrid dense+BM25, RRF): {', '.join(map(str, found))}"
        if context["examples"]:
            summary += f"; {len(context['examples'])} similar past question(s)"
        return {"rag_context": context, "trace": step("RAG Retriever", summary, t0, detail=context)}
    return retriever


def make_sql_agent(ctx: RunContext):
    def sql_agent(state: AgentState) -> dict:
        t0 = time.perf_counter()
        ds = ctx.dataset
        gen = generate_sql(sql_question(state), ds.table_name, ds.profile, state.get("rag_context", {}))
        attempt = {k: gen.get(k, []) for k in ("sql", "explanation", "generator", "notes")}
        return {"sql": {"attempts": [attempt], "final": None}, "sql_retries": 0,
                "trace": step("SQL Agent", f"Generated SQL with {gen['generator']}", t0, detail=attempt)}
    return sql_agent


def _sanity(result: dict) -> list[str]:
    if result["row_count"] == 0:
        return ["Query returned no rows — filters may be too strict."]
    if result["row_count"] == 1 and all(v is None for v in result["rows"][0]):
        return ["Query returned only NULL values."]
    return []


def make_validator(ctx: RunContext):
    def validator(state: AgentState) -> dict:
        t0 = time.perf_counter()
        sql_state = dict(state["sql"])
        attempts = list(sql_state["attempts"])
        current = dict(attempts[-1])
        out = safe_execute(ctx.db, ctx.dataset, current["sql"], sql_question(state), ctx.agent_run_id)
        errors = out["errors"] or (_sanity(out["result"]) if out["ok"] else [])
        current.update(sql=out["sql"], ok=not errors, errors=errors, result=out["result"])
        attempts[-1] = current
        sql_state["attempts"] = attempts
        if not errors:
            sql_state["final"] = current
            if not current.get("notes"):  # only learn from questions that were fully understood
                ingestion.remember_example(ctx.dataset, sql_question(state), out["sql"])  # Vanna-style memory
            r = out["result"]
            msg = f"Valid read-only query; {r['row_count']} row(s) in {r['execution_ms']} ms"
            return {"sql": sql_state, "trace": step("Result Validator", msg, t0, detail={"sql": out["sql"]})}
        retries = state.get("sql_retries", 0)
        status = "retrying" if retries < MAX_SQL_RETRIES else "failed"
        return {"sql": sql_state, "trace": step("Result Validator", f"Rejected: {errors[0]}", t0, status=status,
                                                detail={"errors": errors, "sql": out["sql"]})}
    return validator


def make_repair(ctx: RunContext):
    def repair(state: AgentState) -> dict:
        t0 = time.perf_counter()
        ds = ctx.dataset
        sql_state = dict(state["sql"])
        last = sql_state["attempts"][-1]
        retries = state.get("sql_retries", 0) + 1
        # First repair asks the LLM to fix its own SQL; the last one uses the deterministic generator.
        gen = generate_sql(sql_question(state), ds.table_name, ds.profile, state.get("rag_context", {}),
                           previous_sql=last["sql"], errors=last["errors"],
                           force_rules=retries >= MAX_SQL_RETRIES or last.get("generator") == "rule-based")
        attempt = {k: gen.get(k, []) for k in ("sql", "explanation", "generator", "notes")}
        sql_state["attempts"] = sql_state["attempts"] + [attempt]
        return {"sql": sql_state, "sql_retries": retries,
                "trace": step("SQL Repair", f"Retry {retries}/{MAX_SQL_RETRIES} using {gen['generator']}", t0,
                              detail=attempt)}
    return repair


def route_after_validation(state: AgentState) -> str:
    if state["sql"].get("final"):
        return "valid"
    if state.get("sql_retries", 0) < MAX_SQL_RETRIES:
        return "repair"
    return "give_up"
