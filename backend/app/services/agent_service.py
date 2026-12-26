"""Run the agent graph for a question, persist the run, and stream progress."""
from __future__ import annotations

import time
from collections.abc import Iterator

from sqlalchemy.orm import Session

from app.agents.context import RunContext
from app.agents.graph import build_graph
from app.database.models import AgentRun, Conversation, Dataset, Insight, Message
from app.llm import client as llm
from app.llm.hinglish import to_english


def _conversation(db: Session, ds: Dataset, question: str, conversation_id: int | None) -> Conversation:
    conv = db.get(Conversation, conversation_id) if conversation_id else None
    if conv is None:
        conv = Conversation(project_id=ds.project_id, title=question[:120])
        db.add(conv)
        db.commit()
    return conv


def _public(state: dict) -> dict:
    sql = state.get("sql") or {}
    return {
        "question": state.get("question"), "status": state.get("status", "completed"),
        "plan": state.get("plan"), "profile_summary": state.get("profile_summary"),
        "rag_context": state.get("rag_context"), "sql": sql or None,
        "ml_results": state.get("ml_results") or {}, "insights": state.get("insights"),
        "charts": state.get("charts") or [], "review": state.get("review"), "trace": state.get("trace", []),
        "llm": llm.model_name(),
    }


def stream_run(db: Session, ds: Dataset, question: str, conversation_id: int | None = None) -> Iterator[dict]:
    """Yields {"event": "step", ...} as each agent finishes, then {"event": "result", ...}."""
    conv = _conversation(db, ds, question, conversation_id)
    db.add(Message(conversation_id=conv.id, role="user", content=question))
    run = AgentRun(conversation_id=conv.id, dataset_id=ds.id, question=question, status="running")
    db.add(run)
    db.commit()
    yield {"event": "start", "run_id": run.id, "conversation_id": conv.id}

    graph = build_graph(RunContext(dataset=ds, db=db, agent_run_id=run.id))
    if not llm.is_available():
        question = to_english(question)
    state: dict = {"question": question, "dataset_id": ds.id, "trace": []}
    t0 = time.perf_counter()
    try:
        for update in graph.stream(state, stream_mode="updates"):
            for node, delta in update.items():
                for key, value in (delta or {}).items():
                    state[key] = state.get(key, []) + value if key == "trace" else value
                for s in (delta or {}).get("trace", []):
                    yield {"event": "step", "node": node, **s}
    except Exception as exc:  # surface unexpected failures as an explicit failed run
        state["status"] = "failed"
        state["trace"] = state.get("trace", []) + [{"agent": "System", "status": "failed",
                                                    "summary": f"{type(exc).__name__}: {exc}", "ms": 0}]
        yield {"event": "step", "node": "system", **state["trace"][-1]}

    result = _public(state)
    run.status = result["status"]
    run.plan = result["plan"] or {}
    run.trace = result["trace"]
    run.duration_ms = round((time.perf_counter() - t0) * 1000, 1)
    run.result = {k: result[k] for k in ("insights", "charts", "review", "sql", "ml_results", "plan")}
    for f in (result["insights"] or {}).get("findings", []):
        db.add(Insight(agent_run_id=run.id, finding=f["finding"], evidence=f.get("evidence", "")))
    db.add(Message(conversation_id=conv.id, role="assistant",
                   content=(result["insights"] or {}).get("summary", "")))
    db.commit()
    yield {"event": "result", "run_id": run.id, "conversation_id": conv.id,
           "duration_ms": run.duration_ms, **result}


def run_once(db: Session, ds: Dataset, question: str, conversation_id: int | None = None) -> dict:
    final = {}
    for event in stream_run(db, ds, question, conversation_id):
        if event["event"] == "result":
            final = event
    return final
