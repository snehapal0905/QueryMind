import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.graph import mermaid
from app.database import SessionLocal, get_db
from app.database.models import AgentRun, Dataset
from app.services import accounts, agent_service

router = APIRouter(prefix="/api/agent", tags=["agent"])


class AskRequest(BaseModel):
    dataset_id: int
    question: str = Field(min_length=3, max_length=1000)
    conversation_id: int | None = None


def _dataset(db: Session, dataset_id: int) -> Dataset:
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return ds


@router.post("/run")
def run(body: AskRequest, db: Session = Depends(get_db)) -> dict:
    accounts.spend(db, "messages")
    return agent_service.run_once(db, _dataset(db, body.dataset_id), body.question, body.conversation_id)


@router.post("/stream")
def stream(body: AskRequest) -> StreamingResponse:
    """NDJSON stream: one JSON object per line as each agent finishes (live trace in the UI)."""
    db = SessionLocal()
    try:
        ds = _dataset(db, body.dataset_id)
        accounts.spend(db, "messages")
    except (HTTPException, accounts.LimitReached):
        db.close()
        raise

    def gen():
        try:
            for event in agent_service.stream_run(db, ds, body.question, body.conversation_id):
                yield json.dumps(event, default=str) + "\n"
        finally:
            db.close()

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@router.get("/runs")
def runs(dataset_id: int | None = None, db: Session = Depends(get_db)) -> list[dict]:
    q = select(AgentRun).order_by(AgentRun.started_at.desc()).limit(100)
    if dataset_id:
        q = q.where(AgentRun.dataset_id == dataset_id)
    return [{"id": r.id, "dataset_id": r.dataset_id, "question": r.question, "status": r.status,
             "tasks": (r.plan or {}).get("tasks", []), "steps": len(r.trace or []), "duration_ms": r.duration_ms,
             "started_at": r.started_at.isoformat()} for r in db.scalars(q).all()]


@router.get("/runs/{run_id}")
def run_detail(run_id: int, db: Session = Depends(get_db)) -> dict:
    r = db.get(AgentRun, run_id)
    if r is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return {"id": r.id, "dataset_id": r.dataset_id, "question": r.question, "status": r.status,
            "trace": r.trace, "duration_ms": r.duration_ms, "started_at": r.started_at.isoformat(), **(r.result or {})}


@router.get("/graph")
def graph() -> dict:
    return {"mermaid": mermaid()}
