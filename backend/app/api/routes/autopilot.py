"""The open-ended agent over HTTP. Runs stream NDJSON events (see agents/autopilot.py)."""
import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import tools
from app.agents import autopilot
from app.config import settings
from app.database import SessionLocal, get_db
from app.database.models import AgentSession
from app.llm import chat
from app.services import accounts

router = APIRouter(prefix="/api/autopilot", tags=["autopilot"])


class MessageRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)
    session_id: int | None = None
    dataset_id: int | None = None  # the one open in the app
    model: str | None = None
    auto_approve: bool = False


class DecisionRequest(BaseModel):
    call_id: str
    approve: bool
    auto_approve: bool = False


def _stream(db: Session, events, first: dict | None = None) -> StreamingResponse:
    def gen():
        try:
            if first:
                yield json.dumps(first) + "\n"
            for e in events:
                yield json.dumps(e, default=str) + "\n"
        finally:
            events.close()
            db.close()
    return StreamingResponse(gen(), media_type="application/x-ndjson")


def _start(db: Session, fn, *args) -> StreamingResponse:
    try:
        return _stream(db, fn(db, *args))
    except autopilot.Busy as exc:
        db.close()
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/config")
def config() -> dict:
    return {"models": chat.options() + [{"id": autopilot.BUILTIN, "label": "Built-in rules · no AI model", "local": True}],
            "local_mode": settings.local_mode, "folders": [str(p) for p in settings.allowed_folders] if settings.local_mode else [],
            "tools": [{"name": t.name, "description": t.description, "risk": t.risk} for t in tools.available()]}


@router.post("/message")
def message(body: MessageRequest) -> StreamingResponse:
    db = SessionLocal()
    try:
        accounts.spend(db, "messages")
    except accounts.LimitReached:
        db.close()
        raise
    if body.session_id:
        row = db.get(AgentSession, body.session_id)
        if row is None:
            db.close()
            raise HTTPException(status_code=404, detail="Chat not found")
    else:
        row = AgentSession(title=body.text.strip()[:80], events=[])
        db.add(row)
        db.commit()
    return _start(db, autopilot.send, row, body.text.strip(), body.model, body.auto_approve, body.dataset_id)


@router.post("/sessions/{session_id}/decision")
def decision(session_id: int, body: DecisionRequest) -> StreamingResponse:
    db = SessionLocal()
    row = db.get(AgentSession, session_id)
    if row is None:
        db.close()
        raise HTTPException(status_code=404, detail="Chat not found")
    return _start(db, autopilot.decide, row, body.call_id, body.approve, body.auto_approve)


@router.get("/sessions")
def sessions(db: Session = Depends(get_db)) -> list[dict]:
    rows = db.scalars(select(AgentSession).order_by(AgentSession.updated_at.desc()).limit(100)).all()
    return [{"id": r.id, "title": r.title, "status": r.status, "updated_at": r.updated_at.isoformat()} for r in rows]


@router.get("/sessions/{session_id}")
def session(session_id: int, db: Session = Depends(get_db)) -> dict:
    r = db.get(AgentSession, session_id)
    if r is None:
        raise HTTPException(status_code=404, detail="Chat not found")
    return {"id": r.id, "title": r.title, "status": r.status, "events": r.events}


@router.delete("/sessions/{session_id}")
def remove(session_id: int, db: Session = Depends(get_db)) -> dict:
    r = db.get(AgentSession, session_id)
    if r is None:
        raise HTTPException(status_code=404, detail="Chat not found")
    autopilot.forget(session_id)
    db.delete(r)
    db.commit()
    return {"deleted": session_id}
