from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.dependencies import get_dataset
from app.database import get_db
from app.database.models import Dataset, SqlQuery
from app.sql.executor import safe_execute

router = APIRouter(prefix="/api/datasets/{dataset_id}/sql", tags=["sql"])


class SqlRequest(BaseModel):
    sql: str


@router.post("")
def run_sql(body: SqlRequest, ds: Dataset = Depends(get_dataset), db: Session = Depends(get_db)) -> dict:
    """SQL Explorer: the same validator the agents use also guards hand-written SQL."""
    return safe_execute(db, ds, body.sql, question="(manual)")


@router.get("/history")
def sql_history(ds: Dataset = Depends(get_dataset), db: Session = Depends(get_db)) -> list[dict]:
    rows = db.scalars(select(SqlQuery).where(SqlQuery.dataset_id == ds.id)
                      .order_by(SqlQuery.created_at.desc()).limit(50)).all()
    return [{"id": q.id, "question": q.question, "query": q.query, "success": q.success,
             "error": q.error, "execution_time_ms": q.execution_time_ms,
             "created_at": q.created_at.isoformat()} for q in rows]
