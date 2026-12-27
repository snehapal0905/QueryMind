from fastapi import APIRouter, Depends, Query

from app.api.dependencies import get_dataset
from app.database.models import Dataset
from app.rag import ingestion, retrieval, vector_store

router = APIRouter(prefix="/api/datasets/{dataset_id}/knowledge", tags=["rag"])


@router.get("")
def list_chunks(ds: Dataset = Depends(get_dataset)) -> list[dict]:
    """Everything QueryMind 'knows' about this dataset (schema, metrics, past examples)."""
    ingestion.ensure_indexed(ds)
    return [{k: v for k, v in p.items() if k != "dataset_id"} for p in vector_store.all_payloads(ds.id)]


@router.get("/search")
def search(q: str, mode: str = Query("hybrid", pattern="^(hybrid|dense|sparse)$"), k: int = 8,
           ds: Dataset = Depends(get_dataset)) -> list[dict]:
    ingestion.ensure_indexed(ds)
    hits = retrieval.retrieve(ds.id, q, k, mode)
    return [{"text": h["text"], "content_type": h["content_type"],
             "score": round(h.get("rrf", h.get("score", 0.0)), 4)} for h in hits]
