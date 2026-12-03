"""FastAPI entry point: `uvicorn app.main:app --reload` from the backend folder."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import datasets, ml, rag, sql
from app.config import settings
from app.database import init_db

settings.ensure_dirs()
init_db()

app = FastAPI(
    title="QueryMind AI",
    description="Autonomous AI data scientist: RAG + Text-to-SQL + ML + agents.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(datasets.router)
app.include_router(sql.router)
app.include_router(rag.router)
app.include_router(ml.router)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "llm_provider": settings.llm_provider}
