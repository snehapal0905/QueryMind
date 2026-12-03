"""FastAPI entry point: `uvicorn app.main:app --reload` from the backend folder."""
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import agent, datasets, ml, rag, reports, sql
from app.config import settings
from app.database import init_db

settings.ensure_dirs()
init_db()

@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load the embedding model in the background so the first question is fast.
    from app.rag.embeddings import get_embedder
    threading.Thread(target=lambda: get_embedder().encode(["warm up"]), daemon=True).start()
    yield


app = FastAPI(
    lifespan=lifespan,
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
app.include_router(agent.router)
app.include_router(reports.router)


@app.get("/api/health")
def health() -> dict:
    from app.llm import client as llm
    from app.rag.embeddings import get_embedder
    return {"status": "ok", "llm": llm.model_name(), "llm_enabled": llm.is_available(),
            "embedder": get_embedder().name, "vector_store": "qdrant (local)",
            "sql_engine": "duckdb", "app_db": settings.sqlalchemy_url.split(":")[0]}
