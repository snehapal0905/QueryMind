"""Qdrant vector store (embedded/local mode — no server needed; point QDRANT_URL at a
server for production). One collection, `querymind_knowledge`, filtered by dataset_id."""
from __future__ import annotations

import atexit
import os
import re
import uuid
from functools import lru_cache

from app.config import settings
from app.rag.chunking import Chunk
from app.rag.embeddings import DIM, get_embedder


class _Lazy:
    """qdrant_client takes seconds to import, so it is loaded on first use, not at start-up."""

    def __getattr__(self, name):
        from qdrant_client import models as real
        return getattr(real, name)


models = _Lazy()


def server_url() -> str:
    return os.getenv("QDRANT_URL", "").strip()


def _collection_name() -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", get_embedder().name.lower()).strip("_")
    return f"querymind_knowledge__{slug}"


@lru_cache(maxsize=1)
def get_client():
    from qdrant_client import QdrantClient
    url = server_url()
    if url:
        client = QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY", "").strip() or None, timeout=20)
    else:
        try:
            client = QdrantClient(path=str(settings.vector_dir))
        except RuntimeError as exc:
            # Local Qdrant allows one process per folder. When the web app is running and an MCP
            # client starts QueryMind too, the second one uses memory; ingestion.ensure_indexed()
            # rebuilds what it needs from the metadata database.
            if "already accessed" not in str(exc):
                raise
            client = QdrantClient(":memory:")
    name = _collection_name()
    if not client.collection_exists(name):
        try:
            client.create_collection(name, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))
        except Exception:  # another server process may have made it a moment ago
            if not client.collection_exists(name):
                raise
    if url:  # every search filters by dataset; embedded Qdrant has no indexes
        client.create_payload_index(name, field_name="dataset_id", field_schema=models.PayloadSchemaType.INTEGER)
    atexit.register(client.close)
    return client


def _point_id(dataset_id: int, text: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{dataset_id}:{text}"))


def upsert_chunks(dataset_id: int, chunks: list[Chunk]) -> int:
    if not chunks:
        return 0
    vectors = get_embedder().encode([c.text for c in chunks])
    points = [
        models.PointStruct(
            id=_point_id(dataset_id, c.text), vector=v.tolist(),
            payload={"dataset_id": dataset_id, "text": c.text, "content_type": c.content_type,
                     "table_name": c.table_name, "column_name": c.column_name, **c.extra},
        )
        for c, v in zip(chunks, vectors)
    ]
    get_client().upsert(_collection_name(), points=points)
    return len(points)


def _filter(dataset_id: int) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key="dataset_id", match=models.MatchValue(value=dataset_id))])


def all_payloads(dataset_id: int) -> list[dict]:
    out, offset = [], None
    while True:
        points, offset = get_client().scroll(_collection_name(), scroll_filter=_filter(dataset_id),
                                             limit=256, offset=offset, with_payload=True)
        out += [{"id": str(p.id), **p.payload} for p in points]
        if offset is None:
            return out


def dense_search(dataset_id: int, query: str, limit: int = 10) -> list[dict]:
    vec = get_embedder().encode([query])[0].tolist()
    res = get_client().query_points(_collection_name(), query=vec, query_filter=_filter(dataset_id),
                                    limit=limit, with_payload=True)
    return [{"id": str(p.id), "score": float(p.score), **p.payload} for p in res.points]


def delete_dataset(dataset_id: int) -> None:
    get_client().delete(_collection_name(), points_selector=models.FilterSelector(filter=_filter(dataset_id)))


def has_dataset(dataset_id: int) -> bool:
    return get_client().count(_collection_name(), count_filter=_filter(dataset_id)).count > 0
