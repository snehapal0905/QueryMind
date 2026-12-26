"""Hybrid retrieval = dense (Qdrant cosine) + sparse (BM25) fused with Reciprocal Rank Fusion.

Why hybrid? Dense search understands meaning ("money made" ~ revenue) while BM25 nails
exact identifiers ("unit_price", "region"). RRF merges the two ranked lists without
having to calibrate their very different score scales:

    RRF(d) = sum over lists of  1 / (k + rank_list(d)),   k = 60
"""
from __future__ import annotations

from rank_bm25 import BM25Okapi

from app.rag import vector_store
from app.rag.embeddings import tokenize

RRF_K = 60
SYNONYMS = {
    "sales": ["revenue", "amount"], "revenue": ["sales", "income"], "money": ["revenue"],
    "earn": ["revenue"], "income": ["revenue"], "customers": ["customer"], "buyers": ["customer"],
    "orders": ["order"], "transactions": ["order", "transaction"], "monthly": ["month", "date"],
    "month": ["date"], "year": ["date"], "trend": ["date"], "leave": ["churn"], "cancel": ["churn"],
}


def _expand(query: str) -> list[str]:
    toks = tokenize(query)
    return toks + [s for t in toks for s in SYNONYMS.get(t, [])]


def sparse_search(dataset_id: int, query: str, limit: int = 10) -> list[dict]:
    docs = vector_store.all_payloads(dataset_id)
    if not docs:
        return []
    bm25 = BM25Okapi([tokenize(d["text"]) for d in docs])
    scores = bm25.get_scores(_expand(query))
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [{**d, "score": float(s)} for d, s in ranked[:limit] if s > 0]


def rrf(*ranked_lists: list[dict], k: int = RRF_K) -> list[dict]:
    fused: dict[str, dict] = {}
    for lst in ranked_lists:
        for rank, doc in enumerate(lst, start=1):
            entry = fused.setdefault(doc["id"], {**doc, "rrf": 0.0})
            entry["rrf"] += 1.0 / (k + rank)
    return sorted(fused.values(), key=lambda d: d["rrf"], reverse=True)


def retrieve(dataset_id: int, query: str, k: int = 8, mode: str = "hybrid") -> list[dict]:
    if mode == "dense":
        return vector_store.dense_search(dataset_id, query, k)
    if mode == "sparse":
        return sparse_search(dataset_id, query, k)
    dense = vector_store.dense_search(dataset_id, query, 20)
    sparse = sparse_search(dataset_id, query, 20)
    return rrf(dense, sparse)[:k]


def build_context(dataset_id: int, query: str, k: int = 8) -> dict:
    """Retrieve and group into the pieces the SQL prompt needs."""
    hits = retrieve(dataset_id, query, k)
    examples = [h for h in retrieve(dataset_id, query, 20) if h["content_type"] == "example"][:2]
    return {
        "hits": [{"text": h["text"], "content_type": h["content_type"], "column_name": h.get("column_name"),
                  "score": round(h.get("rrf", h.get("score", 0.0)), 4)} for h in hits],
        "columns": [h["column_name"] for h in hits if h["content_type"] == "column"],
        "metrics": [{"name": h["metric"], "sql": h["sql"]} for h in hits if h["content_type"] == "metric"],
        "examples": [{"question": e["question"], "sql": e["sql"]} for e in examples],
    }


def rerank(query: str, docs: list[dict]) -> list[dict]:
    """Fuse dense and BM25 ranks computed over one shared candidate list."""
    if not docs:
        return []
    from app.rag.embeddings import get_embedder
    vecs = get_embedder().encode([query] + [d["text"] for d in docs])
    dense = sorted(zip(docs, vecs[1:] @ vecs[0]), key=lambda x: -x[1])
    q = set(_expand(query))
    lexical = [(d, len(q & set(tokenize(d["text"])))) for d in docs]
    lexical = sorted([x for x in lexical if x[1]], key=lambda x: -x[1])
    fused = rrf([d for d, _ in dense], [d for d, _ in lexical])
    return [{**d, "score": round(d["rrf"], 4)} for d in fused]
