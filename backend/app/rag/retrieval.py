"""Hybrid retrieval = dense (Qdrant cosine) + sparse (BM25) fused with Reciprocal Rank Fusion.

Why hybrid? Dense search understands meaning ("money made" ~ revenue) while BM25 nails
exact identifiers ("unit_price", "region"). RRF merges the two ranked lists without
having to calibrate their very different score scales:

    RRF(d) = sum over lists of  1 / (k + rank_list(d)),   k = 60

On wide tables both lists are full of look-alikes ("region_manager" for "region"), so hybrid
search also links the question to the schema directly (`schema_links`) and ranks those columns first.
"""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from app.rag import vector_store
from app.rag.embeddings import tokenize

RRF_K = 60
LINK_BONUS = 0.05  # more than two first places (2/61), so a linked column outranks any look-alike
_TIME = re.compile(r"\b(month|monthly|year|yearly|annual|quarter|quarterly|week|weekly|day|daily|date|trend|when|(?:19|20)\d\d)\b")
SYNONYMS = {
    "sales": ["revenue", "amount"], "revenue": ["sales", "income"], "money": ["revenue"],
    "earn": ["revenue"], "income": ["revenue"], "customers": ["customer"], "buyers": ["customer"],
    "orders": ["order"], "transactions": ["order", "transaction"], "monthly": ["month", "date"],
    "month": ["date"], "year": ["date"], "trend": ["date"], "leave": ["churn"], "cancel": ["churn"],
}


def _expand(query: str) -> list[str]:
    toks = tokenize(query)
    return toks + [s for t in toks for s in SYNONYMS.get(t, [])]


def _stem(word: str) -> str:
    return word[:-1] if word.endswith("s") and not word.endswith("ss") else word


def schema_links(docs: list[dict], query: str) -> set[str]:
    """IDs of the column chunks a question points at: its whole name is said, one of its values is said, it is the
    date column of a question about time, or the formula of a metric that is asked for uses it."""
    q = query.lower()
    said = {_stem(t) for t in tokenize(query)}
    meant = said | {_stem(s) for t in tokenize(query) for w in (t, t + "s") for s in SYNONYMS.get(w, [])}
    columns = [d for d in docs if d["content_type"] == "column"]
    out = set()
    for d in columns:
        name = [_stem(w) for w in d["column_name"].lower().split("_") if w != "id"]
        values = re.search(r"such as (.+?)\.(?:\s|$)", d["text"])
        if (name and all(w in said for w in name)) \
                or (d.get("semantic_type") == "datetime" and _TIME.search(q)) \
                or (values and any(len(v) > 2 and re.search(rf"(?<!\w){re.escape(v.lower())}(?!\w)", q) for v in values[1].split(", "))):
            out.add(d["id"])
    for m in docs:
        if m["content_type"] == "metric" and all(_stem(w) in meant for w in m["metric"].split("_") if w not in {"rate", "count", "sold"}):
            out |= {d["id"] for d in columns if re.search(rf"\b{re.escape(d['column_name'])}\b", m["sql"])}
    return out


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
    docs = {d["id"]: d for d in vector_store.all_payloads(dataset_id)}
    links = schema_links(list(docs.values()), query)
    fused = {d["id"]: d for d in rrf(dense, sparse)}
    for i in links:
        entry = fused.setdefault(i, {**docs[i], "rrf": 0.0})
        entry["rrf"] += LINK_BONUS
    return sorted(fused.values(), key=lambda d: (-d["rrf"], d["id"]))[:k]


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
