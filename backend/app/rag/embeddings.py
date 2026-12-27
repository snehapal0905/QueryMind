"""Text -> vector.

Default: sentence-transformers/all-MiniLM-L6-v2 (384-d) when the package is installed.
Fallback: a deterministic hashing embedder (word + character n-grams, 384-d) so the
project runs on any laptop without downloading torch. Both are L2-normalised so the
dot product equals cosine similarity.
"""
from __future__ import annotations

import hashlib
import re
import threading
from functools import lru_cache

import numpy as np

from app.config import settings

DIM = 384
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    # split snake_case too, so "unit_price" matches "price"
    return _TOKEN.findall(text.lower().replace("_", " "))


class HashingEmbedder:
    name = "hashing-384"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(DIM, dtype=np.float32)
        toks = tokenize(text)
        feats = toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]
        for t in toks:
            padded = f"#{t}#"
            feats += [padded[i:i + 3] for i in range(len(padded) - 2)]
        for f in feats:
            h = int.from_bytes(hashlib.md5(f.encode()).digest()[:8], "little")
            v[h % DIM] += 1.0 if (h >> 63) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, DIM), np.float32)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # optional dependency
        self.model = SentenceTransformer(model_name)
        self.name = model_name

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


_lock = threading.Lock()


def get_embedder():
    with _lock:  # a request during start-up waits for the model instead of loading it twice
        return _load_embedder()


def embedder_name() -> str:
    """For status pages: never waits for the model to load."""
    return _load_embedder().name if _load_embedder.cache_info().currsize else "loading…"


@lru_cache(maxsize=1)
def _load_embedder():
    backend = settings.embedding_backend
    if backend in {"auto", "sentence-transformers"}:
        try:
            return SentenceTransformerEmbedder(settings.embedding_model)
        except Exception:
            if backend == "sentence-transformers":
                raise
    return HashingEmbedder()
