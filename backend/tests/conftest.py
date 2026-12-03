"""Tests run against a throw-away storage folder, the fast hashing embedder and no LLM,
so they are deterministic and need no network or API keys."""
import os
import sys
import tempfile
from pathlib import Path

_TMP = tempfile.mkdtemp(prefix="querymind_test_")
os.environ.update(STORAGE_DIR=_TMP, EMBEDDING_BACKEND="hashing", LLM_PROVIDER="none",
                  GROQ_API_KEY="", GEMINI_API_KEY="", DATABASE_URL="")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[2] / "datasets" / "sample_data"


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def retail(client):
    return client.post("/api/datasets/samples/retail_sales.csv").json()


@pytest.fixture(scope="session")
def churn(client):
    return client.post("/api/datasets/samples/customer_churn.csv").json()
