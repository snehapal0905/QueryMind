"""Index a dataset into the knowledge base (called after upload)."""
from app.database.models import Dataset
from app.rag import vector_store
from app.rag.chunking import build_chunks, example_chunk


def index_dataset(ds: Dataset) -> int:
    return vector_store.upsert_chunks(ds.id, build_chunks(ds.table_name, ds.file_name, ds.profile))


def remember_example(ds: Dataset, question: str, sql: str) -> None:
    """Store a successful question->SQL pair so similar future questions retrieve it."""
    vector_store.upsert_chunks(ds.id, [example_chunk(ds.table_name, question, sql)])


def ensure_indexed(ds: Dataset) -> None:
    """Index on demand: covers an in-memory store and a changed embedding model."""
    if not vector_store.has_dataset(ds.id):
        index_dataset(ds)
