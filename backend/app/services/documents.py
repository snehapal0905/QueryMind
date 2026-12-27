"""Search over text documents (PDF, Word, Markdown, text) next to the tabular data.

Chunks go to the same Qdrant collection as the schema knowledge, in a reserved space, and
use the same hybrid retrieval. Every hit keeps its file name and page for citation.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.database.models import Document
from app.rag import retrieval, vector_store
from app.rag.chunking import Chunk

EXTENSIONS = {".pdf", ".docx", ".md", ".txt", ".rst", ".html"}
OFFSET = 1_000_000_000  # document ids live far above dataset ids in the vector store
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        info = z.getinfo("word/document.xml")
        if info.file_size > 50_000_000:
            raise ValueError("Word document is too large.")
        data = z.read(info)
    if b"<!DOCTYPE" in data[:2000] or b"<!ENTITY" in data[:2000]:
        raise ValueError("Word document has an unexpected structure.")
    root = ElementTree.fromstring(data)
    return "\n".join("".join(t.text or "" for t in p.iter(f"{_W}t")) for p in root.iter(f"{_W}p"))


def extract(path: Path) -> list[tuple[int | None, str]]:
    """[(page number or None, text)]"""
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        return [(i, page.extract_text() or "") for i, page in enumerate(PdfReader(str(path)).pages, 1)]
    if ext == ".docx":
        return [(None, _docx(path))]
    text = path.read_text(encoding="utf-8", errors="replace")
    if ext == ".html":
        text = re.sub(r"(?is)<(script|style).*?</\1>|<[^>]+>", " ", text)
    return [(None, text)]


def split(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    """Pack paragraphs into ~size-character chunks; long paragraphs are cut at sentence ends."""
    pieces: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = re.sub(r"\s+", " ", para).strip()
        while len(para) > size:
            cut = max(para.rfind(". ", 0, size), para.rfind(" ", 0, size))
            cut = cut + 1 if cut > size // 2 else size
            pieces.append(para[:cut].strip())
            para = para[cut:].strip()
        if para:
            pieces.append(para)
    chunks: list[str] = []
    for p in pieces:
        if chunks and len(chunks[-1]) + len(p) < size:
            chunks[-1] += "\n" + p
        else:
            tail = chunks[-1][-overlap:].split(" ", 1)[-1] + " " if chunks else ""
            chunks.append(tail + p)
    return chunks


def add(db: Session, path: Path, name: str | None = None) -> Document:
    name = name or path.name
    if path.suffix.lower() not in EXTENSIONS:
        raise ValueError(f"Unsupported document type '{path.suffix}'. Use {', '.join(sorted(EXTENSIONS))}.")
    if path.stat().st_size > settings.max_upload_mb * 1024 * 1024:
        raise ValueError(f"File is larger than {settings.max_upload_mb} MB.")
    try:
        pages = extract(path)
    except ValueError:
        raise
    except Exception as exc:  # parsers raise many types for damaged files
        raise ValueError(f"Could not read {name}: {exc}") from exc
    chunks = [(page, c) for page, text in pages for c in split(text)]
    if not chunks:
        raise ValueError(f"No text found in {name}. Scanned PDFs need OCR first.")
    doc = Document(name=name, kind=path.suffix.lower().lstrip("."), chunks=len(chunks),
                   characters=sum(len(t) for _, t in pages), content=[list(c) for c in chunks])
    db.add(doc)
    db.commit()
    return doc


def _ensure_indexed(doc: Document) -> None:
    """Embed on first search, so adding a file is instant and a new embedding model just re-indexes."""
    if vector_store.has_dataset(OFFSET + doc.id):
        return
    for i in range(0, len(doc.content), 256):
        vector_store.upsert_chunks(OFFSET + doc.id, [
            Chunk(text, "document", "", None, {"document": doc.name, "document_id": doc.id, "page": page})
            for page, text in doc.content[i:i + 256]])


def listing(db: Session) -> list[dict]:
    return [{"id": d.id, "name": d.name, "kind": d.kind, "chunks": d.chunks, "characters": d.characters,
             "created_at": d.created_at.isoformat()} for d in db.scalars(select(Document).order_by(Document.id.desc()))]


def delete(db: Session, doc_id: int) -> None:
    doc = db.get(Document, doc_id)
    if doc is None:
        raise ValueError(f"No document with id {doc_id}.")
    vector_store.delete_dataset(OFFSET + doc.id)
    db.delete(doc)
    db.commit()


def search(db: Session, query: str, k: int = 5) -> list[dict]:
    lists = []
    for d in db.scalars(select(Document)):
        _ensure_indexed(d)
        lists += retrieval.retrieve(OFFSET + d.id, query, k)
    # Rerank the union with one BM25 + dense pass so scores are comparable between documents.
    ranked = retrieval.rerank(query, lists)[:k]
    return [{"document": h["document"], "page": h.get("page"), "text": h["text"], "score": h["score"]} for h in ranked]
