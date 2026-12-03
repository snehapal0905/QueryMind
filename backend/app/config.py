"""Central settings, read once from environment variables (.env supported)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BACKEND_DIR = Path(__file__).resolve().parent.parent


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name, default)
    return value.strip() if isinstance(value, str) else default


@dataclass(frozen=True)
class Settings:
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "groq").lower())
    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY"))
    groq_model: str = field(default_factory=lambda: _env("GROQ_MODEL", "llama-3.3-70b-versatile"))
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY"))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-2.0-flash"))

    storage_dir: Path = field(
        default_factory=lambda: (BACKEND_DIR / _env("STORAGE_DIR", "./storage")).resolve()
    )
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL"))

    embedding_backend: str = field(default_factory=lambda: _env("EMBEDDING_BACKEND", "auto").lower())
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )

    max_upload_mb: int = field(default_factory=lambda: int(_env("MAX_UPLOAD_MB", "50")))
    sql_timeout_seconds: float = field(default_factory=lambda: float(_env("SQL_TIMEOUT_SECONDS", "10")))
    sql_max_rows: int = field(default_factory=lambda: int(_env("SQL_MAX_ROWS", "1000")))

    @property
    def uploads_dir(self) -> Path:
        return self.storage_dir / "uploads"

    @property
    def vector_dir(self) -> Path:
        return self.storage_dir / "qdrant"

    @property
    def reports_dir(self) -> Path:
        return self.storage_dir / "reports"

    @property
    def sqlalchemy_url(self) -> str:
        return self.database_url or f"sqlite:///{(self.storage_dir / 'querymind.sqlite3').as_posix()}"

    def ensure_dirs(self) -> None:
        for d in (self.storage_dir, self.uploads_dir, self.vector_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
