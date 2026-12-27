"""Central settings, read once from environment variables (.env supported)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
load_dotenv(Path.home() / ".querymind" / ".env")  # for an installed copy; never overrides the first

BACKEND_DIR = Path(__file__).resolve().parent.parent
PACKAGE_DATA = Path(__file__).resolve().parent / "_data"  # samples + built web app, only in an installed wheel
IS_CHECKOUT = (BACKEND_DIR / "requirements.txt").is_file()


def _default_storage() -> str:
    """The repo's backend/storage in a checkout; ~/.querymind when installed with pip/pipx/uv."""
    return "./storage" if IS_CHECKOUT else str(Path.home() / ".querymind")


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

    anthropic_model: str = field(default_factory=lambda: _env("ANTHROPIC_MODEL", "claude-opus-5-6"))
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    openai_base_url: str = field(default_factory=lambda: _env("OPENAI_BASE_URL"))  # any OpenAI-compatible server
    openai_model: str = field(default_factory=lambda: _env("OPENAI_MODEL"))
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/"))
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL"))  # empty = pick an installed one

    # Set by `querymind serve` on your own computer. Hosted deployments leave it off, which
    # removes the tools that touch files or run code, and the unauthenticated MCP endpoint.
    local_mode: bool = field(default_factory=lambda: _env("QUERYMIND_LOCAL") == "1")
    # Hosted for several people: sign-in, separate data per person, plan limits. Ignored in local mode.
    accounts_wanted: bool = field(default_factory=lambda: _env("QUERYMIND_ACCOUNTS") == "1")
    public_url: str = field(default_factory=lambda: _env("PUBLIC_URL").rstrip("/"))  # https://your-site.example
    smtp_host: str = field(default_factory=lambda: _env("SMTP_HOST"))
    smtp_port: int = field(default_factory=lambda: int(_env("SMTP_PORT") or "587"))
    smtp_user: str = field(default_factory=lambda: _env("SMTP_USER"))
    smtp_password: str = field(default_factory=lambda: _env("SMTP_PASSWORD"))
    mail_from: str = field(default_factory=lambda: _env("MAIL_FROM"))
    folders: str = field(default_factory=lambda: _env("QUERYMIND_FOLDERS"))  # os.pathsep separated
    allow_python: bool = field(default_factory=lambda: _env("QUERYMIND_ALLOW_PYTHON", "1") == "1")
    python_timeout_seconds: float = field(default_factory=lambda: float(_env("PYTHON_TIMEOUT_SECONDS", "60")))
    agent_max_steps: int = field(default_factory=lambda: int(_env("AGENT_MAX_STEPS", "14")))

    storage_dir: Path = field(
        default_factory=lambda: (BACKEND_DIR / (_env("STORAGE_DIR") or _default_storage())).resolve()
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
    def accounts(self) -> bool:
        return self.accounts_wanted and not self.local_mode

    @property
    def can_mail(self) -> bool:
        return bool(self.smtp_host and self.mail_from and self.public_url)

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
    def models_dir(self) -> Path:
        return self.storage_dir / "models"

    @property
    def workspace_dir(self) -> Path:
        """Files the agent creates (exports, Python output). The only place it can write. One per account."""
        from app.database.tenancy import owner
        root = self.storage_dir / "workspace"
        if not self.accounts:
            return root
        who = owner()
        return root / f"account_{who if who is not None else 'none'}"

    @property
    def allowed_folders(self) -> list[Path]:
        """Folders the agent may read: its own workspace plus the ones you granted."""
        granted = [Path(p).expanduser().resolve() for p in self.folders.split(os.pathsep) if p.strip()]
        return [self.workspace_dir.resolve(), *granted]

    @property
    def sqlalchemy_url(self) -> str:
        return self.database_url or f"sqlite:///{(self.storage_dir / 'querymind.sqlite3').as_posix()}"

    def ensure_dirs(self) -> None:
        for d in (self.storage_dir, self.uploads_dir, self.vector_dir, self.reports_dir,
                  self.models_dir, self.workspace_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
