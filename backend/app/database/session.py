from collections.abc import Iterator

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings
from app.database.models import Base

settings.ensure_dirs()
_connect_args = {"check_same_thread": False} if settings.sqlalchemy_url.startswith("sqlite") else {}
engine = create_engine(settings.sqlalchemy_url, connect_args=_connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db() -> None:
    Base.metadata.create_all(engine)
    _add_new_columns()


def _add_new_columns() -> None:
    """Databases made by an older version get columns that were added since. Existing data is untouched."""
    inspector = inspect(engine)
    for table in Base.metadata.sorted_tables:
        have = {c["name"] for c in inspector.get_columns(table.name)}
        for c in table.columns:
            if c.name not in have:
                kind = c.type.compile(engine.dialect)
                default = f" NOT NULL DEFAULT '{c.server_default.arg}'" if c.server_default is not None else ""
                with engine.begin() as con:
                    con.execute(text(f'ALTER TABLE "{table.name}" ADD COLUMN "{c.name}" {kind}{default}'))


def get_db() -> Iterator[Session]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
