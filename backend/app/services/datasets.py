"""Dataset lifecycle: validate upload -> read -> profile -> store Parquet -> record metadata."""
from __future__ import annotations

import shutil
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.database.models import Dataset, DatasetColumn, Project
from app.rag import ingestion, vector_store
from app.services import data_engine
from app.services.profiling import profile_dataframe


class DatasetError(ValueError):
    pass


def get_or_create_default_project(db: Session) -> Project:
    project = db.scalar(select(Project).order_by(Project.id).limit(1))
    if project is None:
        project = Project(name="My Workspace")
        db.add(project)
        db.commit()
    return project


def validate_upload(file_name: str, size_bytes: int) -> None:
    ext = Path(file_name).suffix.lower()
    if ext not in data_engine.ALLOWED_EXTENSIONS:
        raise DatasetError(f"Unsupported file type '{ext}'. Use CSV, Excel or Parquet.")
    if size_bytes > settings.max_upload_mb * 1024 * 1024:
        raise DatasetError(f"File is larger than {settings.max_upload_mb} MB.")
    if size_bytes == 0:
        raise DatasetError("File is empty.")


def ingest_file(db: Session, src_path: Path, file_name: str, project_id: int | None = None) -> Dataset:
    validate_upload(file_name, src_path.stat().st_size)
    project = db.get(Project, project_id) if project_id else get_or_create_default_project(db)
    if project is None:
        raise DatasetError("Project not found.")

    try:
        df = data_engine.read_file(src_path)
    except Exception as exc:  # pandas raises many error types for malformed files
        raise DatasetError(f"Could not read file: {exc}") from exc
    if df.empty or len(df.columns) == 0:
        raise DatasetError("File has no rows or columns.")

    profile = profile_dataframe(df)
    table = data_engine.safe_table_name(file_name)
    dataset = Dataset(project_id=project.id, file_name=file_name, table_name=table, file_path="",
                      rows=len(df), columns=len(df.columns), profile=profile)
    db.add(dataset)
    db.flush()  # assigns dataset.id

    folder = settings.uploads_dir / f"project_{project.id}"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_path, folder / f"{dataset.id}_{Path(file_name).name}")
    parquet = data_engine.to_parquet(df, folder / f"{dataset.id}_{table}.parquet")
    dataset.file_path = str(parquet)

    for col in profile["column_profiles"]:
        db.add(DatasetColumn(dataset_id=dataset.id, column_name=col["name"], data_type=col["dtype"],
                             semantic_type=col["semantic_type"], description=col["description"]))
    db.commit()
    ingestion.index_dataset(dataset)  # schema-aware RAG knowledge base
    return dataset


def dataset_summary(ds: Dataset) -> dict:
    return {
        "id": ds.id,
        "project_id": ds.project_id,
        "file_name": ds.file_name,
        "table_name": ds.table_name,
        "rows": ds.rows,
        "columns": ds.columns,
        "created_at": ds.created_at.isoformat() if ds.created_at else None,
        "missing_cells_pct": (ds.profile or {}).get("missing_cells_pct"),
    }


def delete_dataset(db: Session, ds: Dataset) -> None:
    Path(ds.file_path).unlink(missing_ok=True)
    vector_store.delete_dataset(ds.id)
    db.delete(ds)
    db.commit()
