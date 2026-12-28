"""Dataset lifecycle: validate upload -> read -> profile -> store Parquet -> record metadata."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.database.models import Dataset, DatasetColumn, Project
from app.rag import ingestion, vector_store
from app.services import accounts, data_engine, tidy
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
        raise DatasetError(f"Unsupported file type '{ext}'. Use CSV, TSV, JSON, Excel or Parquet.")
    if size_bytes > settings.max_upload_mb * 1024 * 1024:
        raise DatasetError(f"File is larger than {settings.max_upload_mb} MB.")
    if size_bytes == 0:
        raise DatasetError("File is empty.")


def ingest_file(db: Session, src_path: Path, file_name: str, project_id: int | None = None,
                index: bool = True, sheet: str | None = None) -> Dataset:
    """index=False skips the search index; it is then built the first time something searches it."""
    validate_upload(file_name, src_path.stat().st_size)
    accounts.check_upload(db, src_path.stat().st_size)
    project = db.get(Project, project_id) if project_id else get_or_create_default_project(db)
    if project is None:
        raise DatasetError("Project not found.")

    try:
        notes: list[str] = []
        df = data_engine.read_file(src_path, notes, sheet)
    except Exception as exc:  # pandas raises many error types for malformed files
        raise DatasetError(f"Could not read file: {exc}") from exc
    if df.empty or len(df.columns) == 0:
        raise DatasetError("File has no rows or columns.")

    original = df.attrs.pop("original_names", {})
    profile = {**profile_dataframe(df), "read_notes": notes, "original_names": original}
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
    if index:
        ingestion.index_dataset(dataset)  # schema-aware RAG knowledge base
    return dataset


MAX_SHEETS = 10


def ingest_upload(db: Session, src_path: Path, file_name: str, project_id: int | None = None, index: bool = True) -> list[Dataset]:
    """Like ingest_file, but every sheet of a workbook that holds a table becomes a dataset of its own."""
    validate_upload(file_name, src_path.stat().st_size)
    sheets: list[str] = []
    if Path(file_name).suffix.lower() in {".xlsx", ".xls"}:
        try:
            sheets = tidy.sheet_names(src_path)
        except Exception as exc:  # as in ingest_file: many error types for damaged files
            raise DatasetError(f"Could not read file: {exc}") from exc
    if len(sheets) < 2:
        return [ingest_file(db, src_path, file_name, project_id, index, sheets[0] if sheets else None)]
    out: list[Dataset] = []
    left = sheets[MAX_SHEETS:]
    for i, sheet in enumerate(sheets[:MAX_SHEETS]):
        # "Sheet1" says nothing, so the file's own name stays in front of it.
        name = f"{Path(file_name).stem} {sheet}" if re.fullmatch(r"(?i)sheet\s*\d*", sheet.strip()) else sheet.strip()
        try:
            out.append(ingest_file(db, src_path, re.sub(r'[\\/:*?"<>|]', "_", name) + Path(file_name).suffix.lower(), project_id, index, sheet))
        except accounts.LimitReached:
            if not out:
                raise
            left = sheets[i:]
            break
    note = f"{file_name} has {len(sheets)} sheets with data. Loaded as separate datasets: {', '.join(d.table_name for d in out)}."
    if left:
        note += f" Not loaded: {', '.join(left)}."
    for ds in out:
        ds.profile = {**ds.profile, "read_notes": [note, *ds.profile["read_notes"]]}
    db.commit()
    return out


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
        "columns_info": [{k: c.get(k) for k in ("name", "semantic_type", "unique")} for c in (ds.profile or {}).get("column_profiles", [])[:60]],
    }


def delete_dataset(db: Session, ds: Dataset, indexed: bool = True) -> None:
    parquet = Path(ds.file_path)
    parquet.unlink(missing_ok=True)
    (parquet.parent / f"{ds.id}_{Path(ds.file_name).name}").unlink(missing_ok=True)  # the original upload
    if indexed:  # loading the vector store takes seconds, so skip it when nothing was stored there
        vector_store.delete_dataset(ds.id)  # ids can be reused, so old knowledge must not stay behind
    db.delete(ds)
    db.commit()
