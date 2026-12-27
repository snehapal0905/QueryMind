import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.dependencies import get_dataset
from app.config import BACKEND_DIR, IS_CHECKOUT, PACKAGE_DATA
from app.database import get_db
from app.database.models import Dataset
from app.services import datasets as svc

router = APIRouter(prefix="/api/datasets", tags=["datasets"])
SAMPLE_DIR = BACKEND_DIR.parent / "datasets" / "sample_data" if IS_CHECKOUT else PACKAGE_DATA / "samples"


@router.get("")
def list_datasets(db: Session = Depends(get_db)) -> list[dict]:
    rows = db.scalars(select(Dataset).order_by(Dataset.created_at.desc())).all()
    return [svc.dataset_summary(d) for d in rows]


@router.post("/upload")
def upload_dataset(file: UploadFile = File(...), project_id: int | None = None,
                   db: Session = Depends(get_db)) -> dict:
    suffix = Path(file.filename or "upload.csv").suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)
    try:
        made = svc.ingest_upload(db, tmp_path, file.filename or "upload.csv", project_id)
    except svc.DatasetError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)
    first = max(made, key=lambda d: d.rows)  # of several sheets, the one with most rows is the one to open
    return {**svc.dataset_summary(first), "others": [svc.dataset_summary(d) for d in made if d.id != first.id]}


@router.get("/samples")
def list_samples() -> list[str]:
    return sorted(p.name for p in SAMPLE_DIR.glob("*.csv"))


@router.post("/samples/{name}")
def load_sample(name: str, db: Session = Depends(get_db)) -> dict:
    path = (SAMPLE_DIR / name).resolve()
    if path.parent != SAMPLE_DIR.resolve() or not path.exists():
        raise HTTPException(status_code=404, detail="Sample not found")
    ds = svc.ingest_file(db, path, name)
    return svc.dataset_summary(ds)


@router.get("/{dataset_id}")
def get_dataset_detail(ds: Dataset = Depends(get_dataset)) -> dict:
    return {**svc.dataset_summary(ds), "profile": ds.profile}


@router.delete("/{dataset_id}")
def remove_dataset(ds: Dataset = Depends(get_dataset), db: Session = Depends(get_db)) -> dict:
    svc.delete_dataset(db, ds)
    return {"deleted": ds.id}
