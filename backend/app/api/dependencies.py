from fastapi import Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.database.models import Dataset


def get_dataset(dataset_id: int, db: Session = Depends(get_db)) -> Dataset:
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return ds
