from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.dependencies import get_dataset
from app.database import get_db
from app.database.models import Dataset, MlExperiment
from app.services import ml_service

router = APIRouter(prefix="/api/datasets/{dataset_id}/ml", tags=["ml"])


class PredictRequest(BaseModel):
    target: str
    features: list[str] | None = None


class AnomalyRequest(BaseModel):
    contamination: float = 0.01
    features: list[str] | None = None


class ClusterRequest(BaseModel):
    features: list[str] | None = None
    k: int | None = None


class ForecastRequest(BaseModel):
    question: str = "forecast revenue"
    horizon: int | None = None


def _guard(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/predict")
def predict(body: PredictRequest, ds: Dataset = Depends(get_dataset), db: Session = Depends(get_db)):
    return _guard(ml_service.run_prediction, db, ds, body.target, body.features)


@router.post("/anomalies")
def anomalies(body: AnomalyRequest, ds: Dataset = Depends(get_dataset), db: Session = Depends(get_db)):
    return _guard(ml_service.run_anomaly, db, ds, min(max(body.contamination, 0.001), 0.2), body.features)


@router.post("/clusters")
def clusters(body: ClusterRequest, ds: Dataset = Depends(get_dataset), db: Session = Depends(get_db)):
    return _guard(ml_service.run_clustering, db, ds, body.features, body.k)


@router.post("/forecast")
def forecast(body: ForecastRequest, ds: Dataset = Depends(get_dataset), db: Session = Depends(get_db)):
    return _guard(ml_service.run_forecast, db, ds, body.question, body.horizon)


@router.get("/experiments")
def experiments(ds: Dataset = Depends(get_dataset), db: Session = Depends(get_db)) -> list[dict]:
    rows = db.scalars(select(MlExperiment).where(MlExperiment.dataset_id == ds.id)
                      .order_by(MlExperiment.created_at.desc()).limit(50)).all()
    return [{"id": e.id, "task": e.task, "target": e.target, "model": e.model_name, "metrics": e.metrics,
             "created_at": e.created_at.isoformat()} for e in rows]
