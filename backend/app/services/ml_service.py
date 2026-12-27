"""Glue between datasets and ML workflows: load data, run, record the experiment."""
from __future__ import annotations

import pandas as pd
from sqlalchemy.orm import Session

from app.database.models import Dataset, MlExperiment
from app.ml import task_detection

# scikit-learn and statsmodels take seconds to import, so each workflow loads its own when it runs.


def _df(ds: Dataset) -> pd.DataFrame:
    return pd.read_parquet(ds.file_path)


def _record(db: Session | None, ds: Dataset, task: str, target: str, model: str, metrics: dict, details: dict):
    if db is not None:
        db.add(MlExperiment(dataset_id=ds.id, task=task, target=target or "", model_name=model,
                            metrics=metrics, details=details))
        db.commit()


def run_prediction(db, ds: Dataset, target: str, features: list[str] | None = None) -> dict:
    from app.ml import supervised
    names = [c["name"] for c in ds.profile["column_profiles"]]
    if target not in names:
        raise ValueError(f"Unknown target column '{target}'. Choose one of: {', '.join(names)}.")
    res = supervised.train_and_compare(_df(ds), ds.profile, target, features)
    _record(db, ds, res["task"], target, res["best_model"], res["best_metrics"],
            {"models": res["models"], "selection_reason": res["selection_reason"], "positive_class": res["positive_class"],
             "giveaway": res["giveaway"], "test_rows": res["test_rows"]})
    return res


def run_anomaly(db, ds: Dataset, contamination: float = 0.01, features: list[str] | None = None) -> dict:
    from app.ml import anomaly
    res = anomaly.detect_anomalies(_df(ds), ds.profile, contamination, features)
    _record(db, ds, "anomaly_detection", "", "IsolationForest+LOF",
            {"anomaly_pct": res["anomaly_pct"], "high_confidence": res["high_confidence_count"]}, {})
    return res


def run_clustering(db, ds: Dataset, features: list[str] | None = None, k: int | None = None) -> dict:
    from app.ml import clustering
    res = clustering.cluster(_df(ds), ds.profile, features, k)
    best = next(s for s in res["k_scores"] if s["k"] == res["best_k"])
    _record(db, ds, "clustering", "", f"KMeans(k={res['best_k']})",
            {"silhouette": best["silhouette"], "davies_bouldin": best["davies_bouldin"]}, {})
    return res


def run_forecast(db, ds: Dataset, question: str = "forecast revenue", horizon: int | None = None) -> dict:
    from app.ml import forecasting
    spec = task_detection.forecast_spec(question, ds.table_name, ds.profile)
    if spec is None:
        raise ValueError("Forecasting needs a date column.")
    if horizon:
        spec["horizon"] = horizon
    res = forecasting.forecast(_df(ds), spec["date_col"], spec["value_expr"], spec["value_name"],
                               spec["horizon"], spec["grain"])
    best = res["models"][0]
    _record(db, ds, "forecasting", spec["value_name"], res["best_model"], {"mae": best["mae"], "rmse": best["rmse"]}, {})
    return res
