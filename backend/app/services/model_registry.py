"""Trained models that outlive the request: save, list, score new data, check drift.

Model files are joblib (pickle) files, which can run code when loaded. QueryMind therefore
only loads files it wrote itself, by numeric id, and has no "upload a model" feature.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.database.models import Dataset, TrainedModel


def _path(model_id: int):
    return settings.models_dir / f"model_{int(model_id)}.joblib"


def summary(m: TrainedModel) -> dict:
    return {"id": m.id, "name": m.name, "task": m.task, "target": m.target, "algorithm": m.algorithm,
            "metrics": m.metrics, "dataset_id": m.dataset_id, "created_at": m.created_at.isoformat(), "card": m.card}


def train(db: Session, ds: Dataset, target: str, name: str | None = None, features: list[str] | None = None,
          thorough: bool = False) -> tuple[TrainedModel, dict]:
    from app.ml import supervised
    from app.services import accounts
    names = [c["name"] for c in ds.profile["column_profiles"]]
    if target not in names:
        raise ValueError(f"Unknown target column '{target}'. Choose one of: {', '.join(names)}.")
    accounts.spend(db, "trainings")
    res = supervised.train_and_compare(pd.read_parquet(ds.file_path), ds.profile, target, features, thorough, True)
    bundle = res.pop("_model")
    model = TrainedModel(
        dataset_id=ds.id, name=name or f"{target} model ({ds.table_name})", task=res["task"], target=target,
        algorithm=res["best_model"], metrics={**res["best_metrics"], **res["calibration"]},
        card={"trained_on": ds.file_name, "rows": res["rows_used"], "features": res["features"],
              "classes": res["classes"], "positive_class": res["positive_class"], "why": res["selection_reason"],
              "top_features": res["feature_importance"][:8],
              "leaderboard": [{"model": m["model"], "cv_score": m["cv_score"], **m["test_metrics"]} for m in res["models"]],
              "cv_metric": res["cv_metric"], "giveaway": res["giveaway"], "test_rows": res["test_rows"]})
    db.add(model)
    db.flush()
    joblib.dump(bundle, _path(model.id), compress=3)
    db.commit()
    return model, res


def chances(db: Session, model: TrainedModel, df: pd.DataFrame) -> np.ndarray:
    """Chance of the positive class for the model's own training data. Each row is scored by a copy trained
    without it, because a model is too sure about rows it has already seen."""
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    from app.ml.preprocessing import as_object
    b = joblib.load(_path(model.id))
    X = df.reindex(columns=b["numeric"] + b["categorical"]).copy()
    for c in b["numeric"]:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    y = (df[b["target"]].astype(str) == str(b["labels"][1])).astype(int)
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    raw = cross_val_predict(clone(b["pipeline"]), as_object(X, b["categorical"]), y, cv=folds, method="predict_proba")[:, 1]
    # Models are trained with balanced classes, which makes the raw chances too high. Two numbers put them back on scale.
    from sklearn.linear_model import LogisticRegression
    raw = np.clip(raw, 1e-6, 1 - 1e-6)
    logit = np.log(raw / (1 - raw)).reshape(-1, 1)
    return LogisticRegression(C=1e6).fit(logit, y).predict_proba(logit)[:, 1]


def get(db: Session, model_id: int) -> TrainedModel:
    model = db.get(TrainedModel, int(model_id))
    if model is None or not _path(model.id).is_file():
        known = [f"{m.id} ({m.name})" for m in listing(db)]
        raise ValueError(f"No saved model with id {model_id}. Saved models: {', '.join(known) or 'none'}.")
    return model


def listing(db: Session) -> list[TrainedModel]:
    return list(db.scalars(select(TrainedModel).order_by(TrainedModel.id.desc())).all())


def delete(db: Session, model_id: int) -> None:
    model = db.get(TrainedModel, int(model_id))
    if model is None:
        raise ValueError(f"No saved model with id {model_id}.")
    _path(model.id).unlink(missing_ok=True)
    db.delete(model)
    db.commit()


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e, a = np.clip(expected, 1e-4, None), np.clip(actual, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift(reference: dict, X: pd.DataFrame) -> list[dict]:
    """Population Stability Index per feature. Rule of thumb: > 0.1 moderate, > 0.25 large shift."""
    out = []
    for col, ref in reference.items():
        s = X[col].dropna()
        if len(s) < 50:  # too few rows for a stable histogram
            continue
        if "cuts" in ref:
            idx = np.searchsorted(ref["cuts"], pd.to_numeric(s, errors="coerce").dropna(), side="right")
            if not len(idx):
                continue
            psi = _psi(np.array(ref["share"]), np.bincount(idx, minlength=len(ref["share"])) / len(idx))
        else:
            now = s.astype(str).value_counts(normalize=True)
            keys = sorted(set(ref["categories"]) | set(now.index))
            psi = _psi(np.array([ref["categories"].get(k, 0) for k in keys]), np.array([now.get(k, 0) for k in keys]))
        if psi > 0.1:
            out.append({"feature": col, "psi": round(psi, 3), "level": "large" if psi > 0.25 else "moderate"})
    return sorted(out, key=lambda d: -d["psi"])


def predict(db: Session, model_id: int, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Returns the input rows plus prediction columns, and notes about data quality and drift."""
    from app.ml.preprocessing import as_object
    model = get(db, model_id)
    b = joblib.load(_path(model.id))
    need = b["numeric"] + b["categorical"]
    missing = [c for c in need if c not in df.columns]
    if len(missing) == len(need):
        raise ValueError(f"This data has none of the model's input columns ({', '.join(need)}).")
    X = df.reindex(columns=need).copy()
    for c in b["numeric"]:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    X = as_object(X, b["categorical"])
    out = df.copy()
    col = f"predicted_{b['target']}"
    if b["problem"] == "classification":
        proba = b["pipeline"].predict_proba(X)
        labels = np.array(b["labels"], dtype=object)
        if "threshold" in b:
            out[col] = np.where(proba[:, 1] >= b["threshold"], labels[1], labels[0])
            out[f"probability_{labels[1]}"] = proba[:, 1].round(4)
        else:
            out[col] = labels[proba.argmax(axis=1)]
            out["confidence"] = proba.max(axis=1).round(4)
    else:
        pred = b["pipeline"].predict(X)
        out[col] = pred.round(4)
        out[f"{col}_low"] = (pred - b["interval_90"]).round(4)
        out[f"{col}_high"] = (pred + b["interval_90"]).round(4)
    notes = {"model": model.name, "algorithm": model.algorithm, "rows": len(out), "missing_inputs": missing,
             "drift": drift(b["reference"], X), "threshold": b.get("threshold")}
    return out, notes
