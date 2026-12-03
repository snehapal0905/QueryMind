"""Anomaly detection: Isolation Forest + Local Outlier Factor, with explanations.

Two very different detectors (tree isolation vs local density) vote. Rows flagged by
both are "high confidence". For every flagged row we report which features are most
unusual using robust z-scores: (value - median) / (1.4826 * MAD).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline

from app.ml.preprocessing import as_object, build_preprocessor, usable_features


def _robust_z(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    med = df[cols].median()
    mad = (df[cols] - med).abs().median() * 1.4826
    mad = mad.replace(0, np.nan).fillna(df[cols].std().replace(0, 1))
    return (df[cols] - med) / mad


def detect_anomalies(df: pd.DataFrame, profile: dict, contamination: float = 0.01,
                     features: list[str] | None = None, top_n: int = 25) -> dict:
    numeric, categorical = usable_features(profile)
    # Default to numeric columns only: one-hot categories add many sparse dimensions
    # that drown out genuinely extreme numeric values.
    categorical = [c for c in categorical if features and c in features]
    if features:
        numeric = [c for c in numeric if c in features] or numeric
    if not numeric:
        raise ValueError("Anomaly detection needs at least one numeric column.")
    work = df.reset_index(drop=True)
    X = as_object(work[numeric + categorical], categorical)
    prep = build_preprocessor(numeric, categorical)
    Z = prep.fit_transform(X)

    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=42, n_jobs=-1).fit(Z)
    iso_flag = iso.predict(Z) == -1
    iso_score = -iso.score_samples(Z)  # higher = more anomalous

    lof_flag = np.zeros(len(work), dtype=bool)
    if len(work) <= 50_000:
        lof = LocalOutlierFactor(n_neighbors=35, contamination=contamination, n_jobs=-1)
        lof_flag = lof.fit_predict(Z) == -1

    both = iso_flag & lof_flag
    rz = _robust_z(work, numeric)
    order = np.argsort(-iso_score)
    flagged = [i for i in order if iso_flag[i]][:top_n]

    records = []
    for i in flagged:
        z = rz.iloc[i].abs().sort_values(ascending=False)
        reasons = [f"{c} = {work.at[i, c]} (typical ≈ {round(float(work[c].median()), 2)})"
                   for c in z.index[:2] if z[c] > 2.5]
        records.append({"row": int(i), "score": round(float(iso_score[i]), 4), "confirmed_by_lof": bool(both[i]),
                        "reasons": reasons, "values": {k: _plain(work.at[i, k]) for k in work.columns}})

    driver = (rz[iso_flag].abs() > 2.5).mean().sort_values(ascending=False) if iso_flag.any() else pd.Series()
    return {
        "task": "anomaly_detection", "rows_scanned": len(work), "features": numeric + categorical,
        "contamination": contamination,
        "isolation_forest_count": int(iso_flag.sum()), "lof_count": int(lof_flag.sum()),
        "high_confidence_count": int(both.sum()),
        "anomaly_pct": round(float(iso_flag.mean() * 100), 2),
        "top_drivers": [{"feature": f, "share_of_anomalies": round(float(v), 3)} for f, v in driver.head(5).items()],
        "anomalies": records,
        "score_distribution": np.histogram(iso_score, bins=30)[0].tolist(),
    }


def _plain(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if isinstance(v, np.generic):
        return v.item()
    return v
