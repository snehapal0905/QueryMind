import numpy as np
import pandas as pd

from app.ml.anomaly import detect_anomalies
from app.ml.clustering import cluster
from app.ml.supervised import detect_problem, train_and_compare
from app.services.profiling import profile_dataframe


def _toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    group = rng.choice(["a", "b", "c"], n)
    y = np.where(x1 + 0.5 * x2 + (group == "a") > 0.5, "Yes", "No")
    return pd.DataFrame({"x1": x1, "x2": x2, "group": group, "target": y, "amount": 3 * x1 + rng.normal(size=n)})


def test_problem_detection():
    assert detect_problem(pd.Series(["Yes", "No"] * 10)) == "classification"
    assert detect_problem(pd.Series(np.linspace(0, 1, 500))) == "regression"


def test_classifier_beats_baseline_and_explains_itself():
    df = _toy()
    res = train_and_compare(df, profile_dataframe(df), "target")
    assert res["task"] == "classification"
    baseline = next(m for m in res["models"] if m["model"].startswith("Baseline"))
    best = next(m for m in res["models"] if m["model"] == res["best_model"])
    assert best["cv_score"] > baseline["cv_score"]
    assert res["feature_importance"][0]["feature"] in {"x1", "group"}


def test_anomaly_detector_finds_injected_outliers():
    df = _toy()
    df.loc[:4, "amount"] = 500.0
    res = detect_anomalies(df, profile_dataframe(df), contamination=0.01)
    flagged = {a["row"] for a in res["anomalies"]}
    assert {0, 1, 2, 3, 4} <= flagged


def test_clustering_picks_k_by_silhouette():
    rng = np.random.default_rng(1)
    pts = np.vstack([rng.normal(c, 0.3, size=(150, 2)) for c in (0, 5, 10)])
    df = pd.DataFrame(pts, columns=["f1", "f2"])
    res = cluster(df, profile_dataframe(df), k_range=range(2, 6))
    assert res["best_k"] == 3
