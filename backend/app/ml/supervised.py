"""Regression and classification with automatic model comparison.

1. Detect the problem type from the target column.
2. Split train/test (stratified for classification).
3. 5-fold cross-validate every candidate model on the training split only.
4. Pick the model with the best mean CV score; report its held-out test metrics.
5. Explain it with permutation importance (model-agnostic, on original column names).

The *reason* a model was chosen is returned too, so the UI can show the evidence.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier, \
    HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor, StackingClassifier, \
    StackingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, precision_score, r2_score, \
    recall_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from app.ml import giveaway
from app.ml.preprocessing import as_object, build_preprocessor, sample, usable_features

try:  # optional
    from xgboost import XGBClassifier, XGBRegressor
except ImportError:  # pragma: no cover
    XGBClassifier = XGBRegressor = None


def detect_problem(y: pd.Series) -> str:
    if not pd.api.types.is_numeric_dtype(y) or y.nunique() <= min(10, max(2, len(y) // 50)):
        return "classification"
    return "regression"


def _thorough(problem: str) -> dict:
    """Extra candidates for mode="thorough": two more tree families and a stack of all three."""
    if problem == "classification":
        et = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=42)
        hgb = HistGradientBoostingClassifier(learning_rate=0.06, class_weight="balanced", random_state=42)
        rf = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", n_jobs=-1, random_state=42)
        stack = StackingClassifier([("et", et), ("hgb", hgb), ("rf", rf)], cv=3,
                                   final_estimator=LogisticRegression(class_weight="balanced", max_iter=1000))
    else:
        et = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=42)
        hgb = HistGradientBoostingRegressor(learning_rate=0.06, random_state=42)
        rf = RandomForestRegressor(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42)
        stack = StackingRegressor([("et", et), ("hgb", hgb), ("rf", rf)], cv=3, final_estimator=Ridge())
    return {"Extra Trees": et, "Balanced Gradient Boosting": hgb, "Stacked ensemble": stack}


def _calibrate(pipe, X_tr, y_tr, cv, binary: bool, problem: str) -> dict:
    """Extras a saved model needs, learned from out-of-fold predictions on the training split only.

    Binary classification: the probability cut-off with the best F1 (0.5 is rarely best on
    imbalanced data). Regression: the 90% quantile of absolute errors, a conformal-style
    interval width that does not assume normally distributed errors.
    """
    if problem == "regression":
        oof = cross_val_predict(pipe, X_tr, y_tr, cv=cv, n_jobs=1)
        return {"interval_90": float(np.quantile(np.abs(y_tr - oof), 0.9))}
    if not binary:
        return {}
    proba = cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    grid = np.linspace(0.1, 0.9, 33)
    return {"threshold": float(max(grid, key=lambda t: f1_score(y_tr, proba >= t, zero_division=0)))}


def _candidates(problem: str, n_classes: int) -> dict:
    if problem == "classification":
        models = {
            "Baseline (most frequent)": DummyClassifier(strategy="most_frequent"),
            "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
            "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1,
                                                    class_weight="balanced", random_state=42),
        }
        if XGBClassifier is None:
            models["Gradient Boosting"] = HistGradientBoostingClassifier(random_state=42)
        else:
            models["XGBoost (gradient boosting)"] = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.08,
                                              eval_metric="logloss", random_state=42, n_jobs=1)
    else:
        models = {
            "Baseline (mean)": DummyRegressor(),
            "Linear Regression (Ridge)": Ridge(alpha=1.0),
            "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42),
        }
        if XGBRegressor is None:
            models["Gradient Boosting"] = HistGradientBoostingRegressor(random_state=42)
        else:
            models["XGBoost (gradient boosting)"] = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.08,
                                             random_state=42, n_jobs=1)
    return models


def _r(x) -> float | None:
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def _reference(X: pd.DataFrame, numeric: list[str], categorical: list[str]) -> dict:
    """Training distribution per feature, kept for drift checks when the model scores new data."""
    ref = {}
    for c in numeric:
        s = pd.to_numeric(X[c], errors="coerce").dropna()
        edges = np.unique(np.quantile(s, np.linspace(0, 1, 11))) if len(s) else np.array([])
        if len(edges) > 2:
            cuts = edges[1:-1].tolist()
            share = np.bincount(np.searchsorted(cuts, s, side="right"), minlength=len(cuts) + 1) / len(s)
            ref[c] = {"cuts": cuts, "share": share.tolist()}
    for c in categorical:
        ref[c] = {"categories": {str(k): float(v) for k, v in X[c].dropna().astype(str).value_counts(normalize=True).items()}}
    return ref


def _without_giveaway(df, y_raw, numeric, categorical, problem, best, X_tr, X_te, y_tr, y_te) -> dict | None:
    """Inputs that give the answer away, and what the best model scores on the same test rows without them."""
    found = giveaway.find(df[numeric + categorical], y_raw, numeric, categorical, problem)
    if not found:
        return None
    num, cat = ([c for c in cols if c not in found["columns"]] for cols in (numeric, categorical))
    key, label = ("r2", "R²") if problem == "regression" else ("f1", "F1")
    names = " and ".join(found["columns"][:3])
    text = f"{found['why']}, so this score may be too good to be true. Would you know {names} when you predict?"
    without = None
    if num or cat:
        model = clone(best["_pipe"].named_steps["model"])
        pipe = Pipeline([("prep", build_preprocessor(num, cat, scale=best["model"].startswith(("Logistic", "Linear")))), ("model", model)])
        pred = pipe.fit(X_tr[num + cat], y_tr).predict(X_te[num + cat])
        without = _r(r2_score(y_te, pred) if problem == "regression" else
                     f1_score(y_te, pred, average="binary" if len(np.unique(y_tr)) == 2 else "weighted", zero_division=0))
        text += f" Without it, {best['model']} scores {label} {without:.2f} instead of {best['test_metrics'][key]:.2f}."
    return {**found, "score_without": without, "text": text}


def train_and_compare(df: pd.DataFrame, profile: dict, target: str,
                      features: list[str] | None = None, thorough: bool = False,
                      return_model: bool = False) -> dict:
    """With return_model=True the result also has "_model": the best pipeline refitted on all
    rows plus what is needed to score new data (see services/model_registry.py)."""
    t0 = time.perf_counter()
    df = sample(df.dropna(subset=[target]))
    numeric, categorical = usable_features(profile, exclude={target})
    if features:
        numeric = [c for c in numeric if c in features]
        categorical = [c for c in categorical if c in features]
    if not numeric and not categorical:
        raise ValueError("No usable feature columns for this target.")
    X = as_object(df[numeric + categorical], categorical)
    y_raw = df[target]
    problem = detect_problem(y_raw)

    labels = None
    if problem == "classification":
        labels = sorted(y_raw.astype(str).unique())
        if len(labels) < 2:
            raise ValueError("Target has a single class; nothing to predict.")
        y = y_raw.astype(str).map({l: i for i, l in enumerate(labels)}).to_numpy()
        stratify = y
        cv = StratifiedKFold(5, shuffle=True, random_state=42)
        binary = len(labels) == 2
        scoring = "f1" if binary else "f1_weighted"
        positive = next((l for l in labels if l.lower() in {"yes", "true", "1"}), labels[-1]) if binary else None
        if binary and positive != labels[1]:  # make the "interesting" class = 1
            labels = [l for l in labels if l != positive] + [positive]
            y = y_raw.astype(str).map({l: i for i, l in enumerate(labels)}).to_numpy()
            stratify = y
    else:
        y = y_raw.astype(float).to_numpy()
        stratify = None
        cv = KFold(5, shuffle=True, random_state=42)
        scoring = "neg_root_mean_squared_error"

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)

    results = []
    candidates = _candidates(problem, len(labels or []))
    if thorough:
        candidates.update(_thorough(problem))
    for name, model in candidates.items():
        scale = name.startswith(("Logistic", "Linear"))
        pipe = Pipeline([("prep", build_preprocessor(numeric, categorical, scale=scale)), ("model", model)])
        start = time.perf_counter()
        cv_scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=1)
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        if problem == "classification":
            avg = "binary" if len(labels) == 2 else "weighted"
            metrics = {"accuracy": accuracy_score(y_te, pred),
                       "precision": precision_score(y_te, pred, average=avg, zero_division=0),
                       "recall": recall_score(y_te, pred, average=avg, zero_division=0),
                       "f1": f1_score(y_te, pred, average=avg, zero_division=0)}
            if hasattr(pipe, "predict_proba"):
                proba = pipe.predict_proba(X_te)
                try:
                    metrics["roc_auc"] = roc_auc_score(y_te, proba[:, 1]) if len(labels) == 2 else \
                        roc_auc_score(y_te, proba, multi_class="ovr")
                except ValueError:
                    metrics["roc_auc"] = None
            cv_mean = cv_scores.mean()
        else:
            metrics = {"mae": mean_absolute_error(y_te, pred), "rmse": root_mean_squared_error(y_te, pred),
                       "r2": r2_score(y_te, pred)}
            cv_mean = -cv_scores.mean()  # back to positive RMSE
        results.append({"model": name, "cv_score": _r(cv_mean), "cv_std": _r(cv_scores.std()),
                        "test_metrics": {k: _r(v) for k, v in metrics.items()},
                        "train_seconds": round(time.perf_counter() - start, 2), "_pipe": pipe})

    real = [r for r in results if not r["model"].startswith("Baseline")]
    best = (max(real, key=lambda r: r["cv_score"]) if problem == "classification"
            else min(real, key=lambda r: r["cv_score"]))
    baseline = next(r for r in results if r["model"].startswith("Baseline"))

    imp = permutation_importance(best["_pipe"], X_te.iloc[:1500], y_te[:1500], n_repeats=3, random_state=42,
                                 scoring="f1" if scoring == "f1" else ("f1_weighted" if problem == "classification" else "r2"))
    importance = sorted(({"feature": f, "importance": _r(m)} for f, m in zip(X.columns, imp.importances_mean)),
                        key=lambda d: d["importance"] or 0, reverse=True)

    cv_label = "F1" if scoring == "f1" else ("weighted F1" if problem == "classification" else "RMSE")
    better = "higher" if problem == "classification" else "lower"
    reason = (f"{best['model']} had the best 5-fold cross-validated {cv_label} on the training split "
              f"({best['cv_score']} ± {best['cv_std']}; {better} is better), versus "
              f"{baseline['cv_score']} for the naive baseline.")
    given = _without_giveaway(df, y_raw, numeric, categorical, problem, best, X_tr, X_te, y_tr, y_te)
    confusion = None
    if problem == "classification":
        from sklearn.metrics import confusion_matrix
        confusion = confusion_matrix(y_te, best["_pipe"].predict(X_te)).tolist()

    extra = {}
    if return_model:
        pipe = best["_pipe"]
        cal = _calibrate(pipe, X_tr, y_tr, cv, bool(labels) and len(labels) == 2, problem)
        held_out = {}
        if "threshold" in cal:
            tuned = pipe.predict_proba(X_te)[:, 1] >= cal["threshold"]
            held_out = {"f1_at_threshold": _r(f1_score(y_te, tuned, zero_division=0)),
                        "recall_at_threshold": _r(recall_score(y_te, tuned, zero_division=0))}
        elif "interval_90" in cal:
            held_out = {"interval_coverage": _r(float(np.mean(np.abs(y_te - pipe.predict(X_te)) <= cal["interval_90"])))}
        extra = {"_model": {"pipeline": pipe.fit(X, y), "numeric": numeric, "categorical": categorical,
                            "labels": labels, "problem": problem, "target": target, **cal,
                            "reference": _reference(X, numeric, categorical)},
                 "calibration": {k: _r(v) for k, v in cal.items()} | held_out}
    for r in results:
        r.pop("_pipe")
    return {
        **extra,
        "task": problem, "target": target, "rows_used": len(df), "features": numeric + categorical,
        "classes": labels, "positive_class": labels[-1] if labels and len(labels) == 2 else None,
        "cv_metric": cv_label, "models": results, "best_model": best["model"], "selection_reason": reason,
        "best_metrics": best["test_metrics"], "feature_importance": importance[:15],
        "confusion_matrix": confusion, "giveaway": given, "test_rows": len(y_te), "seconds": round(time.perf_counter() - t0, 2),
    }
