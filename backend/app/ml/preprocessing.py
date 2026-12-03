"""Shared preprocessing: feature selection + a scikit-learn ColumnTransformer.

Raw data -> impute missing -> one-hot encode categories -> scale numbers.
Everything lives inside a Pipeline, so the same steps are learned on the training
split only (no leakage) and replayed on test data.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MAX_ROWS = 20_000  # train on a reproducible sample for interactive speed


def usable_features(profile: dict, exclude: set[str] | None = None) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) columns that make sense as model inputs.
    Identifiers, free text and timestamps are dropped."""
    exclude = exclude or set()
    numeric, categorical = [], []
    for c in profile["column_profiles"]:
        if c["name"] in exclude:
            continue
        if c["semantic_type"] == "numeric":
            numeric.append(c["name"])
        elif c["semantic_type"] in {"categorical", "boolean"} and c["unique"] <= 50:
            categorical.append(c["name"])
    return numeric, categorical


def build_preprocessor(numeric: list[str], categorical: list[str], scale: bool = True) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [("impute", SimpleImputer(strategy="most_frequent")),
                 ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=20, sparse_output=False))]
    return ColumnTransformer([("num", Pipeline(num_steps), numeric),
                              ("cat", Pipeline(cat_steps), categorical)], remainder="drop")


def sample(df: pd.DataFrame, n: int = MAX_ROWS, seed: int = 42) -> pd.DataFrame:
    return df.sample(n, random_state=seed) if len(df) > n else df


def as_object(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Cast categoricals to plain object dtype so imputers/encoders behave identically
    across pandas versions (pandas 3 uses a string dtype by default)."""
    df = df.copy()
    for c in cols:
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    return df
