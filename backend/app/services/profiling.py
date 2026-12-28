"""Dataset profiling: column types, missing values, ranges, top values, correlations.

The profile feeds three things: the dashboard, the schema RAG chunks, and the
ML agent's choice of features/targets.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

ID_HINTS = ("id", "_id", "uuid", "code", "key")


def semantic_type(series: pd.Series, name: str) -> str:
    n = len(series)
    nunique = series.nunique(dropna=True)
    lname = name.lower()
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if lname == "id" or lname.endswith(("_id", "uuid")) or (lname.endswith(ID_HINTS) and nunique > 0.5 * n):
        return "identifier"
    if re.search(r"(?:^|_)(?:invoice|order|bill|receipt|transaction|customer|client|account)_?(?:no|num|number)$", lname) and nunique > 100:
        return "identifier"  # a few low numbers would be "the customer's 3rd order"
    if pd.api.types.is_numeric_dtype(series):
        if nunique == 2 and set(series.dropna().unique()) <= {0, 1, 2}:  # not a fee of 45000 or 50000
            return "boolean"
        return "numeric"
    if nunique <= 2:
        return "boolean"
    if nunique > 0.5 * n:
        return "identifier" if lname.endswith(ID_HINTS) else "text"
    return "categorical"


def _num(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return round(float(v), 4)


def describe_column(name: str, sem: str, stats: dict) -> str:
    """Plain-English description used as a RAG chunk (no LLM required)."""
    readable = name.replace("_", " ")
    if sem == "numeric":
        return (f"{readable}: numeric measure ranging from {stats.get('min')} to {stats.get('max')}, "
                f"average {stats.get('mean')}.")
    if sem == "categorical":
        top = ", ".join(str(t["value"]) for t in stats.get("top_values", [])[:6])
        return f"{readable}: category with {stats.get('unique')} distinct values such as {top}."
    if sem == "datetime":
        return f"{readable}: date/time from {stats.get('min')} to {stats.get('max')}; use for trends by month or year."
    if sem == "boolean":
        top = ", ".join(str(t["value"]) for t in stats.get("top_values", []))
        return f"{readable}: yes/no style flag with values {top}; a good classification target."
    if sem == "identifier":
        return f"{readable}: unique identifier; count distinct values, do not sum or average."
    return f"{readable}: free text."


def profile_dataframe(df: pd.DataFrame) -> dict:
    n = len(df)
    columns = []
    for col in df.columns:
        s = df[col]
        sem = semantic_type(s, col)
        stats: dict = {
            "name": col,
            "dtype": str(s.dtype),
            "semantic_type": sem,
            "missing": int(s.isna().sum()),
            "missing_pct": round(float(s.isna().mean() * 100), 2) if n else 0.0,
            "unique": int(s.nunique(dropna=True)),
        }
        if sem == "numeric":
            stats.update(min=_num(s.min()), max=_num(s.max()), mean=_num(s.mean()),
                         median=_num(s.median()), std=_num(s.std()))
            hist, edges = np.histogram(s.dropna(), bins=12) if s.notna().any() else ([], [])
            stats["histogram"] = [{"bin": _num(edges[i]), "count": int(c)} for i, c in enumerate(hist)]
        elif sem == "datetime":
            stats.update(min=str(s.min().date()) if s.notna().any() else None,
                         max=str(s.max().date()) if s.notna().any() else None)
        if sem in {"categorical", "boolean"}:
            vc = s.value_counts(dropna=True).head(10)
            stats["top_values"] = [{"value": _jsonable_scalar(k), "count": int(v)} for k, v in vc.items()]
        stats["description"] = describe_column(col, sem, stats)
        columns.append(stats)

    numeric = [c["name"] for c in columns if c["semantic_type"] == "numeric"]
    correlations = []
    if len(numeric) >= 2:
        corr = df[numeric].corr(numeric_only=True)
        for i, a in enumerate(numeric):
            for b in numeric[i + 1:]:
                v = corr.loc[a, b]
                if pd.notna(v):
                    correlations.append({"a": a, "b": b, "r": round(float(v), 3)})
        correlations.sort(key=lambda x: abs(x["r"]), reverse=True)

    return {
        "rows": n,
        "columns": len(df.columns),
        "missing_cells_pct": round(float(df.isna().mean().mean() * 100), 2) if n else 0.0,
        "duplicate_rows": int(df.duplicated().sum()),
        "column_profiles": columns,
        "correlations": correlations[:15],
        "preview": [[_jsonable_scalar(v) for v in row] for row in df.head(8).itertuples(index=False)],
    }


def _jsonable_scalar(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if v is pd.NaT:
        return None
    return v if isinstance(v, (int, float, str, bool)) else str(v)
