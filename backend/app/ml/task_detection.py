"""Decide which ML workflow a question needs, and which column is the target.

Keyword intent detection + deterministic checks on the dataset structure (the target
must exist, forecasting needs a date column, etc.). The LLM planner may override the
target, but these checks still run on whatever it proposes.
"""
from __future__ import annotations

import re

from app.rag.chunking import column_roles, infer_metrics
from app.rag.embeddings import tokenize

PATTERNS = {
    "forecasting": r"forecast|next (month|quarter|year|week)|future|predict(ed)? (sales|revenue|demand)|projection|upcoming",
    "anomaly_detection": r"anomal|unusual|outlier|suspicious|fraud|strange|odd|abnormal|weird",
    "clustering": r"segment(s|ation)? (the |my )?customers|group (similar|customers)|cluster|segmentation|personas?|similar (customers|users)",
    "prediction": r"predict|classif|which .* (will|likely)|likely to|churn model|drivers? of|what (drives|affects|influences)|feature importance|regression|estimate",
}


def detect_tasks(question: str) -> list[str]:
    q = question.lower()
    tasks = [t for t, pat in PATTERNS.items() if re.search(pat, q)]
    if "forecasting" in tasks and "prediction" in tasks:
        tasks.remove("prediction")
    return tasks


def pick_target(question: str, profile: dict) -> str | None:
    cols = profile["column_profiles"]
    q = question.lower()
    toks = {t.rstrip("s") for t in tokenize(question)}
    candidates = [c for c in cols if c["semantic_type"] in {"numeric", "boolean", "categorical"}]
    # 1) a column named in the question, preferring the one after "predict"/"of"
    m = re.search(r"(predict|forecast|estimate|classify|drivers? of|affects?|influences?)\s+(whether\s+)?([\w\s]+)", q)
    phrase = m.group(3) if m else q
    for c in candidates:
        words = [w for w in c["name"].lower().split("_") if len(w) > 2]
        if words and all(w.rstrip("s") in {t.rstrip("s") for t in tokenize(phrase)} for w in words):
            return c["name"]
    for c in candidates:
        words = [w for w in c["name"].lower().split("_") if len(w) > 2]
        if words and all(w.rstrip("s") in toks for w in words):
            return c["name"]
    # 2) churn-like yes/no flag
    flags = [c["name"] for c in cols if c["semantic_type"] == "boolean"
             and re.search(r"churn|default|fraud|leave|cancel|target|label|outcome|converted", c["name"].lower())]
    if flags:
        return flags[0]
    if re.search(r"leave|churn|cancel", q):
        bools = [c["name"] for c in cols if c["semantic_type"] == "boolean"]
        if bools:
            return bools[-1]
    return None


def forecast_spec(question: str, table: str, profile: dict) -> dict | None:
    cols = profile["column_profiles"]
    dates = [c["name"] for c in cols if c["semantic_type"] == "datetime"]
    if not dates:
        return None
    q = question.lower()
    metrics = {m["name"]: m["sql"] for m in infer_metrics(table, cols)}
    roles = column_roles(cols)
    if re.search(r"revenue|sales|income|money", q) and "revenue" in metrics:
        expr = metrics["revenue"][4:-1]  # strip SUM( ... )
        name = "revenue"
    elif re.search(r"units|quantity|demand", q) and "quantity" in roles:
        expr, name = roles["quantity"], "units sold"
    elif re.search(r"orders?|transactions?", q):
        expr, name = None, "orders"
    elif "revenue" in metrics:
        expr, name = metrics["revenue"][4:-1], "revenue"
    else:
        expr, name = None, "row count"
    grain = "week" if "week" in q else ("quarter" if "quarter" in q else "month")
    m = re.search(r"next (\d+)", q)
    horizon = int(m.group(1)) if m else (1 if re.search(r"next (month|week|quarter)\b", q) else 3)
    return {"date_col": dates[0], "value_expr": expr, "value_name": name, "grain": grain,
            "horizon": max(1, min(horizon, 12))}
