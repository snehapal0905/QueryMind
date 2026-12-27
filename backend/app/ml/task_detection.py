"""Decide which ML workflow a question needs, and which column is the target.

Keyword intent detection + deterministic checks on the dataset structure (the target
must exist, forecasting needs a date column, etc.). The LLM planner may override the
target, but these checks still run on whatever it proposes.
"""
from __future__ import annotations

import re

from app.rag.embeddings import tokenize

LEAVE = r"\b(leav(e|es|ing)|quit(s|ting)?|cancel\w*|attrition)\b"

PATTERNS = {
    "forecasting": r"forecast|next (\w+ )?(day|week|month|quarter|year)s?\b|future|predict(ed)? (sales|revenue|demand)|projection|upcoming",
    "anomaly_detection": r"anomal|unusual|outlier|suspicious|fraud|strange|odd|abnormal|weird",
    "clustering": r"segment(s|ation)? (the |my )?customers|group (similar|customers)|cluster|segmentation|personas?|similar (customers|users)",
    "prediction": r"predict|classif|which .* (will|likely)|likely to|churn model|drivers? of|what (drives|affects|influences)|feature importance|regression|estimate",
}


MODEL = r"\b(?:build|train|make|create|fit|develop)\b.*\b(?:model|classifier|random forest|xgboost|(?:logistic|linear) regression|neural network)\b"


def detect_tasks(question: str) -> list[str]:
    q = question.lower()
    tasks = [t for t, pat in PATTERNS.items() if re.search(pat, q)]
    if "forecasting" not in tasks and re.search(r"\b(?:how (?:much|many)|what)\b.*\bwill\b|\bwill\b.*\b(?:go up|go down|rise|fall|grow|increase|decrease|drop)\b", q) and not re.search(LEAVE + r"|churn", q):
        tasks.append("forecasting")
    if "prediction" not in tasks and re.search(MODEL, q):
        tasks.append("prediction")
    if "forecasting" in tasks and "prediction" in tasks:
        tasks.remove("prediction")
    return tasks


def pick_target(question: str, profile: dict) -> str | None:
    cols = profile["column_profiles"]
    q = question.lower()
    toks = {t.rstrip("s") for t in tokenize(question)}
    candidates = [c for c in cols if c["semantic_type"] in {"numeric", "boolean", "categorical"}]
    # 0) "likely to leave" means churn, even when another column is also named
    if re.search(LEAVE, q):
        churn = next((c["name"] for c in candidates if re.search(r"churn|attrition", c["name"].lower())), None)
        if churn:
            return churn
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
    from app.sql import series
    return series.plan(question, table, profile)
