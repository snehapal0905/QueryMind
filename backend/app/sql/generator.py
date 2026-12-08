"""Natural language -> DuckDB SQL.

Two generators share one interface:
- `llm_sql`        : prompt grounded in retrieved schema chunks, metric definitions and
                     past examples (RAG). Used when an LLM key is configured.
- `rule_based_sql` : deterministic parser over the dataset profile + metric layer.
                     Handles the common analytics shapes (aggregate by dimension, time
                     trends, top-N, filters) with no LLM at all, and doubles as the
                     repair fallback when LLM SQL fails validation.
"""
from __future__ import annotations

import re

from app.llm import client as llm
from app.rag.chunking import infer_metrics
from app.rag.embeddings import tokenize

SQL_SYSTEM = """You are QueryMind's SQL agent. Write ONE read-only DuckDB SQL query.
Rules:
- Use ONLY the table and columns listed. Never invent columns.
- Prefer the provided metric definitions for business terms (revenue, AOV, rates).
- Use date_trunc('month', col) for monthly trends; order time series by time ascending.
- Round money/ratios with ROUND(x, 2). Add LIMIT 50 unless the question needs fewer rows.
- No DDL/DML, no file functions.
Return JSON: {"sql": "...", "explanation": "one sentence"}"""

TIME_GRAINS = {"daily": "day", "day": "day", "weekly": "week", "week": "week", "monthly": "month",
               "month": "month", "months": "month", "quarterly": "quarter", "quarter": "quarter",
               "yearly": "year", "year": "year", "annual": "year", "trend": "month", "over time": "month"}
WORD_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10}


def _schema_text(table: str, profile: dict) -> str:
    lines = [f"TABLE {table}("]
    for c in profile["column_profiles"]:
        extra = ""
        if c.get("top_values"):
            extra = " values: " + ", ".join(str(v["value"]) for v in c["top_values"][:6])
        elif c["semantic_type"] in {"numeric", "datetime"}:
            extra = f" range: {c.get('min')} .. {c.get('max')}"
        lines.append(f"  {c['name']} {c['dtype']} -- {c['semantic_type']}{extra}")
    return "\n".join(lines) + "\n)"


def llm_sql(question: str, table: str, profile: dict, context: dict,
            previous_sql: str | None = None, errors: list[str] | None = None) -> dict:
    parts = [f"QUESTION: {question}", "", "SCHEMA:", _schema_text(table, profile)]
    if context.get("metrics"):
        parts += ["", "METRIC DEFINITIONS:"] + [f"- {m['name']} = {m['sql']}" for m in context["metrics"]]
    if context.get("hits"):
        parts += ["", "RETRIEVED CONTEXT:"] + [f"- {h['text']}" for h in context["hits"][:6]]
    if context.get("examples"):
        parts += ["", "SIMILAR PAST QUESTIONS:"] + [f"Q: {e['question']}\nSQL: {e['sql']}" for e in context["examples"]]
    if previous_sql:
        parts += ["", "YOUR PREVIOUS SQL FAILED:", previous_sql, "ERRORS:", *errors, "Fix it."]
    out = llm.complete_json(SQL_SYSTEM, "\n".join(parts))
    return {"sql": out.get("sql", ""), "explanation": out.get("explanation", ""), "generator": llm.model_name()}


# --------------------------------------------------------------------------- rule-based

def _stem(w: str) -> str:
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    return w[:-1] if w.endswith("s") and not w.endswith("ss") else w


# Everyday words for common flag columns ("likely to leave" -> churn).
_LEAVE = r"\b(leav(e|es|ing)|quit(s|ting)?|cancel\w*|attrition)\b"
SYNONYMS = {"churn": _LEAVE, "churned": _LEAVE}


def _synonym(q: str, col: str) -> re.Match | None:
    pattern = SYNONYMS.get(col.lower())
    return re.search(pattern, q) if pattern else None


def _mentions(q: str, toks: set[str], col: str) -> bool:
    words = col.lower().split("_")
    name = col.lower().replace("_", " ")
    if name in q or _synonym(q, col):
        return True
    stems = {_stem(w) for w in toks}
    meaningful = [w for w in words if w not in {"id", "of", "the", "is"} and len(w) > 2]
    return bool(meaningful) and all(_stem(w) in stems for w in meaningful)


def _position(q: str, col: str) -> int:
    """Where the question first mentions a column, so dimensions keep the question's order."""
    name = col.lower().replace("_", " ")
    if name in q:
        return q.index(name)
    hits = [m.start() for w in col.lower().split("_") if len(w) > 2
            for m in [re.search(rf"\b{re.escape(_stem(w))}", q)] if m]
    syn = _synonym(q, col)
    return min(hits + ([syn.start()] if syn else []), default=len(q))


FLAG_VALUES ={"yes", "no", "true", "false", "1", "0", "y", "n"}


def _value_filters(q: str, cols: list[dict], skip: set[str]) -> list[str]:
    filters = []
    for c in cols:
        if c["name"] in skip or c["semantic_type"] not in {"categorical", "boolean"}:
            continue
        for v in c.get("top_values", []):
            val = str(v["value"])
            if len(val) > 2 and re.search(rf"\b{re.escape(val.lower())}\b", q):
                filters.append(f"{c['name']} = '{val.replace(chr(39), chr(39) * 2)}'")
                break
    return filters


def rule_based_sql(question: str, table: str, profile: dict) -> dict:
    q = question.lower()
    toks = set(tokenize(question))
    cols = profile["column_profiles"]
    metrics = {m["name"]: m["sql"] for m in infer_metrics(table, cols)}
    numeric = [c["name"] for c in cols if c["semantic_type"] == "numeric"]
    dims = [c["name"] for c in cols if c["semantic_type"] in {"categorical", "boolean"}]
    dates = [c["name"] for c in cols if c["semantic_type"] == "datetime"]

    # ---- measure
    measure, alias = "COUNT(*)", "row_count"
    mentioned_num = [c for c in numeric if _mentions(q, toks, c)]
    boolean_cols = [c["name"] for c in cols if c["semantic_type"] == "boolean"
                    and {str(v["value"]).lower() for v in c.get("top_values", [])} <= FLAG_VALUES]
    flags = [b for b in boolean_cols if _mentions(q, toks, b)]
    rate_word = re.search(r"\b(rate|percent|share|proportion|likely)", q)
    if rate_word and len(flags) > 1:
        # "Churn rate for senior citizens": the rate belongs to the flag named just before it.
        before = [b for b in flags if _position(q, b) < rate_word.start()]
        flags = sorted(before, key=lambda b: -_position(q, b)) + [b for b in flags if b not in before]
    rate_col = flags[0] if flags else None
    if re.search(r"average (order|transaction|basket) value|\baov\b", q) and "average_order_value" in metrics:
        measure, alias = metrics["average_order_value"], "avg_order_value"
    elif re.search(r"revenue|sales|money|income|earn|turnover", q) and "revenue" in metrics:
        measure, alias = metrics["revenue"], "revenue"
    elif rate_col and re.search(r"rate|percent|share|proportion|likely|%", q):
        measure, alias = metrics[f"{rate_col}_rate"], f"{rate_col}_rate"
    elif mentioned_num:
        col = mentioned_num[0]
        if re.search(r"average|avg|mean|typical", q):
            measure, alias = f"AVG({col})", f"avg_{col}"
        elif re.search(r"max|maximum|largest|biggest|highest", q) and not dims:
            measure, alias = f"MAX({col})", f"max_{col}"
        elif re.search(r"\bmin\b|minimum|smallest", q):
            measure, alias = f"MIN({col})", f"min_{col}"
        else:
            measure, alias = f"SUM({col})", f"total_{col}"
    elif re.search(r"customers?|buyers?|clients?", q) and re.search(r"how many|number|count|unique", q) \
            and "customer_count" in metrics:
        measure, alias = metrics["customer_count"], "customers"
    elif re.search(r"orders?|transactions?|purchases?", q) and "order_count" in metrics:
        measure, alias = metrics["order_count"], "orders"
    elif rate_col:
        measure, alias = metrics[f"{rate_col}_rate"], f"{rate_col}_rate"
    measure = f"ROUND({measure}, 2)" if alias != "row_count" else measure

    # ---- grouping: time grain or categorical dimension
    grain = next((g for k, g in TIME_GRAINS.items() if re.search(rf"\b{k}\b", q)), None)
    # The flag whose rate is measured is not also a dimension; any other mentioned flag is
    # ("Average tenure by churn" groups by churn).
    rate_measured = rate_col is not None and alias == f"{rate_col}_rate"
    group_dims = sorted((d for d in dims if _mentions(q, toks, d) and not (rate_measured and d == rate_col)),
                        key=lambda d: _position(q, d))
    select, group_by, order = [], [], f"{alias} DESC"
    ranking = bool(re.search(r"which|highest|most|best|peak|top|lowest|least|worst", q))
    if grain and dates:
        select.append(f"date_trunc('{grain}', {dates[0]}) AS {grain}")
        group_by.append("1")
        order = f"{alias} DESC" if ranking else f"{grain} ASC"
    for d in group_dims[:2]:
        select.append(d)
        group_by.append(d)
    if re.search(r"lowest|least|bottom|worst|smallest|fewest", q):
        order = f"{alias} ASC"
    select.append(f"{measure} AS {alias}")

    where = _value_filters(q, cols, set(group_dims)) + [f"{d} IS NOT NULL" for d in group_dims[:2]]
    m = re.search(r"\btop\s+(\d+|" + "|".join(WORD_NUM) + r")\b", q)
    limit = (int(m.group(1)) if m.group(1).isdigit() else WORD_NUM[m.group(1)]) if m else 50

    sql = f"SELECT {', '.join(select)}\nFROM {table}"
    if where:
        sql += "\nWHERE " + " AND ".join(where)
    if group_by:
        sql += f"\nGROUP BY {', '.join(group_by)}\nORDER BY {order}"
    sql += f"\nLIMIT {limit}"
    expl = f"Computes {alias.replace('_', ' ')}" + (f" by {', '.join(group_dims)}" if group_dims else "") \
        + (f" per {grain}" if grain and dates else "") + (f" where {' and '.join(where)}" if where else "") + "."
    return {"sql": sql, "explanation": expl, "generator": "rule-based"}


def generate_sql(question: str, table: str, profile: dict, context: dict,
                 previous_sql: str | None = None, errors: list[str] | None = None,
                 force_rules: bool = False) -> dict:
    if not force_rules and llm.is_available():
        try:
            return llm_sql(question, table, profile, context, previous_sql, errors)
        except llm.LLMUnavailable:
            pass
    return rule_based_sql(question, table, profile)
