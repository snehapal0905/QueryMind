"""Turn a dataset profile into small, retrievable knowledge chunks (schema-aware RAG).

Chunk types
- table   : what the table is, its size and date range
- column  : one per column, with type, meaning, range / example values
- metric  : business metric definitions (semantic layer), auto-inferred from column names
- example : past successful question -> SQL pairs (added at runtime, Vanna-style memory)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.services.names import split_name


@dataclass
class Chunk:
    text: str
    content_type: str
    table_name: str
    column_name: str | None = None
    extra: dict = field(default_factory=dict)


# Name patterns -> role. Used to infer metric definitions without an LLM.
ROLE_PATTERNS = {
    "quantity": r"(^|_)(qty|quantity|units|count_sold|items)($|_)",
    "price": r"(^|_)(unit_)?price($|_)|(^|_)rate($|_)",
    "amount": r"(^|_)(revenue|sales|amount|total|charges?|spend|value|income)($|_)",
    "discount": r"(^|_)discount($|_)",
    "cost": r"(^|_)cost($|_)",
    "customer": r"(^|_)(customer|client|user)_?id($|_)",
    "order": r"(^|_)(order|transaction|invoice|bill|receipt)_?(id|no|num|number)($|_)",
}


def column_roles(columns: list[dict]) -> dict[str, str]:
    roles: dict[str, str] = {}
    for c in columns:
        for role, pat in ROLE_PATTERNS.items():
            if role not in roles and re.search(pat, split_name(c["name"]).lower()):
                if role == "order" and c["semantic_type"] == "numeric" and not re.search(r"id$", c["name"].lower()):
                    continue
                if role in {"quantity", "price", "amount", "discount", "cost"} and c["semantic_type"] != "numeric":
                    continue
                roles[role] = c["name"]
    return roles


def _after_discount(gross: str, col: dict) -> str:
    """0.1 is a share, 10 a percentage and 250 an amount of money. An empty discount is no discount."""
    name, top = col["name"], col.get("max")
    value = f"COALESCE({name}, 0)" if col.get("missing") else name
    said = name.lower()
    amount, percent = re.search(r"amount|amt|value|_rs$|inr|usd", said), re.search(r"pct|percent", said)
    if top is None or top <= 1 and not amount:
        return f"{gross} * (1 - {value})"
    if not amount and (percent or top <= 100):
        return f"{gross} * (1 - {value} / 100)"
    return f"({gross} - {value})"


def infer_metrics(table: str, columns: list[dict]) -> list[dict]:
    """Semantic-layer metric definitions (WrenAI idea), inferred from column roles."""
    r = column_roles(columns)
    metrics = []
    if "quantity" in r and "price" in r:
        expr = f"{r['quantity']} * {r['price']}"
        if "discount" in r:
            expr = _after_discount(expr, next(c for c in columns if c["name"] == r["discount"]))
        metrics.append({"name": "revenue", "sql": f"SUM({expr})",
                        "description": "Total revenue / sales / income = quantity times unit price"
                                       + (" after discount" if "discount" in r else "")})
    elif "amount" in r:
        metrics.append({"name": "revenue", "sql": f"SUM({r['amount']})",
                        "description": f"Total revenue / sales / value = sum of {r['amount']}"})
    if metrics and "order" in r:
        metrics.append({"name": "average_order_value",
                        "sql": f"{metrics[0]['sql']} / COUNT(DISTINCT {r['order']})",
                        "description": "Average order / transaction / basket value = revenue per order"})
    if "customer" in r:
        metrics.append({"name": "customer_count", "sql": f"COUNT(DISTINCT {r['customer']})",
                        "description": "Number of unique customers / buyers / users"})
    if "order" in r:
        metrics.append({"name": "order_count", "sql": f"COUNT(DISTINCT {r['order']})",
                        "description": "Number of orders / transactions / purchases"})
    if "quantity" in r:
        metrics.append({"name": "units_sold", "sql": f"SUM({r['quantity']})",
                        "description": "Total units / items / quantity sold"})
    for c in columns:
        if c["semantic_type"] == "boolean" and c.get("top_values"):
            values = [str(v["value"]) for v in c["top_values"]]
            positive = next((v for v in values if v.lower() in {"yes", "true", "1"}), values[0])
            metrics.append({"name": f"{c['name']}_rate",
                            "sql": f"AVG(CASE WHEN LOWER(CAST({c['name']} AS VARCHAR)) = '{positive.lower()}' THEN 1.0 ELSE 0 END)",
                            "description": f"Share / rate / percentage of rows where {c['name']} is {positive}"})
    return metrics


def build_chunks(table: str, file_name: str, profile: dict) -> list[Chunk]:
    cols = profile.get("column_profiles", [])
    chunks: list[Chunk] = []

    dates = [c for c in cols if c["semantic_type"] == "datetime"]
    date_txt = f" Covers {dates[0]['min']} to {dates[0]['max']}." if dates else ""
    chunks.append(Chunk(
        text=(f"Table {table} (from {file_name}) has {profile['rows']} rows and {profile['columns']} columns: "
              f"{', '.join(c['name'] for c in cols)}.{date_txt}"),
        content_type="table", table_name=table))

    for c in cols:
        parts = [f"Column {c['name']} in table {table}. Type: {c['semantic_type']} ({c['dtype']}).",
                 c["description"]]
        if c["missing_pct"]:
            parts.append(f"{c['missing_pct']}% missing values.")
        chunks.append(Chunk(" ".join(parts), "column", table, c["name"],
                            {"semantic_type": c["semantic_type"]}))

    for m in infer_metrics(table, cols):
        chunks.append(Chunk(f"Metric {m['name']}: {m['description']}. SQL: {m['sql']}",
                            "metric", table, None, {"metric": m["name"], "sql": m["sql"]}))
    return chunks


def example_chunk(table: str, question: str, sql: str) -> Chunk:
    return Chunk(f"Example question: {question}\nSQL: {sql}", "example", table, None,
                 {"question": question, "sql": sql})
