"""All datasets as one SQL database: unique table names, joins, and relationship discovery.

The classic pipeline queries one dataset at a time. The agent and the MCP server use this
module instead, so "revenue by customer segment" can join orders to customers.
"""
from __future__ import annotations

import re
from pathlib import Path

import duckdb
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import Dataset, SqlQuery
from app.rag.chunking import infer_metrics
from app.services import data_engine
from app.sql.validator import validate_sql


def tables(db: Session) -> dict[str, Dataset]:
    """SQL name -> dataset. The newest upload keeps the plain name; older ones with the same
    name become name_<id>, so no query silently reads a different file than its name says."""
    out: dict[str, Dataset] = {}
    for ds in db.scalars(select(Dataset).order_by(Dataset.id.desc())).all():
        name = ds.table_name if ds.table_name not in out else f"{ds.table_name}_{ds.id}"
        out[name] = ds
    return out


def resolve(db: Session, ref: str | int) -> tuple[str, Dataset]:
    """Find a dataset by id, table name or file name. Raises ValueError listing what exists."""
    cat = tables(db)
    text = str(ref).strip().lower()
    for name, ds in cat.items():
        if text in {name.lower(), str(ds.id)}:
            return name, ds
    for name, ds in cat.items():
        if text in {ds.file_name.lower(), Path(ds.file_name).stem.lower()}:
            return name, ds
    raise ValueError(f"Unknown dataset '{ref}'. Available: {', '.join(cat) or 'none, import one first'}.")


def columns(ds: Dataset) -> list[dict]:
    return (ds.profile or {}).get("column_profiles", [])


def _metric_hints(errors: list[str], used: dict[str, Dataset]) -> list[str]:
    """"Unknown column 'revenue'" -> say that it is a formula, and which one."""
    hints = []
    for name, ds in used.items():
        metrics = {m["name"]: m["sql"] for m in infer_metrics(name, columns(ds))}
        aliases = {"sales": "revenue", "total_sales": "revenue", "total_revenue": "revenue", "income": "revenue",
                   "orders": "order_count", "customers": "customer_count", "units": "units_sold", "aov": "average_order_value"}
        for e in errors:
            m = re.match(r"Unknown column '([^']+)'", e)
            if m:
                word = m.group(1).lower()
                metric = word if word in metrics else aliases.get(word)
                if metric in metrics:
                    hints.append(f"'{word}' is not a column of {name}. Compute it as {metrics[metric]} (do not wrap it in another SUM).")
    return hints


def execute(db: Session, sql: str, question: str = "", max_rows: int | None = None,
            filters: dict[str, list[str]] | None = None, audit: bool = True) -> dict:
    """Validate, run and audit SQL over any number of datasets. Never raises for bad SQL.
    audit=False is for dashboards, which would otherwise fill the query history on every refresh."""
    cat = tables(db)
    check = validate_sql(sql, {n: [c["name"] for c in columns(d)] for n, d in cat.items()})
    out = {"ok": False, "sql": check.sql, "errors": check.errors, "result": None, "tables": check.tables}
    by_lower = {n.lower(): n for n in cat}
    used = [by_lower[t] for t in check.tables if t in by_lower]
    if not check.ok:
        out["errors"] = _metric_hints(check.errors, {n: cat[n] for n in used}) or check.errors
    if check.ok:
        try:
            res = data_engine.run_query_multi(check.sql, {n: Path(cat[n].file_path) for n in used}, max_rows, filters=filters)
            out.update(ok=True, result=res.to_dict())
            if res.truncated:  # say how many rows there really are, or the cut-off count reads as the answer
                try:
                    total = data_engine.run_query_multi(
                        f"SELECT count(*) FROM (\n{check.sql.rstrip().rstrip(';')}\n) AS q", {n: Path(cat[n].file_path) for n in used}, filters=filters)
                    out["result"]["total_rows"] = total.rows[0][0]
                except (duckdb.Error, TimeoutError):
                    pass  # the result is still usable without its total
        except (duckdb.Error, TimeoutError) as exc:
            out["errors"] = [f"The query did not run: {str(exc).splitlines()[0]}"]
    if used and audit:
        db.add(SqlQuery(dataset_id=cat[used[0]].id, question=question, query=check.sql, success=out["ok"],
                        error="; ".join(out["errors"]), execution_time_ms=(out["result"] or {}).get("execution_ms", 0.0)))
        db.commit()
    return out


def _key_like(col: dict) -> bool:
    return col["semantic_type"] in {"identifier", "text", "categorical"} or col["name"].lower().endswith("id")


def relationships(db: Session, min_overlap: float = 0.5) -> list[dict]:
    """Likely join keys: same column name in two tables, and values that really overlap."""
    cat = tables(db)
    frames: dict[tuple[str, str], set] = {}

    def values(table: str, column: str) -> set:
        if (table, column) not in frames:
            s = pd.read_parquet(cat[table].file_path, columns=[column])[column].dropna()
            frames[(table, column)] = set(s.astype(str).unique())
        return frames[(table, column)]

    found = []
    names = list(cat)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            right = {c["name"].lower(): c for c in columns(cat[b]) if _key_like(c)}
            for ca in columns(cat[a]):
                cb = right.get(ca["name"].lower())
                if cb is None or not _key_like(ca):
                    continue
                va, vb = values(a, ca["name"]), values(b, cb["name"])
                if not va or not vb:
                    continue
                overlap = len(va & vb) / min(len(va), len(vb))
                if overlap < min_overlap:
                    continue
                ua, ub = len(va) == cat[a].rows, len(vb) == cat[b].rows
                kind = {(True, True): "one-to-one", (True, False): "one-to-many",
                        (False, True): "many-to-one", (False, False): "many-to-many"}[(ua, ub)]
                found.append({"left": f"{a}.{ca['name']}", "right": f"{b}.{cb['name']}", "kind": kind,
                              "value_overlap": round(overlap, 3),
                              "join": f"{a} JOIN {b} ON {a}.{ca['name']} = {b}.{cb['name']}"})
    return sorted(found, key=lambda r: (r["kind"] == "many-to-many", -r["value_overlap"]))
