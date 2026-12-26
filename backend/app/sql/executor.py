"""Validate -> execute -> audit. The only path by which any SQL reaches DuckDB."""
from __future__ import annotations

from pathlib import Path

import duckdb
from sqlalchemy.orm import Session

from app.database.models import Dataset, SqlQuery
from app.services import data_engine
from app.sql.validator import validate_sql


def schema_of(ds: Dataset) -> dict[str, list[str]]:
    return {ds.table_name: [c["name"] for c in ds.profile.get("column_profiles", [])]}


def safe_execute(db: Session | None, ds: Dataset, sql: str, question: str = "",
                 agent_run_id: int | None = None) -> dict:
    """Returns {"ok", "sql", "errors", "result"}; never raises for bad SQL."""
    check = validate_sql(sql, schema_of(ds))
    out = {"ok": False, "sql": check.sql, "errors": check.errors, "result": None}
    if check.ok:
        try:
            res = data_engine.run_query(check.sql, ds.table_name, Path(ds.file_path))
            out.update(ok=True, result=res.to_dict())
        except (duckdb.Error, TimeoutError) as exc:
            out["errors"] = [f"The query did not run: {str(exc).splitlines()[0]}"]
    if db is not None:
        db.add(SqlQuery(agent_run_id=agent_run_id, dataset_id=ds.id, question=question, query=check.sql,
                        success=out["ok"], error="; ".join(out["errors"]),
                        execution_time_ms=(out["result"] or {}).get("execution_ms", 0.0)))
        db.commit()
    return out
