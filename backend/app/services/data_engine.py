"""DuckDB data engine: load uploaded files and run read-only analytical queries.

Every dataset is materialised as a Parquet file next to the upload, and each query
runs on a *fresh, locked-down* DuckDB connection that only sees that one table:
- external file access disabled after the table is registered,
- no extension auto-loading,
- per-query timeout (interrupt from a timer thread) and a row cap.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

from app.config import settings

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".parquet"}


def safe_table_name(file_name: str) -> str:
    stem = Path(file_name).stem.lower()
    name = re.sub(r"[^a-z0-9_]+", "_", stem).strip("_") or "dataset"
    if name[0].isdigit():
        name = f"t_{name}"
    return name[:60]


def read_file(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif ext == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    df.columns = [re.sub(r"\s+", "_", str(c).strip()) or f"col_{i}" for i, c in enumerate(df.columns)]
    # Parse obvious date columns so DuckDB gets real DATE/TIMESTAMP types.
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_datetime64_any_dtype(df[col]) and re.search(r"date|time|day|month", col, re.I):
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() > 0.9:
                df[col] = parsed
    return df


def to_parquet(df: pd.DataFrame, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dest, index=False)
    return dest


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list]
    row_count: int
    truncated: bool
    execution_ms: float

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=self.columns)

    def to_dict(self) -> dict:
        return {
            "columns": self.columns,
            "rows": self.rows,
            "row_count": self.row_count,
            "truncated": self.truncated,
            "execution_ms": round(self.execution_ms, 2),
        }


def _connect(table_name: str, parquet_path: Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:", config={"autoload_known_extensions": False,
                                                      "autoinstall_known_extensions": False})
    path = str(parquet_path).replace("'", "''")
    con.execute(f'CREATE TABLE "{table_name}" AS SELECT * FROM read_parquet(\'{path}\')')
    # From here on, SQL cannot read/write files or reach the network.
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    return con


def _jsonable(value):
    if value is None:
        return None
    if isinstance(value, float) and value != value:  # NaN
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, (int, float, str, bool)):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


def run_query(sql: str, table_name: str, parquet_path: Path,
              max_rows: int | None = None, timeout: float | None = None) -> QueryResult:
    """Execute already-validated SQL. Raises duckdb.Error / TimeoutError on failure."""
    max_rows = max_rows or settings.sql_max_rows
    timeout = timeout or settings.sql_timeout_seconds
    con = _connect(table_name, parquet_path)
    timed_out = threading.Event()

    def _interrupt():
        timed_out.set()
        con.interrupt()

    timer = threading.Timer(timeout, _interrupt)
    start = time.perf_counter()
    timer.start()
    try:
        cur = con.execute(sql)
        columns = [d[0] for d in cur.description] if cur.description else []
        raw = cur.fetchmany(max_rows + 1)
    except duckdb.InterruptException as exc:
        raise TimeoutError(f"Query exceeded {timeout:.0f}s limit") from exc
    except duckdb.Error:
        if timed_out.is_set():
            raise TimeoutError(f"Query exceeded {timeout:.0f}s limit")
        raise
    finally:
        timer.cancel()
        con.close()
    elapsed = (time.perf_counter() - start) * 1000
    truncated = len(raw) > max_rows
    rows = [[_jsonable(v) for v in r] for r in raw[:max_rows]]
    return QueryResult(columns, rows, len(rows), truncated, elapsed)


def load_dataframe(parquet_path: Path) -> pd.DataFrame:
    return pd.read_parquet(parquet_path)
