"""DuckDB data engine: load uploaded files and run read-only analytical queries.

Every dataset is materialised as a Parquet file next to the upload, and each query
runs on a *fresh, locked-down* DuckDB connection that only sees that one table:
- external file access disabled after the table is registered,
- no extension auto-loading,
- per-query timeout (interrupt from a timer thread) and a row cap.
"""
from __future__ import annotations

import json
import re
import threading
import time
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa

from app.config import settings

ALLOWED_EXTENSIONS = {".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".xlsx", ".xls", ".parquet"}


@lru_cache(maxsize=1)
def _reserved_words() -> frozenset[str]:
    con = duckdb.connect(":memory:")
    try:
        rows = con.execute("SELECT keyword_name FROM duckdb_keywords() WHERE keyword_category = 'reserved'").fetchall()
    finally:
        con.close()
    return frozenset(r[0].lower() for r in rows)


def safe_table_name(file_name: str) -> str:
    stem = Path(file_name).stem.lower()
    name = re.sub(r"[^a-z0-9_]+", "_", stem).strip("_") or "dataset"
    if name[0].isdigit():
        name = f"t_{name}"
    return f"{name}_" if name in _reserved_words() else name[:60]


def safe_column_names(columns) -> list[str]:
    """Names that work unquoted in SQL and pandas: "Total Sales ($)" -> "Total_Sales", "order" -> "order_"."""
    out: list[str] = []
    seen: set[str] = set()
    for i, col in enumerate(columns):
        name = re.sub(r"\W+", "_", str(col).strip())
        if name != str(col).strip():  # only tidy underscores we introduced
            name = re.sub(r"_+", "_", name).strip("_")
        name = name or f"col_{i}"
        if name[0].isdigit():
            name = f"c_{name}"
        if name.lower() in _reserved_words():
            name = f"{name}_"
        base, n = name, 2
        while name.lower() in seen:  # DuckDB column names are case-insensitive
            name, n = f"{base.rstrip('_')}_{n}", n + 1
        seen.add(name.lower())
        out.append(name)
    return out


def _read_csv(path: Path) -> pd.DataFrame:
    """CSV in UTF-8 or Windows encoding (Excel's default), separated by comma, semicolon or tab."""
    encoding = "utf-8"
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        encoding = "cp1252"
        try:
            df = pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            encoding = "latin-1"
            df = pd.read_csv(path, encoding=encoding)
    if len(df.columns) == 1:
        sep = next((s for s in (";", "\t") if s in str(df.columns[0])), None)
        if sep:
            df = pd.read_csv(path, sep=sep, encoding=encoding)
    return df


def _read_json(path: Path) -> pd.DataFrame:
    """A list of records, one record per line, or an object that holds one list of records
    (the usual shape of an API response). Nested objects become columns such as address_city."""
    text = path.read_text(encoding="utf-8-sig")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
        if len(lists) == 1:
            data = lists[0]
        elif data and all(isinstance(v, list) for v in data.values()):
            return pd.DataFrame(data)  # {"column": [values]}
        else:
            data = [data]
    if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
        raise ValueError("The JSON must be a list of records.")
    df = pd.json_normalize(data, sep="_")
    for c in df.columns:  # lists inside a record cannot be a column value, so keep them as text
        if df[c].map(lambda v: isinstance(v, (list, dict))).any():
            df[c] = df[c].map(lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
    return df


def read_file(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext == ".csv":
        df = _read_csv(path)
    elif ext == ".tsv":
        df = pd.read_csv(path, sep="\t")
    elif ext in {".json", ".jsonl", ".ndjson"}:
        df = _read_json(path)
    elif ext in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif ext == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    df.columns = safe_column_names(df.columns)
    # Parse obvious date columns so DuckDB gets real DATE/TIMESTAMP types.
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_datetime64_any_dtype(df[col]) and re.search(r"date|time|day|month", col, re.I):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # "Sat", "Sun" in a column called day
                parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() > 0.9:
                df[col] = parsed
    return df


def to_parquet(df: pd.DataFrame, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(dest, index=False)
    except (pa.ArrowInvalid, pa.ArrowTypeError):  # a column that mixes numbers and text
        df = df.copy()
        for c in df.columns:
            if df[c].dtype == object and df[c].map(type)[df[c].notna()].nunique() > 1:
                df[c] = df[c].map(str).where(df[c].notna(), None)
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


def _where(con: duckdb.DuckDBPyConnection, path: str, filters: dict[str, list[str]]) -> tuple[str, list]:
    """Dashboard filters: {"region": ["North"], "order_date": ["2024-01-01..2024-03-31"]}. Applied to every
    table that has the column. Values are bound as parameters, never written into the SQL."""
    types = {r[0].lower(): (r[0], r[1]) for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}')").fetchall()}
    parts, params = [], []
    for column, values in filters.items():
        if column.lower() not in types or not values:
            continue
        name, kind = types[column.lower()]
        if kind.startswith(("DATE", "TIMESTAMP")):
            first, _, last = values[0].partition("..")
            for op, day in ((">=", first), ("<=", last)):
                if day:
                    parts.append(f'CAST("{name}" AS DATE) {op} CAST(? AS DATE)')
                    params.append(day)
        else:
            parts.append(f'CAST("{name}" AS VARCHAR) IN ({", ".join("?" * len(values))})')
            params += values
    return (" WHERE " + " AND ".join(parts) if parts else ""), params


def _connect(tables: dict[str, Path], filters: dict[str, list[str]] | None = None) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:", config={"autoload_known_extensions": False,
                                                      "autoinstall_known_extensions": False})
    for table_name, parquet_path in tables.items():
        path = str(parquet_path).replace("'", "''")
        where, params = _where(con, path, filters) if filters else ("", [])
        con.execute(f'CREATE TABLE "{table_name}" AS SELECT * FROM read_parquet(\'{path}\'){where}', params)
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
    """Execute already-validated SQL on one table. Raises duckdb.Error / TimeoutError on failure."""
    return run_query_multi(sql, {table_name: parquet_path}, max_rows, timeout)


def run_query_multi(sql: str, tables: dict[str, Path], max_rows: int | None = None, timeout: float | None = None,
                    filters: dict[str, list[str]] | None = None) -> QueryResult:
    """Same as run_query, with every named table available for joins."""
    max_rows = max_rows or settings.sql_max_rows
    timeout = timeout or settings.sql_timeout_seconds
    con = _connect(tables, filters)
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
