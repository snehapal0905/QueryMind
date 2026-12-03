"""SQL safety + schema validation with SQLGlot (AST-based, not regex).

Policy for LLM- or user-written SQL:
1. Exactly one statement, and it must be a read-only query (SELECT / WITH / UNION).
2. No write/DDL/admin nodes anywhere in the tree (INSERT, UPDATE, DELETE, CREATE,
   DROP, ALTER, COPY, ATTACH, PRAGMA, SET, ...).
3. Only allow-listed tables (plus CTEs defined in the query itself).
4. No file / network / system functions (read_csv, read_parquet, glob, ...).
5. Every referenced column must exist in the table or be an alias defined in the query.

Rule 5 makes the error messages specific ("unknown column 'revenue'"), which is what
lets the SQL agent repair its own query.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

FORBIDDEN_NODES = tuple(
    getattr(exp, name) for name in (
        "Insert", "Update", "Delete", "Create", "Drop", "Alter", "Merge", "Copy", "Command",
        "Pragma", "Set", "Use", "Attach", "Detach", "Grant", "Transaction", "Commit",
        "Rollback", "LoadData", "Export",
    ) if hasattr(exp, name)
)

FORBIDDEN_FUNCTIONS = {
    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto", "read_text",
    "read_blob", "glob", "parquet_scan", "csv_scan", "json_scan", "sniff_csv", "query_table",
    "query", "getenv", "current_setting", "install", "load", "sqlite_scan", "postgres_scan",
    "mysql_scan", "delta_scan", "iceberg_scan", "http_get", "duckdb_settings", "duckdb_extensions",
    "duckdb_secrets", "pragma_version",
}


@dataclass
class ValidationResult:
    ok: bool
    sql: str
    errors: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"ok": self.ok, "sql": self.sql, "errors": self.errors,
                "tables": self.tables, "columns": self.columns}


def _func_name(node: exp.Expression) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.name).lower()
    return (node.sql_name() if hasattr(node, "sql_name") else node.key).lower()


def validate_sql(sql: str, allowed_tables: dict[str, list[str]]) -> ValidationResult:
    """allowed_tables maps table name -> list of column names."""
    sql = (sql or "").strip().rstrip(";").strip()
    if not sql:
        return ValidationResult(False, sql, ["Empty query."])

    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as exc:
        return ValidationResult(False, sql, [f"SQL syntax error: {str(exc).splitlines()[0]}"])

    if len(statements) != 1:
        return ValidationResult(False, sql, ["Only a single SQL statement is allowed."])
    tree = statements[0]
    errors: list[str] = []

    if not isinstance(tree, exp.Query):
        return ValidationResult(False, sql, [f"Only read-only SELECT queries are allowed (got {tree.key.upper()})."])

    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            errors.append(f"Forbidden operation: {node.key.upper()}.")
        if isinstance(node, exp.Func) and _func_name(node) in FORBIDDEN_FUNCTIONS:
            errors.append(f"Function '{_func_name(node)}' is not allowed.")

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    allowed_lower = {t.lower(): cols for t, cols in allowed_tables.items()}
    tables_used = []
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if not name:
            # A table function such as FROM read_csv('...') has no plain name.
            errors.append("Table functions are not allowed in FROM.")
            continue
        if name in cte_names:
            continue
        if table.args.get("db") or table.args.get("catalog"):
            errors.append(f"Qualified table '{table.sql()}' is not allowed.")
        if name not in allowed_lower:
            errors.append(f"Unknown table '{table.name}'. Available: {', '.join(allowed_tables)}.")
        tables_used.append(name)

    known_columns = {c.lower() for t in tables_used for c in allowed_lower.get(t, [])}
    if not tables_used:
        known_columns = {c.lower() for cols in allowed_lower.values() for c in cols}
    aliases = {a.alias.lower() for a in tree.find_all(exp.Alias) if a.alias}
    aliases |= {
        col.lower()
        for cte in tree.find_all(exp.CTE)
        for col in (cte.this.named_selects if isinstance(cte.this, exp.Query) else [])
    }
    aliases |= {ta.name.lower() for ta in tree.find_all(exp.TableAlias)}
    columns_used = []
    for col in tree.find_all(exp.Column):
        name = col.name.lower()
        if not name or name == "*":
            continue
        columns_used.append(col.name)
        if name not in known_columns and name not in aliases:
            errors.append(f"Unknown column '{col.name}'. Available columns: {', '.join(sorted(known_columns))}.")

    errors = list(dict.fromkeys(errors))  # de-duplicate, keep order
    return ValidationResult(not errors, tree.sql(dialect="duckdb", pretty=True), errors,
                            sorted(set(tables_used)), sorted(set(columns_used)))
