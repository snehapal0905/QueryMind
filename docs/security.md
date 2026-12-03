# Security and reliability

An app that runs generated SQL must not trust the generator. Controls implemented:

| # | Requirement | Implementation |
|---|---|---|
| 1 | Read-only SQL | SQLGlot AST root must be a query; any INSERT/UPDATE/DELETE/CREATE/DROP/ALTER/COPY/ATTACH/PRAGMA/SET node anywhere is rejected (`sql/validator.py`) |
| 2 | AST validation | `sqlglot.parse(..., read="duckdb")`, exactly one statement |
| 3 | Allow-lists | only the dataset's table (and CTEs it defines); every column must exist or be an alias |
| 4 | No file/network access | blocked functions (`read_csv`, `read_parquet`, `glob`, `getenv`, scanners…); DuckDB connection runs `SET enable_external_access=false` + `lock_configuration=true`; extension auto-install/load disabled |
| 5 | Timeouts and limits | per-query timer calls `connection.interrupt()` after `SQL_TIMEOUT_SECONDS`; result capped at `SQL_MAX_ROWS` |
| 6 | Upload limits | extension allow-list (CSV/Excel/Parquet), `MAX_UPLOAD_MB`, empty-file check |
| 7 | Dataset isolation | each query connection contains exactly one dataset's table |
| 8 | No LLM-generated code | ML runs through fixed functions; the LLM only picks tasks/targets, which are validated |
| 9 | Bounded agents | at most 2 SQL repairs, then an explicit failed state |
| 10 | Grounded answers | Reviewer rejects summaries with numbers absent from results |
| 11 | Secrets | keys only in `.env` (git-ignored); never sent to the frontend or put in prompts; prompts contain schema + aggregates, not raw rows |

Tests: `backend/tests/test_sql_validator.py` covers allowed and blocked queries.

Known limits for a public deployment: no authentication yet (single workspace), and Qdrant/SQLite are
local files — use a Qdrant server, PostgreSQL and an auth layer before multi-user hosting.
