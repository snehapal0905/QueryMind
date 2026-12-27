# Security and reliability

An app that runs generated SQL must not trust the generator. Controls implemented:

| # | Requirement | Implementation |
|---|---|---|
| 1 | Read-only SQL | SQLGlot AST root must be a query; any INSERT/UPDATE/DELETE/CREATE/DROP/ALTER/COPY/ATTACH/PRAGMA/SET node anywhere is rejected (`sql/validator.py`) |
| 2 | AST validation | `sqlglot.parse(..., read="duckdb")`, exactly one statement |
| 3 | Allow-lists | only the dataset's table (and CTEs it defines); every column must exist or be an alias |
| 4 | No file/network access | blocked functions (`read_csv`, `read_parquet`, `glob`, `getenv`, scanners…); DuckDB connection runs `SET enable_external_access=false` + `lock_configuration=true`; extension auto-install/load disabled |
| 5 | Timeouts and limits | per-query timer calls `connection.interrupt()` after `SQL_TIMEOUT_SECONDS`; result capped at `SQL_MAX_ROWS` |
| 6 | Upload limits | extension allow-list (CSV/TSV/JSON/Excel/Parquet), `MAX_UPLOAD_MB`, empty-file check |
| 7 | Dataset isolation | each query connection contains only the tables the query names: one in Quick answers, several in the agent |
| 8 | LLM-generated code | ML runs through fixed functions. Only the agent's `run_python` runs generated code, under the rules below |
| 9 | Bounded agents | at most 2 SQL repairs, then an explicit failed state |
| 10 | Grounded answers | Reviewer rejects summaries with numbers absent from results |
| 11 | Secrets | keys only in `.env` (git-ignored); never sent to the frontend or put in prompts; in Quick answers, prompts contain schema + aggregates, not raw rows. The agent sends query results, which can include rows, to the model you choose; with Ollama they stay on the computer |

Tests: `backend/tests/test_sql_validator.py` covers allowed and blocked queries.

## The agent and local mode

`querymind serve` turns on local mode. A hosted deployment does not. That removes `/mcp`, reading local files, downloading links and
running Python. With accounts on, the agent can still save reports and exports, in the account's own folder.

| Risk | Control |
|---|---|
| Generated Python | **Not a sandbox**: it runs as you, with your files and network. It needs your approval for each run, with the full code shown, unless you tick "without asking". It gets no API keys, a time limit and an output cap. `QUERYMIND_ALLOW_PYTHON=0` removes it |
| Downloading a link | approved each time; public internet addresses only, checked again on every redirect, and the connection goes to the address that was checked; `MAX_UPLOAD_MB` applies |
| Reading files | only the workspace and folders named with `--folder`; links are resolved first; hidden files, keys and files named like credentials are refused |
| Writing files | only new files in the workspace; nothing is overwritten |
| Instructions hidden in data | the prompt says data is not instructions, but the real protection is approval for every risky tool |
| Other websites calling the local API | listens on 127.0.0.1 only; unknown `Host` headers are rejected (DNS rebinding); the MCP endpoint also checks `Origin` |
| Model files | joblib files can run code when loaded, so only files QueryMind wrote are loaded; there is no model upload |
| Files the agent made | served as downloads, so generated HTML cannot run on the app's origin |

With "Run code and deletions without asking" on, text hidden in a file could lead the agent to run code. Leave it off
when you work with files from people you do not know.

## Accounts

`QUERYMIND_ACCOUNTS=1` turns on sign-up for a server that other people use. Local mode never has accounts.

| Risk | Control |
|---|---|
| Seeing someone else's data | every query is filtered by owner in one place (`database/tenancy.py`), not route by route. Code that does not say who is asking gets nothing. `tests/test_accounts.py` walks the real list of routes as a second person, so a new route is covered too |
| Someone else's files | reports, projects and exports are kept in one folder per account; paths that leave it are refused |
| Stolen database | passwords are stored as scrypt hashes, session and reset tokens as SHA-256 hashes |
| Guessing passwords | sign-in attempts are limited per address and per account |
| Finding out who has an account | "Forgot password" answers the same either way |
| Other sites posting as you | `SameSite` cookie, and cross-site POST requests are refused |
| Runaway cost | daily limits per plan for questions and trainings, and caps on datasets, file size and saved files |
| Leaving | "Delete my account" removes the account's rows and files |

Where mail is set up, a new account must confirm its address through a mailed link; until then it has a smaller allowance
(1 dataset, 10 questions and 1 training a day). Without mail, addresses are not confirmed.

Known limits: there is no two-step sign-in and no payment system (plans are set with
`querymind user plan EMAIL PLAN`). SQLite and the local Qdrant files suit one server process: use PostgreSQL and a
Qdrant server for more. No outside security test has been done. Get one before you store sensitive customer data.
