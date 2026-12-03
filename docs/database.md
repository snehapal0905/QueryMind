# Database design

Two kinds of storage, never mixed:

1. **Analytical data** — the user's uploaded files. Stored as Parquet under
   `storage/uploads/project_<id>/` and queried through DuckDB (a fresh in-memory connection per query).
2. **Application metadata** — what QueryMind knows *about* the data and what it did. SQLAlchemy models in
   `backend/app/database/models.py`; SQLite by default, PostgreSQL via `DATABASE_URL`.

```mermaid
erDiagram
  users ||--o{ projects : owns
  projects ||--o{ datasets : contains
  datasets ||--o{ dataset_columns : has
  projects ||--o{ conversations : has
  conversations ||--o{ messages : has
  conversations ||--o{ agent_runs : triggers
  datasets ||--o{ agent_runs : analysed_by
  agent_runs ||--o{ sql_queries : executes
  agent_runs ||--o{ insights : produces
  datasets ||--o{ ml_experiments : trains
```

| Table | Key fields | Purpose |
|---|---|---|
| users | id, email, created_at | accounts (single-user in v1) |
| projects | id, user_id, name | workspace |
| datasets | id, project_id, file_name, table_name, file_path, rows, columns, profile (JSON) | dataset metadata + full profile |
| dataset_columns | dataset_id, column_name, data_type, semantic_type, description | schema metadata |
| conversations | id, project_id, title | chat sessions |
| messages | conversation_id, role, content | chat history |
| agent_runs | dataset_id, question, status, plan, trace, result, duration_ms | agent execution tracking |
| sql_queries | agent_run_id, query, success, error, execution_time_ms | SQL audit log (agents + SQL Explorer) |
| ml_experiments | dataset_id, task, target, model_name, metrics, details | model results |
| insights | agent_run_id, finding, evidence | generated findings |

## Vector store
Qdrant collection `querymind_knowledge__<embedder>` — payload `{dataset_id, content_type, table_name,
column_name, text, metric, sql, question}`. See [rag-design.md](rag-design.md).
