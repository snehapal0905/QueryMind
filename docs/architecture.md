# Architecture

QueryMind is built on one rule: **the LLM decides and explains; code computes.**
SQL runs in DuckDB, models train in scikit-learn/statsmodels, and every number in an
answer is checked against those results before it is shown.

## System diagram

```mermaid
flowchart TD
    U[User] --> FE[React dashboard<br/>Vite · Tailwind · Recharts]
    FE -->|REST + NDJSON stream| API[FastAPI backend]
    API --> G[LangGraph workflow]

    subgraph Agents
      P[Planner] --> A[Data Analyst]
      A -->|sql task| R[RAG Retriever]
      R --> S[SQL Agent]
      S --> V{Result Validator}
      V -->|invalid, retries left| SR[SQL Repair] --> V
      V -->|valid / give up| M[ML Agent]
      A -->|ML only| M
      M --> I[Insight Agent]
      I --> RV[Reviewer]
    end

    G --> P
    R <--> Q[(Qdrant<br/>schema · metrics · examples)]
    V <--> D[(DuckDB<br/>read-only, per query)]
    M <--> SK[scikit-learn · statsmodels]
    API <--> PG[(SQLite / PostgreSQL<br/>app metadata)]
    RV --> OUT[Answer · charts · PDF/MD/CSV report]
```

## Request lifecycle (one question)

| Step | Component | What happens | Code |
|---|---|---|---|
| 1 | Planner | Chooses tasks (`sql`, `prediction`, `anomaly_detection`, `clustering`, `forecasting`) and an ML target; validated against the dataset | `backend/app/agents/planner.py` |
| 2 | Data Analyst | Summarises the profile: types, missing values, correlations | `agents/analyst.py` |
| 3 | RAG Retriever | Hybrid dense + BM25 search, fused with RRF, over schema/metric/example chunks | `rag/retrieval.py` |
| 4 | SQL Agent | Generates DuckDB SQL grounded in the retrieved context | `sql/generator.py` |
| 5 | Validator / Repair | SQLGlot policy check → execute → sanity checks; repairs at most twice | `agents/sql_agent.py`, `sql/validator.py` |
| 6 | ML Agent | Runs only the ML workflows in the plan | `agents/ml_agent.py`, `ml/*` |
| 7 | Insight Agent | Findings with evidence, recommendations, limitations, chart specs | `agents/insight_agent.py`, `agents/charts.py` |
| 8 | Reviewer | Grounding check: every number in the summary must appear in the evidence | `agents/reviewer.py` |

Conditional edges mean a pure SQL question never touches the ML agent and an ML-only
question never generates SQL. Every node appends to `trace`, which is streamed to the UI
and stored in `agent_runs`.

## Two modes: with and without an LLM

| | No API key (default) | With `GROQ_API_KEY` or `GEMINI_API_KEY` |
|---|---|---|
| Planner | keyword intent + dataset checks | LLM JSON plan, then the same checks |
| SQL | deterministic parser over profile + metric layer | LLM prompt grounded by RAG; parser is the repair fallback |
| Summary | template built from findings | LLM narrative, rejected by the Reviewer if it adds numbers |
| ML, SQL execution, validation | identical | identical |

This makes the project demo-able anywhere and makes the LLM's contribution measurable
(`eval/run_eval.py --llm`).

## Technology choices

| Layer | Choice | Why |
|---|---|---|
| API | FastAPI | typed, async, auto docs at `/docs` |
| SQL engine | DuckDB | fast analytics over uploaded files, embeddable, no server |
| SQL safety | SQLGlot | real AST parsing instead of regex |
| Vector DB | Qdrant (local mode) | same API as a Qdrant server; no infra for the demo |
| Sparse search | rank-bm25 | exact column-name matching |
| Embeddings | all-MiniLM-L6-v2 (384-d) | small, fast, good for short schema text; hashing fallback |
| Agents | LangGraph | explicit state, conditional edges, bounded loops |
| ML | scikit-learn, XGBoost, statsmodels | standard, measurable, explainable |
| App DB | SQLAlchemy (SQLite → PostgreSQL) | zero-setup locally, Postgres in production |
| Frontend | React, Vite, Tailwind v4, Recharts | fast dev loop, clean UI |

## Repository layout

```
backend/app/
  api/routes/     datasets · sql · rag · ml · agent · reports
  agents/         state · planner · analyst · sql_agent · ml_agent · insight_agent · reviewer · graph
  rag/            chunking · embeddings · vector_store · retrieval · ingestion
  sql/            validator · generator · executor
  ml/             preprocessing · supervised · anomaly · clustering · forecasting · task_detection
  services/       data_engine · profiling · datasets · ml_service · agent_service · reports
  database/       models · session
  llm/            client (Groq / Gemini over HTTPS)
frontend/src/     pages · components · hooks · services
eval/             questions.json · run_eval.py · results.json
datasets/         generate_samples.py · sample_data/
```
