# Reference projects and licenses

QueryMind is an **independent implementation**. The projects below were studied for their
publicly documented ideas; **no source code was copied from them**. License data was checked
against the GitHub API on 2026-12-03 — re-check before reusing any code, because licenses change.

| Project | What we learned from it | License (GitHub API) | Status |
|---|---|---|---|
| [vanna-ai/vanna](https://github.com/vanna-ai/vanna) | Retrieval-augmented Text-to-SQL: store schema (DDL), documentation and past question→SQL pairs, retrieve the closest ones into the prompt. QueryMind's "SQL memory" is this idea. | MIT | **Archived / read-only** — reference only, not a dependency |
| [Canner/WrenAI](https://github.com/Canner/WrenAI) | A *semantic layer*: business metrics (e.g. `revenue = quantity * unit_price`) defined once and reused, so SQL is consistent. QueryMind stores metric definitions as RAG chunks. | Reported as "Other" (mixed licenses per directory; check each component — parts have been AGPL-3.0) | Active |
| [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph) | Stateful agent graphs: typed state, nodes, conditional edges, retry loops. **Used as a dependency** for the agent workflow. | MIT | Active |
| [sinaptik-ai/pandas-ai](https://github.com/sinaptik-ai/pandas-ai) | Conversational analysis of DataFrames. QueryMind deliberately does **not** let the LLM run arbitrary Python (PandasAI's approach); it calls fixed, tested tools instead. | MIT for most code, with a separate license for any `pandasai/ee/` directory | Active (last push Oct 2025) |
| [eosphoros-ai/DB-GPT](https://github.com/eosphoros-ai/DB-GPT) | Full product shape: data agents + knowledge base + data apps. Inspired the multi-page dashboard. | MIT | Active |

## Libraries QueryMind depends on

| Library | Role | License |
|---|---|---|
| FastAPI, Uvicorn | API server | MIT / BSD-3 |
| DuckDB | Analytical SQL over uploaded CSV/Excel | MIT |
| SQLGlot | Parse + validate generated SQL (read-only policy) | MIT |
| Qdrant client (local mode) | Vector store for schema RAG | Apache-2.0 |
| rank-bm25 | Keyword (sparse) retrieval | Apache-2.0 |
| scikit-learn, statsmodels | ML models and forecasting | BSD-3 |
| LangGraph | Agent orchestration | MIT |
| SQLAlchemy | App metadata DB (SQLite by default, PostgreSQL optional) | MIT |
| React, Vite, Tailwind, Recharts | Frontend | MIT |

All are permissive licenses, which is why QueryMind itself can be released under MIT.
