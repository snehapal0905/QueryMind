<div align="center">

<img src="frontend/public/logo.svg" width="72" alt="QueryMind logo" />

# QueryMind AI — Your Autonomous AI Data Scientist

**Upload a dataset · ask in plain English · get answers backed by real SQL and real ML**

ML + RAG + Agents · FastAPI · LangGraph · Qdrant · DuckDB · scikit-learn · React

</div>

![QueryMind overview](docs/images/overview.jpg)

QueryMind plans the analysis, retrieves the relevant schema (RAG), writes SQL and runs it safely,
trains and compares ML models when needed, and explains the result. **Every number in an answer is
checked against the query or model output before you see it.**

It runs **with no API key** (rule-based planner + SQL parser). Add a Groq or Gemini key and the
LLM takes over planning, SQL writing and narration, with the same safety checks.

---

## What it does

| Ask | What happens |
|---|---|
| *Which region has the highest revenue?* | RAG finds `region` + the `revenue` metric → SQL → validated → executed → bar chart + grounded answer |
| *Predict whether customers will churn* | Planner picks classification on `churn` → 4 models cross-validated → best chosen with the reason → feature importance, confusion matrix |
| *Find unusual transactions and explain why* | Isolation Forest + LOF → top rows with the features that make them unusual |
| *Predict next 3 months revenue* | Monthly series → naive / seasonal naive / Holt-Winters / SARIMA back-tested → forecast with a range |
| *Analyze this dataset and give me insights* | SQL breakdown + anomaly scan + forecast in one run |

| AI Analyst — SQL question | AI Analyst — anomaly question |
|---|---|
| ![SQL answer](docs/images/analyst-sql.jpg) | ![Anomaly answer](docs/images/analyst-anomalies.jpg) |

## How it works

![How it works](docs/images/how-it-works.jpg)

```mermaid
flowchart LR
  Q([Question]) --> P[Planner] --> A[Data Analyst]
  A -->|sql| R[RAG Retriever<br/>Qdrant + BM25 → RRF] --> S[SQL Agent] --> V{Validator<br/>SQLGlot + DuckDB}
  V -->|error, ≤2 retries| F[SQL Repair] --> V
  V --> M[ML Agent<br/>scikit-learn · statsmodels]
  A -->|ML only| M
  M --> I[Insight Agent] --> RV[Reviewer<br/>grounding check] --> OUT([Answer · charts · report])
```

* **LLM plans and explains; code computes.** SQL runs in DuckDB, models in scikit-learn — the LLM never invents a number.
* **Schema-aware RAG.** Table, column, business-metric and past question→SQL chunks; hybrid dense + BM25 retrieval fused with Reciprocal Rank Fusion.
* **Safe SQL.** AST validation (read-only, one statement, allow-listed table/columns, no file functions) + DuckDB with external access disabled and a timeout.
* **Bounded agents.** LangGraph with conditional edges; SQL repair at most twice, then an explicit failure.
* **Grounded answers.** The Reviewer rejects any summary containing numbers that are not in the results.

Deep dives: [architecture](docs/architecture.md) · [RAG design](docs/rag-design.md) · [ML design](docs/ml-design.md) ·
[agents](docs/agents.md) · [database](docs/database.md) · [security](docs/security.md) · [evaluation](docs/evaluation.md) ·
[roadmap](docs/roadmap.md) · [learning resources](docs/learning-resources.md) · [reference projects & licenses](docs/references.md)

## Measured results

From `eval/run_eval.py` on 32 labelled questions and the synthetic sample data (details and failure analysis in [docs/evaluation.md](docs/evaluation.md)):

| | Result |
|---|---|
| Retrieval recall@5, 10-column tables — random / dense / BM25 / **hybrid** | 0.500 / 0.760 / 0.854 / **0.885** |
| Retrieval recall@5, 80-column wide table — random / dense / **BM25** / hybrid | 0.062 / 0.568 / **0.735** / 0.652 |
| Text-to-SQL execution accuracy (rule-based, no LLM) | **100%** (32/32) |
| Text-to-SQL result accuracy (rule-based, no LLM) | **100%** (32/32)¹ |
| Churn classification (held-out) | F1 0.566 · ROC-AUC 0.785 (baseline F1 0.0) |
| Anomaly detection | 24 of the top 25 flagged rows are injected anomalies |
| Revenue forecast, 3-month holdout | seasonal naive MAE 12,003 vs naive 41,125 |

> These are measured on synthetic demo data, not real-world benchmarks.
>
> ¹ Up from 87.5% after fixing four parser misses found by this same question set, so it is
> not a held-out score. See [docs/evaluation.md](docs/evaluation.md).

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | React 19, Vite, Tailwind CSS v4, Recharts, lucide-react |
| Backend | Python, FastAPI (REST + NDJSON streaming) |
| Agents | LangGraph |
| LLM (optional) | Groq (Llama 3.3 70B) or Gemini, over plain HTTPS |
| SQL | DuckDB + SQLGlot |
| RAG | sentence-transformers all-MiniLM-L6-v2 · Qdrant (local mode) · rank-bm25 · RRF |
| ML | scikit-learn, XGBoost, statsmodels |
| App DB | SQLAlchemy → SQLite (default) / PostgreSQL |
| Reports | ReportLab (PDF), Markdown, CSV |
| Deploy | Docker, docker-compose, nginx |

## Quick start

**Requirements:** Python 3.11+, Node 20+.

```bash
git clone https://github.com/snehapal0905/QueryMind.git
cd QueryMind

# 1) Backend
cd backend
python -m venv venv
venv\Scripts\activate            # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
pip install sentence-transformers # optional: better embeddings (otherwise a fast hashing embedder is used)
copy .env.example .env           # optional: add GROQ_API_KEY or GEMINI_API_KEY
uvicorn app.main:app --reload    # http://localhost:8000/docs

# 2) Frontend (new terminal)
cd frontend
npm install
npm run dev                      # http://localhost:5173
```

Open the app → **Datasets** → load `retail_sales.csv` or `customer_churn.csv` → **AI Analyst**.

**Docker:** `docker compose up --build` → http://localhost:8080

**Tests and evaluation:**

```bash
cd backend
python -m pytest                 # 32 tests, no network or API key needed
python ../eval/run_eval.py       # retrieval + Text-to-SQL metrics → eval/results.json
```

## API overview

| Endpoint | Purpose |
|---|---|
| `POST /api/datasets/upload` · `POST /api/datasets/samples/{name}` | upload / load sample (profiles + indexes for RAG) |
| `GET /api/datasets/{id}` | profile |
| `POST /api/datasets/{id}/sql` | SQL Explorer (validated, audited) |
| `GET /api/datasets/{id}/knowledge/search?q=&mode=hybrid\|dense\|sparse` | try the retriever |
| `POST /api/datasets/{id}/ml/{predict,anomalies,clusters,forecast}` | ML Lab |
| `POST /api/agent/stream` | ask a question; streams each agent step (NDJSON) |
| `GET /api/agent/runs` · `GET /api/agent/runs/{id}` | run history and trace |
| `GET /api/reports/{run_id}.{pdf,md,csv}` | downloadable report |
| `GET /api/agent/graph` | LangGraph diagram (Mermaid) |

Interactive docs at `http://localhost:8000/docs`.

## Project structure

```
backend/app/
  agents/    planner · analyst · sql_agent (retriever, validator, repair) · ml_agent · insight_agent · reviewer · graph
  rag/       chunking (+ metric layer) · embeddings · vector_store (Qdrant) · retrieval (BM25 + RRF) · ingestion
  sql/       validator (SQLGlot) · generator (LLM + rule-based) · executor
  ml/        preprocessing · supervised · anomaly · clustering · forecasting · task_detection
  services/  data_engine (DuckDB) · profiling · datasets · ml_service · agent_service · reports
  database/  SQLAlchemy models (users, projects, datasets, runs, SQL audit, experiments, insights)
  api/       FastAPI routes
frontend/src/  pages (Overview, Datasets, AI Analyst, ML Lab, Agent Activity, How it works) · components
eval/          questions.json · run_eval.py · results.json
datasets/      generate_samples.py · sample_data/ (synthetic)
docs/          architecture, RAG, ML, agents, database, security, evaluation, roadmap, resources, references
```

## Reference projects

QueryMind is an independent implementation. Ideas were studied from
[Vanna](https://github.com/vanna-ai/vanna) (MIT, archived), [Wren AI](https://github.com/Canner/WrenAI),
[LangGraph](https://github.com/langchain-ai/langgraph) (MIT — used as a dependency),
[PandasAI](https://github.com/sinaptik-ai/pandas-ai) and [DB-GPT](https://github.com/eosphoros-ai/DB-GPT) (MIT).
No code was copied. See [docs/references.md](docs/references.md) for what was taken from each and their licenses.

## License

[MIT](LICENSE) © 2026 Sneha Pal
