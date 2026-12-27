<div align="center">

<img src="frontend/public/logo.svg" width="72" alt="QueryMind logo" />

# QueryMind AI — Your Autonomous AI Data Scientist

**Upload a dataset · ask in English or Hinglish · get answers backed by real SQL and real ML**

ML + RAG + Agents · FastAPI · LangGraph · Qdrant · DuckDB · scikit-learn · React

</div>

![QueryMind overview](docs/images/overview.jpg)

QueryMind plans the analysis, retrieves the relevant schema (RAG), writes SQL and runs it safely,
trains and compares ML models when needed, and explains the result. **Every number in an answer is
checked against the query or model output before you see it.**

It runs on your computer, **with no API key**. Use it in four ways, all sharing one set of 39 tools:

| | |
|---|---|
| **Web app** | ask anything, dashboards, reports, practice exercises, ML Lab, saved models |
| **MCP server** | use the same tools from Claude Desktop, Claude Code, Cursor, VS Code and other MCP apps |
| **Terminal** | `querymind chat`, or `querymind report data.csv` for a finished report |
| **REST API** | `http://localhost:8000/docs` |

Models come with a check for inputs that give the answer away: if a score is too good to be true, it says which column to doubt and what
the score is without it. Ask "build a decision tree" for rules you can read, or "how accurate is the model" for the score in plain words.

Plots from statistics class work in chat: histogram, boxplot with outliers, scatter with a trend line, correlation matrix and pie, each
with one or two sentences on what it shows. Filters in words ("for fiber customers") apply to plots, outliers, segments and risk lists too.

Statistics homework works by name: t-test, ANOVA, chi-square, normality, regression, confidence interval, z-score and probability, written out
as null hypothesis, numbers and conclusion. "Write the Python code for this" gives the pandas code behind an answer, and "add a column
profit = price * 0.2" makes a copy with the new column.

Forecasts take filters and groups ("forecast revenue for the North region", "orders next week by region"). Each method is first tested on
earlier points in time, and the answer says how far off it usually is. What cannot be read from the question is refused, not guessed.

Files are read as people keep them: title rows above the header, "₹1,20,000", "85%", day-first dates, a total row at the end. Every sheet of an Excel workbook becomes its own dataset.
Every change made while reading is listed on the dataset's page, and the original file is kept.

Choose the model that drives it: a free local one through [Ollama](https://ollama.com) (your data stays on your
computer), Claude, OpenAI or any compatible server, Groq, Gemini, or the built-in rules with no AI model. The built-in rules also follow a conversation: after "revenue by region" you can say "what about 2024", "only Electronics" or "month wise". They answer growth, running total and moving average questions too, and join linked files by themselves ("revenue by category" over orders and products).

## Install

Python 3.11+ and Node 20+ (Node only builds the web pages):

```bash
git clone https://github.com/snehapal0905/QueryMind.git
cd QueryMind
npm --prefix frontend ci && npm --prefix frontend run build
pip install ".[xgboost]"          # extras: xgboost, embeddings, claude, postgres
ollama pull qwen3.5:4b            # optional: a free local model for the agent

querymind serve                   # opens http://localhost:8000
querymind serve --folder ~/data   # also let the agent read files in this folder
querymind chat                    # the agent in the terminal
querymind connect claude-desktop  # add the tools to Claude Desktop (also claude-code, cursor, vscode)
querymind doctor                  # what is installed and what is missing
```

## What the agent can do

Give it a goal in plain words. It works step by step and shows each step:

* **Load** CSV, TSV, JSON, Parquet, Excel (every sheet), SQLite databases, or a public link you approve
* **Query** one dataset or join several, and draw charts
* **Check and clean** data (saved as a new dataset, with a log of changes)
* **Explain** why a number went up or down, naming only causes that beat chance
* **Make** a dashboard with filters, or a report in one file you can send to anyone
* **Test** whether a difference between groups is real or could be chance
* **Train, save and reuse models**; warn when new data no longer looks like the training data
* **Forecast, find anomalies, segment** rows
* **Search documents** (PDF, Word, Markdown, HTML, text), with page numbers
* **Read files** in folders you allow, and **run Python** after you approve the code

Every number in its answer is looked up in the tool results. A number that is not there is sent back for
correction, and flagged in the answer if it remains. This catches invented numbers, not every mistake. Python
code is **not sandboxed**, so read it before you allow it: see [security](docs/security.md).

How it works: [agent, tools and MCP](docs/autopilot.md).

## For students

* **Project pack.** Say *"make a project"* and get one zip: a notebook that runs, a Word report, slides with editable
  charts, likely viva questions with answers from your results, and the data. Parts you should write yourself are marked.
* **Practice.** Exercises in SQL, statistics and machine learning made from your own data. Your query is run and its result
  compared, so any correct query counts. Levels go up as you get things right.
* **Teach mode.** Each answer adds how it was found and a common mistake.
* **Hinglish.** *"Sabse zyada revenue kis region ka hai?"* works without an AI model.

## Host it for others

Set `QUERYMIND_ACCOUNTS=1`: people sign up, see only their own data, and have daily limits by plan. There is no payment
system yet. Read [security](docs/security.md) first, then use the `Dockerfile` or `render.yaml`.

---

## Quick answers

The original fixed pipeline: one question, one dataset, no AI model needed.

| Ask | What happens |
|---|---|
| *Which region has the highest revenue?* | RAG finds `region` + the `revenue` metric → SQL → validated → executed → bar chart + grounded answer |
| *Predict whether customers will churn* | Planner picks classification on `churn` → 4 models cross-validated → best chosen with the reason → feature importance, confusion matrix |
| *Find unusual transactions and explain why* | Isolation Forest + LOF → top rows with the features that make them unusual |
| *Predict next 3 months revenue* | Monthly series → naive / seasonal naive / Holt-Winters / SARIMA back-tested → forecast with a range |
| *Analyze this dataset and give me insights* | SQL breakdown + anomaly scan + forecast in one run |

| SQL question | Anomaly question |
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
* **Schema-aware RAG.** Table, column, business-metric and past question→SQL chunks; hybrid dense + BM25 retrieval fused with Reciprocal Rank Fusion, plus direct links from the question to columns.
* **Safe SQL.** AST validation (read-only, one statement, allow-listed table/columns, no file functions) + DuckDB with external access disabled and a timeout.
* **Bounded agents.** LangGraph with conditional edges; SQL repair at most twice, then an explicit failure.
* **Grounded answers.** The Reviewer rejects any summary containing numbers that are not in the results.

Deep dives: [agent, tools and MCP](docs/autopilot.md) · [architecture](docs/architecture.md) · [RAG design](docs/rag-design.md) · [ML design](docs/ml-design.md) ·
[agents](docs/agents.md) · [database](docs/database.md) · [security](docs/security.md) · [evaluation](docs/evaluation.md) ·
[roadmap](docs/roadmap.md) · [learning resources](docs/learning-resources.md) · [reference projects & licenses](docs/references.md)

## Measured results

From `eval/run_eval.py` on 32 labelled questions and the synthetic sample data (details and failure analysis in [docs/evaluation.md](docs/evaluation.md)):

| | Result |
|---|---|
| Retrieval recall@5, 10-column tables — random / dense / BM25 / **hybrid** | 0.500 / 0.760 / 0.854 / **1.000** |
| Retrieval recall@5, 80-column wide table — random / dense / BM25 / **hybrid** (retail questions, also used to design it) | 0.062 / 0.568 / 0.735 / **1.000** |
| Text-to-SQL execution accuracy (rule-based, no LLM) | **100%** (32/32) |
| Text-to-SQL result accuracy (rule-based, no LLM) | **100%** (32/32)¹ |
| Same parser on 20 unseen questions about real public data | **65%** (13/20) |
| Agent with a local 4B model, 8 harder questions | **7/8**, median 92 s on a laptop CPU |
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
| LLM (optional) | Ollama, Claude (official SDK), OpenAI-compatible servers, Groq, Gemini |
| MCP | official Python SDK, stdio and streamable HTTP |
| SQL | DuckDB + SQLGlot |
| RAG | sentence-transformers all-MiniLM-L6-v2 · Qdrant (local mode) · rank-bm25 · RRF |
| ML | scikit-learn, XGBoost, statsmodels |
| App DB | SQLAlchemy → SQLite (default) / PostgreSQL |
| Reports | ReportLab (PDF), Markdown, CSV |
| Deploy | Docker, docker-compose, nginx |

## Development setup

```bash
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

Open the app → **Datasets** → load `retail_sales.csv` or `customer_churn.csv` → **Quick answers**.
Started this way, the app runs in hosted mode: no file access, no Python, no `/mcp`. Set `QUERYMIND_LOCAL=1` to turn them on.

**Docker:** `docker compose up --build` → http://localhost:8080

**Hosting:** the root `Dockerfile` serves the API and the web app from one port, and `render.yaml` is a
Render blueprint for it. There is no login, so host it with demo data only.

**Tests and evaluation:**

```bash
cd backend
python -m pytest                 # no network or API key needed
python ../eval/run_eval.py       # retrieval + Text-to-SQL metrics → eval/results.json
python ../eval/run_agent_eval.py --model builtin   # agent benchmark; or --model ollama:qwen3.5:4b
```

## API overview

| Endpoint | Purpose |
|---|---|
| `POST /api/datasets/upload` · `POST /api/datasets/samples/{name}` | upload / load sample (profiles + indexes for RAG) |
| `GET /api/datasets/{id}` | profile |
| `POST /api/datasets/{id}/sql` | SQL Explorer (validated, audited) |
| `GET /api/datasets/{id}/knowledge/search?q=&mode=hybrid\|dense\|sparse` | try the retriever |
| `POST /api/datasets/{id}/ml/{predict,anomalies,clusters,forecast}` | ML Lab |
| `POST /api/autopilot/message` | talk to the agent; streams steps, approvals and the answer (NDJSON) |
| `GET /api/models` · `POST /api/models/{id}/{predict,score}` | saved models |
| `/mcp` | MCP over HTTP (local mode) |
| `POST /api/agent/stream` | quick answer; streams each agent step (NDJSON) |
| `GET /api/agent/runs` · `GET /api/agent/runs/{id}` | run history and trace |
| `GET /api/reports/{run_id}.{pdf,md,csv}` | downloadable report |
| `GET /api/agent/graph` | LangGraph diagram (Mermaid) |

Interactive docs at `http://localhost:8000/docs`.

## Project structure

```
backend/app/
  agents/    autopilot (open-ended agent) · planner · analyst · sql_agent (retriever, validator, repair) · ml_agent · insight_agent · reviewer · graph
  rag/       chunking (+ metric layer) · embeddings · vector_store (Qdrant) · retrieval (BM25 + RRF) · ingestion
  sql/       validator (SQLGlot) · generator (LLM + rule-based) · conditions (filters) · executor
  ml/        preprocessing · supervised · anomaly · clustering · forecasting · task_detection
  services/  data_engine (DuckDB) · profiling · datasets · ml_service · agent_service · reports
  database/  SQLAlchemy models (users, projects, datasets, runs, SQL audit, experiments, insights)
  api/       FastAPI routes
  tools/     the 33 typed tools shared by the agent, MCP server and web app
  llm/       one chat interface over Ollama, Claude and OpenAI-compatible servers
  mcp_server.py · cli.py
frontend/src/  pages (Overview, Agent, Datasets, Quick answers, ML Lab, Saved models, Connect apps, Agent Activity, How it works) · components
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
