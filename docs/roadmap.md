# 4-week roadmap and status

| Week | Goal | Delivered in this repo |
|---|---|---|
| **1 — Data foundation** | upload, profile, query | ✅ CSV/Excel/Parquet upload + validation · profiling · DuckDB engine · SQL Explorer · metadata DB |
| **2 — RAG + Text-to-SQL** | ask in plain English | ✅ chunking + metric layer · embeddings · Qdrant · BM25 · RRF hybrid search · grounded SQL generation · SQLGlot validation |
| **3 — ML + agents** | autonomous analysis | ✅ LangGraph (8 nodes, repair loop) · regression/classification comparison · Isolation Forest + LOF · K-Means · forecasting · Insight + Reviewer |
| **4 — Product** | interview-ready | ✅ React dashboard · charts · run history · PDF/MD/CSV reports · evaluation harness · tests · Docker · docs |

## Day-by-day (as planned)

| Day | Task | Status |
|---|---|---|
| 1 | Study reference projects (Vanna, WrenAI, LangGraph, PandasAI, DB-GPT) | ✅ `docs/references.md` |
| 2 | GitHub, React, FastAPI, DB | ✅ |
| 3 | Upload + validation | ✅ |
| 4 | Pandas + DuckDB | ✅ |
| 5 | Profiling | ✅ |
| 6 | Schema metadata | ✅ |
| 7 | Initial dashboard | ✅ |
| 8–9 | Embeddings, Qdrant | ✅ |
| 10 | Schema + metric definitions | ✅ |
| 11–12 | Semantic + hybrid retrieval | ✅ |
| 13–14 | SQL generation, validation, execution | ✅ |
| 15–17 | LangGraph, Planner, Analyst, SQL agent | ✅ |
| 18 | Regression + classification | ✅ |
| 19 | Isolation Forest + K-Means | ✅ |
| 20 | Forecasting + model comparison | ✅ |
| 21 | Insight agent + Reviewer | ✅ |
| 22–23 | Dashboard + interactive charts | ✅ |
| 24 | Conversation + execution history | ✅ |
| 25 | Report export | ✅ |
| 26 | Evaluate SQL, RAG, ML | ✅ `docs/evaluation.md` |
| 27 | Deploy | ⏳ `Dockerfile` and `docker-compose.yml` built and tested (sign-up, questions, restart, PostgreSQL, 512 MB), and CI repeats it; the Render deploy is still to do |
| 28 | README, demo video | ⏳ README done; record the demo video |

## Next ideas
* Connect a key and publish `--llm` evaluation numbers next to the rule-based ones.
* Run the harness on Kaggle Telco Churn / Credit Card Fraud. (Real data that ships with scikit-learn and statsmodels is done: `eval/run_real.py`.)
* Payments for the student and pro plans.
* A small embedding fine-tune. (Cross-encoder re-ranking was replaced by schema links, which fixed the wide-table test.)
