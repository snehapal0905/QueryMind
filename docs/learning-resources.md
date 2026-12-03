# Learning resources — study alongside the code

Read each resource when you reach the matching part of the code.

| Stage | Resource | Read it with |
|---|---|---|
| LLM + RAG basics | [Hugging Face LLM / NLP course](https://huggingface.co/learn) — tokenization, embeddings, transformers | `rag/embeddings.py` |
| Advanced RAG | [DeepLearning.AI short courses](https://www.deeplearning.ai/short-courses/) — *Building and Evaluating Advanced RAG* | `rag/retrieval.py`, `eval/run_eval.py` |
| Hybrid search | [Qdrant documentation](https://qdrant.tech/documentation/) — hybrid queries, RRF | `rag/vector_store.py` |
| Agents | [LangChain Academy — Intro to LangGraph](https://academy.langchain.com/) — state, nodes, conditional edges | `agents/graph.py` |
| Agent roles | [CrewAI docs](https://docs.crewai.com/) — roles, tools, delegation (for comparison) | `agents/*` |
| ML | [scikit-learn tutorials + user guide](https://scikit-learn.org/stable/user_guide.html) — Pipelines, ColumnTransformer, cross-validation, permutation importance | `ml/preprocessing.py`, `ml/supervised.py` |
| Practice | [Kaggle Learn](https://www.kaggle.com/learn) — Pandas, Intro/Intermediate ML, Feature Engineering | `services/profiling.py` |
| Forecasting | [Forecasting: Principles and Practice](https://otexts.com/fpp3/) — naive, seasonal naive, ETS, ARIMA, time-based evaluation | `ml/forecasting.py` |
| SQL engine | [DuckDB docs](https://duckdb.org/docs/) — querying CSV/Parquet, **securing DuckDB** | `services/data_engine.py` |
| SQL parsing | [SQLGlot](https://github.com/tobymao/sqlglot) — AST, expressions, dialects | `sql/validator.py` |

## Datasets for real-world demos
* Retail sales — any Kaggle retail/superstore dataset (SQL, forecasting, segmentation)
* [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (classification)
* [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (anomalies, imbalanced classification)
* [House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) (regression)

Check each dataset's license on Kaggle before committing it to a public repo; the repo ships only
synthetic data for that reason.

## Interview talking points
1. Why the LLM never computes numbers (separation of reasoning and computation).
2. Why hybrid retrieval — and the measured recall difference.
3. How SQL is made safe (AST validation + DuckDB lockdown), not just "the prompt says read-only".
4. How a model is selected (CV on train, test on holdout, baseline comparison, permutation importance).
5. How the agent loop is bounded and how answers are grounded (Reviewer).
