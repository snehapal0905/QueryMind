# Evaluation

All numbers below were produced by code in this repository on **synthetic** sample data
(`datasets/generate_samples.py`, seed 42). Reproduce with:

```bash
cd backend
python ../eval/run_eval.py          # add --llm to also score an LLM generator
python -m pytest                    # 28 tests
```

## Test set
`eval/questions.json` — 32 natural-language questions (22 retail, 10 churn), each with a
hand-written gold SQL query and the columns a correct answer needs.

## Retrieval (column chunks, k = 5)

| Retriever | Recall@5 | Precision@5 | MRR |
|---|---|---|---|
| Dense only (all-MiniLM-L6-v2) | 0.760 | 0.306 | 0.915 |
| Sparse only (BM25) | 0.854 | **0.402** | **0.972** |
| **Hybrid (RRF)** | **0.885** | 0.350 | **0.972** |

Hybrid gives the best recall: dense search finds meaning ("money made" → revenue), BM25 finds
exact names (`customer_segment`), and RRF keeps both. BM25 is more precise here because
schema questions often repeat column names literally.

## Text-to-SQL (rule-based generator, no LLM)

| Metric | Value |
|---|---|
| Execution accuracy (passes validator and runs) | **1.000** (32/32) |
| Result accuracy (same top answer and rows as gold) | **0.875** (28/32) |
| Average latency incl. retrieval | ~0.4 s / question |

Failure analysis (the 4 misses):
* *Revenue by region and customer segment* — two grouping dimensions; output order differs from gold.
* *Average tenure months by churn* — grouping **by** the yes/no flag is read as a churn-rate question.
* *Churn rate for senior citizens vs others* — 0/1 column not recognised as the grouping dimension.
* *Which customers are most likely to leave, by contract?* — phrasing not mapped to a rate.

These are exactly the cases where an LLM generator (run with `--llm`) is expected to help; the
rule-based parser remains the safe fallback and repair path.

## ML (held-out test data)

| Workflow | Dataset / target | Result |
|---|---|---|
| Classification | churn (`churn`) | Logistic Regression chosen by 5-fold CV F1 (0.578 vs 0.0 baseline). Test: F1 0.566, recall 0.728, ROC-AUC 0.785. Top drivers: tenure_months, contract, monthly_charges |
| Regression | retail (`unit_price`) | XGBoost: R² 0.885, MAE 23.8, RMSE 45.7. Top driver: product_category |
| Anomaly detection | retail | 24 of the 25 highest-scoring rows are among the 40 injected anomalies |
| Forecasting | retail monthly revenue, 3-month holdout | Seasonal naive MAE 12,003 vs naive 41,125 and Holt-Winters 38,814 |
| Clustering | churn (tenure, charges, tickets) | k = 6 chosen by silhouette 0.286 |

Logistic regression winning on churn is expected: the synthetic churn label was generated from a
logistic model, and the comparison correctly detects that.

## Agent evaluation
Tracked per run in `agent_runs` and shown on *Agent Activity*: completion rate, steps per run,
duration, SQL attempts/repairs, grounding result. `tests/test_agents.py` asserts the routing
(pure SQL questions skip ML; ML questions skip SQL) and that answers pass the grounding check.

> Do not copy these numbers into a résumé as "real-world accuracy": they are measured on synthetic
> demo data. Re-run the harness on a real Kaggle dataset and report those results.
