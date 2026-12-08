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
| Random column ranking (exact expectation) | 0.500 | 0.200 | 0.422 |
| Dense only (all-MiniLM-L6-v2) | 0.760 | 0.306 | 0.915 |
| Sparse only (BM25) | 0.854 | **0.402** | **0.972** |
| **Hybrid (RRF)** | **0.885** | 0.350 | **0.972** |

Hybrid gives the best recall: dense search finds meaning ("money made" → revenue), BM25 finds
exact names (`customer_segment`), and RRF keeps both. BM25 is more precise here because
schema questions often repeat column names literally.

**Read these numbers against the random row.** Each demo table has only 10 columns, so a
random ranking already puts half of the relevant columns in the top 5. Hybrid retrieval
closes about 77% of the gap between random (0.50) and perfect (1.0). The 32-question set is
small: one question moves recall by 1-3 points, so the hybrid-vs-BM25 gap (0.885 vs 0.854)
is about one or two questions and is not statistically meaningful on its own.

## Wide-table test (80 columns)

Real tables are much wider than 10 columns. `eval/wide_table.py` copies `retail_sales` and
appends 70 seeded distractor columns: 22 "hard" ones that share words with real columns or
questions (`warehouse_region`, `list_price`, `unit_cost`, `revenue_target`, `monthly_budget`,
`order_channel`, ...) and 48 ordinary e-commerce/operations columns. The 10 original columns
are unchanged, so the gold SQL gives the same answers. The 22 retail questions are scored on both.

| Retriever | Recall@5, 10 cols | Recall@5, 80 cols | MRR, 10 cols | MRR, 80 cols |
|---|---|---|---|---|
| Random (exact expectation) | 0.500 | 0.062 | 0.426 | 0.085 |
| Dense only | 0.833 | 0.568 | 0.960 | 0.612 |
| Sparse only (BM25) | 0.833 | **0.735** | 0.959 | **0.932** |
| Hybrid (RRF) | **0.879** | 0.652 | 0.959 | 0.774 |

| Text-to-SQL (rule-based) | 10 cols | 80 cols |
|---|---|---|
| Execution accuracy | 1.000 | 1.000 |
| Result accuracy | 0.955 (21/22) | 0.955 (21/22) |

What this shows:
* Every retriever is far above random on the wide table (0.06), so retrieval is doing real work.
* **Hybrid is worse than BM25 alone on the wide table.** Dense embeddings rank look-alike
  columns above the real ones: for *"Average unit price by product category"* dense returns
  `unit_price, unit_cost, list_price, cost_price, ...` and misses `product_category`;
  for *"How many orders per region?"* it prefers `region_manager` and `warehouse_region`.
  RRF weights both lists equally, so these near-duplicates push correct BM25 hits out of the
  top 5. On narrow tables there are no look-alikes, so the problem does not show up.
* The rule-based SQL generator is unaffected: it reads the dataset profile directly, not the
  retrieved chunks, and the distractors did not change any answer. Retrieval quality matters
  most for the LLM generator, whose prompt is built from the retrieved chunks.

Possible fixes, not yet implemented: weight BM25 above dense in the fusion, retrieve more
candidates before cutting to the top 5, or add a cross-encoder re-ranker.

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
