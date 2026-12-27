# Evaluation

All numbers below were produced by code in this repository on **synthetic** sample data
(`datasets/generate_samples.py`, seed 42). Reproduce with:

```bash
cd backend
python ../eval/run_eval.py          # add --llm to also score an LLM generator
python -m pytest                    # 58 tests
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
| Hybrid, RRF only (before) | 0.870 | 0.344 | **0.972** |
| **Hybrid with schema links** | **1.000** | 0.400 | 0.961 |

Dense search finds meaning ("money made" → revenue), BM25 finds exact names (`customer_segment`), and schema links add the
columns a question points at directly. See the wide-table test for why the links were needed.

**Read these numbers against the random row.** Each demo table has only 10 columns, so a
random ranking already puts half of the relevant columns in the top 5. The set is small (one question moves recall by 1-3
points), and the retail questions were used to design the links, so 1.000 here is not a forecast for other data.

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
| Sparse only (BM25) | 0.833 | 0.735 | 0.959 | 0.932 |
| Hybrid, RRF only (before) | 0.879 | 0.652 | 0.959 | 0.774 |
| **Hybrid with schema links** | **1.000** | **1.000** | 0.943 | **0.943** |

| Text-to-SQL (rule-based) | 10 cols | 80 cols |
|---|---|---|
| Execution accuracy | 1.000 | 1.000 |
| Result accuracy | 1.000 (22/22) | 1.000 (22/22) |

What this shows:
* Every retriever is far above random on the wide table (0.06), so retrieval is doing real work.
* **RRF alone was worse than BM25 on the wide table.** Dense embeddings rank look-alike
  columns above the real ones: for *"Average unit price by product category"* dense returns
  `unit_price, unit_cost, list_price, cost_price, ...` and misses `product_category`;
  for *"How many orders per region?"* it prefers `region_manager` and `warehouse_region`.
  RRF weights both lists equally, so these near-duplicates push correct BM25 hits out of the
  top 5. On narrow tables there are no look-alikes, so the problem does not show up.
* The rule-based SQL generator is unaffected: it reads the dataset profile directly, not the
  retrieved chunks, and the distractors did not change any answer. Retrieval quality matters
  most for the LLM generator, whose prompt is built from the retrieved chunks.

**The fix: schema links** (`schema_links` in `app/rag/retrieval.py`). A column goes first when its whole name is said
("region", so not `region_manager`), one of its values is said ("Electronics"), it is the date column and the question is about
time, or the formula of the metric asked for uses it. Weighting BM25 above dense was tried first and did not help (0.629).

The retail questions guided this design. The check is 10 churn questions on a churn table widened the same way, which were not
used: recall@5 is 0.550 dense, 1.000 BM25, **0.600 with RRF only and 1.000 with links**. BM25 alone already gets those right,
so they show that the links repair the fusion, not that they beat BM25 everywhere. A cross-encoder was not needed for this test.

## Text-to-SQL (rule-based generator, no LLM)

| Metric | Value |
|---|---|
| Execution accuracy (passes validator and runs) | **1.000** (32/32) |
| Result accuracy (same top answer and rows as gold) | **1.000** (32/32) |
| Average latency incl. retrieval | ~0.4 s / question |

Result accuracy was 0.875 (28/32) before four parser fixes. The misses and what fixed them:
* *Revenue by region and customer segment* — dimensions came out in table order, not the
  question's order. Dimensions are now sorted by where the question mentions them.
* *Average tenure months by churn* — a mentioned yes/no flag was never used for grouping.
  It is now excluded only when the query measures that flag's rate.
* *Churn rate for senior citizens vs others* — the rate was taken of `senior_citizen` (first flag
  in table order). The flag named just before "rate" is now the measure.
* *Which customers are most likely to leave, by contract?* — "leave" was not linked to `churn`.
  A small synonym list (leave, quit, cancel, attrition) now maps to churn columns.

**Caveat:** these fixes were made after seeing the failing questions, so 32/32 is a score on
questions the parser was tuned against, not on unseen ones. Each fix is general (it changes a
rule, not a single question) and has a regression test in `backend/tests/test_text_to_sql.py`,
but a fresh held-out question set is needed for an unbiased number. The LLM generator
(`--llm`) remains the path for phrasings the rules do not cover; the rule-based parser is the
safe fallback and repair path.

### Filters and rankings (not covered by the 32 questions)
The 32 questions contain no year, date-range or numeric filters, so 100% there hid real gaps:
"revenue in 2024" returned the all-time total, and "tenure over 12 months" was ignored.
`app/sql/conditions.py` now handles these, and `backend/tests/test_question_filters.py` compares 16
such questions with gold SQL. When part of a question cannot be applied, the answer shows a note.
As above, these tests were written alongside the fixes, so they are regression tests, not a held-out score.

## Questions the parser had never seen

The 32 questions above were used while fixing the parser. Two new sets were written with their gold SQL
before the parser was run on them. The first score is the honest one; fixes made afterwards turn a set into a
regression test.

| Set | First score | Command |
|---|---|---|
| 20 new questions on the sample data | **9/20 (45%)** | `run_agent_eval.py --questions agent_questions_heldout.json` |
| 20 questions on real public data (titanic, tips, mpg), after fixing the first set | **13/20 (65%)**, one of them right by luck | `... --questions agent_questions_real.json --data FOLDER` |

So expect the built-in rules to answer roughly half to two thirds of everyday questions. Use an AI model for the rest.
General causes fixed: rates rounded to two decimals, `tenure` not matched to `tenure_months`, "customers who
churned" not read as a filter, shares with a condition, "age" found inside "average", and true/false columns that
never matched because of upper case.

## Everyday wording, Hinglish and typos

`eval/make_accuracy_set.py` holds 140 questions with gold SQL, each written before the parser was run on it: 30 **dev**,
40 **dev2** and 40 **dev3** questions used to find problems, and 30 **locked** ones used only for scoring. They cover English, Hinglish,
typos, and questions the data cannot answer (a good reply says so), on the two samples and a small student-marks file.
Scoring is stricter than above: for "which ...", the right value must be the first one named, and a spelling note alone
does not count as a warning.

| Built-in mode | Right | Wrong, with a warning | Wrong, no warning |
|---|---|---|---|
| Dev, now | 29/30 | 1 | 0 |
| Dev2, before the second round | 23/40 | 9 | 8 |
| Dev2, now | 39/40 | 1 | 0 |
| Dev3 (chatty wording), before the third round | 27/40 | 13 | 0 |
| Dev3, now | 40/40 | 0 | 0 |
| **Locked, before the first round** | **12/30** | 5 | 13 |
| **Locked, after the first round** | **18/30** | 6 | 6 |
| **Locked, after the second round** | **19/30** | 8 | 3 |
| **Locked, now** | **25/30** | 3 | 2 |

Quote the locked row. The dev rows were tuned against. The same author wrote all sets, so real users will probably score
lower than 83%, and 30 questions is a small sample. The locked failures were not read; if they ever are, write a new set.
The very first locked row was scored before spelling notes stopped counting as warnings. Three dev2 entries were corrected
after the first run: a wrong label in one gold query, a question whose answer was a three-way tie, and negative numbers in the scorer.

Warnings have a cost, so the scorer also counts right answers that carry one (`cautious`). Locked: 6 of 19 before the third
round, 4 of 22 now. Dev3: 12 of 27 before, 1 of 40 now. One dev3 gold query was corrected after the first run (a date format).

First round (`app/sql/phrasing.py`): spelling is corrected towards words in the data and reported; everyday words map to
the data's own values ("women", "left us"); words nothing accounts for are named in a note; each answer shows how the
question was read; and a value such as UPI now counts more than a word like "total" when choosing the dataset.

Second round (`app/sql/special.py`): second and third places, the biggest single order, items per order, weekends and days of the
week, conditions on a customer's total ("ordered more than 10 times"), and "how much more in 2024 than in 2023". A last check
compares the question with the finished SQL: if it asked for an average, a ranking or "not" and the SQL has none, the answer
says so. When two datasets fit equally well and neither is open, the answer names the other one.

Third round: ordinary conversation ("roughly", "folks", "in terms of") is no longer reported as missing data, while words that
could name data ("profit", "late", "online") still are. "Number of orders placed by customers" counts orders, not customers.

Two-step questions ("in the region with the highest revenue, which category sells most", "average discount in our worst region",
also in Hinglish) are now answered: the first group is found in a subquery and the rest runs inside it. If one of the steps is not
understood, the answer says so. The locked score did not change.

Growth ("month over month revenue growth", "which region grew the most in 2024"), running totals and moving averages are answered
too (`app/sql/trends.py`), checked against values worked out by hand in `tests/test_trends.py`. A missing month is not skipped over,
and a first or last period that the data covers only in part is pointed out.

A further set of 21 questions was written with gold SQL before the code (`tests/test_grouped.py`): two groupings, the best few in each
group, standard deviation, percentiles, correlation, repeat customers. All 21 failed at first, many with no warning: "revenue by region
and category" left out the category, and "revenue from March to May 2024" gave May only. All pass now. They were used for tuning,
so they do not measure accuracy; the locked score is the one to quote.

Trying the suggested next questions turned up more silent faults, now fixed with gold tests: "orders above 5000" ignored the 5000, and
"what percentage of orders in West are paid by UPI" gave a count. That took the locked score from 22 to 23.

Student and staff tables (`tests/test_other_tables.py`, 25 questions with gold SQL): "how many employees left" returned everyone,
"second highest salary" the highest, "students by semester" added up semester numbers, and "managers in IT" ignored IT, all with no
warning. Fixing these took the locked score from 23 to 25.

Questions over several linked files (`app/sql/joined.py`, `tests/test_joined.py`, 12 questions with gold SQL) are answered without a
model too. Lookup tables are attached only on a unique key, so totals cannot be inflated; an average over customers counts each
customer once, not once per order; rows without a match are counted and named. The accuracy sets have no such questions, so
their scores did not change.

The scorer became stricter here. One dev2 answer had been marked right although the query had only kept the rows with the right value
and counted them; that no longer counts, and the question is now answered properly. The locked totals are the same under both scorers.

```bash
python eval/run_accuracy.py --set dev2     # lists the failures; also --set dev
python eval/run_accuracy.py --set locked   # totals only
```

## Agent with local models

8 questions, most of them beyond the parser (`eval/run_agent_eval.py`), on a 12-thread laptop CPU without a GPU:

| Model | Correct | Wrong and flagged | Wrong without a flag | Median time |
|---|---|---|---|---|
| Built-in rules (before the fixes above) | 6/8 | 0 | 2 | 0.3 s |
| qwen3.5:2b | 5/8 | 1 | 2 | 64 s |
| qwen3.5:4b | **7/8** | 0 | 1 | 92 s |

Each model ran once on a small set, so treat differences of one question as noise. The agent was improved while
looking at these questions. In the flagged case the 2B model claimed West makes 99.9% of revenue (correct: 33.5%).
The 4B model claimed 100% for the same question and was **not** flagged: the check finds numbers that no result
contains, not wrong queries. Both runs came before the parser learned shares; replayed once afterwards, the 4B
model answered 33.5%. The table was not rerun.

## ML (held-out test data)

| Workflow | Dataset / target | Result |
|---|---|---|
| Classification | churn (`churn`) | Logistic Regression chosen by 5-fold CV F1 (0.578 vs 0.0 baseline). Test: F1 0.566, recall 0.728, ROC-AUC 0.785. Top drivers: tenure_months, contract, monthly_charges |
| Regression | retail (`unit_price`) | XGBoost: R² 0.885, MAE 23.8, RMSE 45.7. Top driver: product_category |
| Anomaly detection | retail | 24 of the 25 highest-scoring rows are among the 40 injected anomalies |
| Forecasting | retail monthly revenue, 3 months ahead, 8 tests on the past | Seasonal naive MAE 14,451 (6.8%) vs naive 23,399 and Holt-Winters 21,418 |
| Clustering | churn (tenure, charges, tickets) | k = 6 chosen by silhouette 0.286 |

Logistic regression winning on churn is expected: the synthetic churn label was generated from a
logistic model, and the comparison correctly detects that.

## Real public data
`python eval/run_real.py` uses datasets that ship with scikit-learn and statsmodels, so nothing is downloaded.

Forecasts: from 8 points in each series the app sees only the past, and its forecast is compared with what came next.
"Naive" repeats the last value.

| Series | Ahead | MAE | Naive MAE | Against naive | Inside the range |
|---|---|---|---|---|---|
| CO2 at Mauna Loa | 6 months | 0.305 | 2.852 | +89% | 96% |
| Sea temperature (El Nino) | 6 months | 0.948 | 2.369 | +60% | 75% |
| US consumption | 4 quarters | 60.171 | 109.938 | +45% | 84% |
| US unemployment | 4 quarters | 0.76 | 0.725 | -5% | 81% |
| US inflation | 4 quarters | 2.523 | 2.473 | -2% | 91% |

The app is much better where there is a season or a trend. On unemployment and inflation it is slightly worse than
repeating the last value. Over all 192 forecast values, 85% fell inside the likely range, so read it as "usually",
not as a guarantee.

Models: the score on held-out rows. These sets are small and well known, so they show that the pipeline works, not that it is special.

| Data | Rows | Chosen model | Score | Baseline |
|---|---|---|---|---|
| Breast cancer | 569 | Logistic Regression | accuracy 0.974 | 0.632 |
| Wine | 178 | Random Forest | accuracy 1 | 0.389 |
| Iris | 150 | Logistic Regression | accuracy 0.933 | 0.333 |
| Diabetes progression | 442 | Linear Regression (Ridge) | mae 42.8 | 64 |

The check for inputs that give the answer away raised no false alarm on these four.

## Agent evaluation
Tracked per run in `agent_runs` and shown on *Agent Activity*: completion rate, steps per run,
duration, SQL attempts/repairs, grounding result. `tests/test_agents.py` asserts the routing
(pure SQL questions skip ML; ML questions skip SQL) and that answers pass the grounding check.

> Do not copy these numbers into a résumé as "real-world accuracy": they are measured on synthetic
> demo data. Re-run the harness on a real Kaggle dataset and report those results.
