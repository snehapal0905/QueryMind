# ML design

The LLM never predicts anything. It (or the rule-based planner) chooses a workflow; the
algorithms compute; the results carry their metrics and the reason a model was chosen.

## Task detection (`ml/task_detection.py`)
| Question | Task | Target selection |
|---|---|---|
| "Predict whether customers will churn" | classification | column named in the question; else a yes/no flag like `churn`, `fraud`, `default` |
| "What drives unit price?" | regression | numeric target named in the question |
| "Find unusual transactions" | anomaly detection | — |
| "Segment customers" | clustering | — |
| "Predict next 3 months revenue" | forecasting | measure, filters and group read by the SQL rules + date column |

Problem type is then confirmed from the data: a non-numeric or low-cardinality target is
classification, otherwise regression.

## Preprocessing (`ml/preprocessing.py`)
`ColumnTransformer` inside a `Pipeline` (fit on the training split only → no leakage):
numeric → median imputation → standard scaling (for linear models);
categorical (≤ 50 levels) → most-frequent imputation → one-hot (max 20 categories, unknowns ignored).
Identifiers, timestamps and free text are excluded. Large data is sampled to 20,000 rows.

## Supervised learning (`ml/supervised.py`)
| | Candidates | CV metric | Test metrics |
|---|---|---|---|
| Classification | most-frequent baseline, Logistic Regression (balanced), Random Forest (balanced), XGBoost | F1 (binary) / weighted F1 | accuracy, precision, recall, F1, ROC-AUC, confusion matrix |
| Regression | mean baseline, Ridge, Random Forest, XGBoost | RMSE | MAE, RMSE, R² |

80/20 split (stratified for classification) → 5-fold CV on the training part for every model →
the best mean CV score wins → its held-out test metrics are reported → **permutation importance**
on the test split explains it in original column names. The selection reason, including the
baseline's score, is returned to the UI.

## Anomaly detection (`ml/anomaly.py`)
Isolation Forest (200 trees) and Local Outlier Factor (35 neighbours) on scaled numeric columns.
Rows flagged by both are "high confidence". Each anomaly is explained by robust z-scores
`(x − median) / (1.4826 · MAD)` > 2.5. On the synthetic retail data, 24 of the 25 top-ranked
anomalies are the 40 injected outlier orders.

## Clustering (`ml/clustering.py`)
K-Means for k = 2…8; k chosen by silhouette score (on a 3,000-row sample), Davies-Bouldin also
reported. Each cluster is labelled by the features whose mean deviates most from the overall mean
(e.g. "high monthly_charges, low tenure_months"). A 2-D PCA projection is returned for plotting.

## Inputs that give the answer away (`ml/giveaway.py`)
After training, each input is tried alone against the target, and pairs of numbers are tried as sums, differences, products and
ratios. A column that settles the target (a refund filled in after a customer left) or was worked out from it (total ÷ months = monthly
charge) is named, with the model's score without it. The model is still saved: only a person knows what is known on the day of prediction.

## Decision tree (`ml/tree.py`)
One tree of depth 3, written as rules. Rule counts come from all rows, so they can be checked with a filter; the score comes from
20% held-out rows. Giveaway inputs are left out and named.

## Forecasting (`ml/forecasting.py`, `sql/series.py`)
The forecasting words are taken out of the question and the ordinary SQL rules read the rest, so measures, filters and one group work.
Unclear questions are refused. Unfinished first and last periods are found from the dates and left out.

The methods (Naive, average of the last 3, Seasonal naive, Holt-Winters with and without seasons, SARIMA, and the average of them) forecast from
up to 8 earlier points in time. The lowest average error wins, and the result is refitted on all data. How far the tests look ahead does
not depend on the question. The range is the root mean squared error of those tests per step, times 2 to 3 (more when there are few tests), and
widens with distance.

## Experiment tracking
Every run is stored in `ml_experiments` (task, target, model, metrics) and listed in the ML Lab.
