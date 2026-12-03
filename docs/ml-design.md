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
| "Predict next 3 months revenue" | forecasting | measure from the metric layer + date column |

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

## Forecasting (`ml/forecasting.py`)
Aggregate to month (or week/quarter) → hold out the last *h* periods (time-based, never shuffled) →
compare Naive, Seasonal naive, Holt-Winters and SARIMA(1,1,1)(0,1,1,s) (seasonal models only with ≥ 2
full seasons) → lowest holdout MAE wins → refit on all data → forecast with a ±1.96·RMSE band.

## Experiment tracking
Every run is stored in `ml_experiments` (task, target, model, metrics) and listed in the ML Lab.
