"""Find inputs that give the answer away, the usual reason for a score that is too good.

Two kinds: one column that settles the target by itself (a refund that is only filled in after a customer left),
and a column that was worked out from the target (total = monthly x months, so total / months is the answer).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

MAX_ROWS = 5_000
MAX_NUMERIC = 15
CLOSE = 0.1  # "almost exactly": the typical miss is below 10%


def _alone(x: pd.Series, y: np.ndarray, numeric: bool) -> float:
    """How well one column settles the classes, from 0.5 (or less) to 1. An empty cell counts as a value."""
    if numeric:
        values = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
        grid = np.column_stack([np.nan_to_num(values, nan=0.0), np.isnan(values)])
    else:
        grid = pd.get_dummies(x.astype(object).where(x.notna(), "(empty)").astype(str)).to_numpy(dtype=float)
    model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, class_weight="balanced", random_state=0)
    return float(cross_val_score(model, grid, y, cv=3, scoring="balanced_accuracy").mean())


def _miss(guess: pd.Series, y: pd.Series) -> float:
    ok = guess.notna() & np.isfinite(guess) & (y.abs() > 1e-9)
    if ok.sum() < max(30, 0.5 * len(y)):
        return 1.0
    return float(((guess[ok] - y[ok]).abs() / y[ok].abs()).median())


def _formula(X: pd.DataFrame, y: pd.Series, numeric: list[str], target: str) -> dict | None:
    cols = {c: pd.to_numeric(X[c], errors="coerce").astype(float) for c in numeric[:MAX_NUMERIC]}
    # What a constant or one column already achieves: a formula has to do much better than that.
    simple = min([_miss(pd.Series(y.median(), index=y.index), y), *(_miss(v, y) for v in cols.values())])
    best = None
    for a, b in combinations(cols, 2):
        x, z = cols[a], cols[b]
        nx, nz = x.where(x != 0), z.where(z != 0)
        for guess, drop, words in ((x / nz, [a], f"{a} divided by {b}"), (z / nx, [b], f"{b} divided by {a}"),
                                   (x - z, [a], f"{a} minus {b}"), (z - x, [b], f"{b} minus {a}"),
                                   (x * z, [a, b], f"{a} times {b}"), (x + z, [a, b], f"{a} plus {b}")):
            miss = _miss(guess, y)
            if miss < CLOSE and miss < 0.25 * simple and (best is None or miss < best[0]):
                best = (miss, drop, words)
    return best and {"columns": best[1], "why": f"{best[2]} gives {'exactly' if best[0] < 1e-6 else 'almost exactly'} {target}"}


def find(X: pd.DataFrame, y: pd.Series, numeric: list[str], categorical: list[str], problem: str) -> dict | None:
    """{"columns": inputs to leave out, "why": plain words}, or None when nothing stands out."""
    if len(X) > MAX_ROWS:
        X = X.sample(MAX_ROWS, random_state=0)
        y = y.loc[X.index]
    target = str(y.name)
    if problem == "classification":
        classes = y.astype(str)
        if classes.value_counts().min() < 10:
            return None  # too few to tell a giveaway from luck
        codes = pd.factorize(classes)[0]
        same = [c for c in numeric + categorical if _alone(X[c], codes, c in numeric) >= 0.98]
        return {"columns": same, "why": f"{' and '.join(same[:3])} alone almost settle{'s' * (len(same) == 1)} {target}"} if same else None
    y = y.astype(float)
    same = [c for c in numeric if abs(pd.to_numeric(X[c], errors="coerce").corr(y)) >= 0.995]
    if same:
        return {"columns": same, "why": f"{' and '.join(same[:3])} move{'s' * (len(same) == 1)} in step with {target}, almost without exception"}
    return _formula(X, y, numeric, target)
