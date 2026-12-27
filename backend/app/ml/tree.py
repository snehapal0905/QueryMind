"""One small decision tree, written as rules a person can read and check against the data."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from app.ml import giveaway
from app.ml.preprocessing import sample, usable_features
from app.ml.supervised import detect_problem

MAX_VALUES = 20


def _grid(X: pd.DataFrame, numeric: list[str], categorical: list[str]) -> tuple[pd.DataFrame, list[tuple]]:
    """Numbers as they are, one yes/no column per category. The second result says what each column means."""
    cols, meaning = [], []
    for c in numeric:
        v = pd.to_numeric(X[c], errors="coerce").astype(float)
        cols.append(v.fillna(v.median()))
        meaning.append((c, None, bool((v.dropna() % 1 == 0).all())))
    for c in categorical:
        text = X[c].astype(object).where(X[c].notna(), "(empty)").astype(str)
        values = list(text.value_counts().index[:MAX_VALUES])
        for v in values[:1] if text.nunique() == 2 else values:
            cols.append((text == v).astype(float))
            meaning.append((c, v, values[1] if text.nunique() == 2 else None))
    return pd.concat(cols, axis=1, keys=range(len(cols))), meaning


def _words(path: list[tuple], meaning: list[tuple]) -> list[str]:
    """The conditions of one path. Several limits on one number become one range."""
    low, high, out = {}, {}, {}
    for i, cut, right in path:
        name, value, extra = meaning[i]
        if value is None:
            (low if right else high)[i] = cut  # deeper limits are always tighter
            out.setdefault(i, None)
        elif right:
            out = {k: v for k, v in out.items() if meaning[k][0] != name}  # "is A" says more than "is not B"
            out[i] = f"{name} is {value}"
        else:
            out[i] = f"{name} is {extra}" if extra else f"{name} is not {value}"
    for i in [i for i, v in out.items() if v is None]:
        name, _, whole = meaning[i]
        up = lambda v: f"{int(np.floor(v)) + 1:,}" if whole else f"{v:,.5g}"  # noqa: E731
        down = lambda v: f"{int(np.floor(v)):,}" if whole else f"{v:,.5g}"  # noqa: E731
        above = "at least" if whole else "above"
        if i in low and i in high:
            out[i] = f"{name} is {above} {up(low[i])} and at most {down(high[i])}"
        else:
            out[i] = f"{name} is {above} {up(low[i])}" if i in low else f"{name} is at most {down(high[i])}"
    return list(out.values())


def grow(df: pd.DataFrame, profile: dict, target: str, depth: int = 3) -> dict:
    df = sample(df.dropna(subset=[target]))
    numeric, categorical = usable_features(profile, exclude={target})
    if len(df) < 40 or not numeric and not categorical:
        raise ValueError("A tree needs at least 40 rows and one input column.")
    y = df[target]
    problem = detect_problem(y)
    if problem == "classification" and not 2 <= y.nunique() <= 20:
        raise ValueError(f"{target} has {y.nunique()} different values. A tree needs 2 to 20 of them, or a number.")
    left_out = giveaway.find(df[numeric + categorical], y, numeric, categorical, problem)
    if left_out and set(left_out["columns"]) < set(numeric + categorical):
        numeric, categorical = ([c for c in cs if c not in left_out["columns"]] for cs in (numeric, categorical))
    else:
        left_out = None
    X, meaning = _grid(df, numeric, categorical)
    leaf = max(10, len(df) // 100)
    if problem == "classification":
        y = y.astype(str)
        rare = y.value_counts().min() < 2
        fit, test, y_fit, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=None if rare else y)
        model = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=42).fit(fit.to_numpy(), y_fit)
        usual = y_fit.mode()[0]
        score = {"accuracy": round(accuracy_score(y_test, model.predict(test.to_numpy())), 4),
                 "always_the_usual_answer": round(float((y_test == usual).mean()), 4), "usual_answer": usual}
        yes = None
        if y.nunique() == 2:
            yes = next((v for v in y.unique() if v.lower() in {"yes", "true", "1"}), sorted(y.unique())[-1])
            if y_test.nunique() == 2:
                at = list(model.classes_).index(yes)
                score["roc_auc"] = round(float(roc_auc_score(y_test == yes, model.predict_proba(test.to_numpy())[:, at])), 4)
    else:
        y = y.astype(float)
        fit, test, y_fit, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=42).fit(fit.to_numpy(), y_fit)
        guess = model.predict(test.to_numpy())
        score = {"mae": round(float(mean_absolute_error(y_test, guess)), 4), "r2": round(float(r2_score(y_test, guess)), 4),
                 "mae_of_the_average": round(float((y_test - y_fit.mean()).abs().mean()), 4)}
        yes = None

    t = model.tree_
    ends = pd.Series(model.apply(X.to_numpy()), index=y.index)
    rules = []

    def walk(node: int, path: list[tuple]) -> None:
        if t.children_left[node] != -1:
            walk(t.children_left[node], [*path, (int(t.feature[node]), float(t.threshold[node]), False)])
            walk(t.children_right[node], [*path, (int(t.feature[node]), float(t.threshold[node]), True)])
            return
        part = y[ends == node]  # counted on all rows, so anyone can check a rule with a filter
        rule = {"when": _words(path, meaning), "rows": len(part)}
        if problem == "regression":
            rule["value"] = round(float(part.mean()), 4)
        else:
            value = yes or part.mode()[0]
            rule |= {"value": value, "share": round(float((part == value).mean()), 4)}
        rules.append(rule)
    walk(0, [])
    rules.sort(key=lambda r: -(r["value"] if problem == "regression" else r["share"]))
    return {"target": target, "task": problem, "positive_class": yes, "rules": rules, "score": score, "rows_used": len(df),
            "test_rows": len(y_test), "left_out": left_out,
            "average": round(float(y.mean()), 4) if problem == "regression" else round(float((y == yes).mean()), 4) if yes else None}
