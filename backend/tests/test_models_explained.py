"""Scores that are too good, readable trees, and plain answers to questions about a model."""
import numpy as np
import pandas as pd
import pytest

from app.ml import giveaway, tree
from app.ml.supervised import train_and_compare
from app.services.profiling import profile_dataframe


@pytest.fixture(scope="module")
def bills():
    r = np.random.default_rng(0)
    n = 900
    months = r.integers(1, 60, n)
    monthly = r.uniform(20, 120, n)
    left = r.random(n) < np.where(months < 12, 0.75, 0.1)
    return pd.DataFrame({"months": months, "monthly": monthly, "total": months * monthly * r.normal(1, 0.02, n),
                         "plan": r.choice(["Basic", "Plus", "Max"], n), "churn": np.where(left, "Yes", "No"),
                         "refund": np.where(left, r.uniform(1, 9, n), np.nan)})


def look(df, target, problem):
    from app.ml.preprocessing import usable_features
    num, cat = usable_features(profile_dataframe(df), exclude={target})
    return giveaway.find(df[num + cat], df[target], num, cat, problem)


def test_a_column_worked_out_from_the_answer(bills):
    g = look(bills[["months", "monthly", "total", "plan"]], "monthly", "regression")
    assert g["columns"] == ["total"] and "total divided by months" in g["why"]


def test_a_column_filled_in_afterwards(bills):
    assert look(bills, "churn", "classification")["columns"] == ["refund"]


def test_an_honest_strong_input_is_not_accused(bills):
    assert look(bills.drop(columns="refund"), "churn", "classification") is None
    r = np.random.default_rng(1)
    x = r.normal(50, 10, 500)
    assert look(pd.DataFrame({"hours": x, "age": r.normal(20, 2, 500), "marks": 1.5 * x + r.normal(0, 6, 500)}), "marks", "regression") is None


def test_the_score_without_it_is_measured(bills):
    df = bills[["months", "monthly", "total", "plan"]]
    res = train_and_compare(df, profile_dataframe(df), "monthly")
    g = res["giveaway"]
    assert res["best_metrics"]["r2"] > 0.85 and g["score_without"] < 0.2 and "total" in g["text"] and "R²" in g["text"]


def test_tree_rules_are_true(bills):
    df = bills.drop(columns="refund")
    res = tree.grow(df, profile_dataframe(df), "churn")
    assert sum(r["rows"] for r in res["rules"]) == len(df)
    top = res["rules"][0]
    assert any(c.startswith("months is at most 1") for c in top["when"]) and top["share"] > 0.6
    cut = int(next(c for c in top["when"] if c.startswith("months is at most")).split()[-1])
    if len(top["when"]) == 1:
        part = df[df["months"] <= cut]
        assert len(part) == top["rows"] and abs((part["churn"] == "Yes").mean() - top["share"]) < 1e-3
    assert res["score"]["roc_auc"] > 0.7


def test_tree_for_a_number_and_for_words(bills):
    df = pd.DataFrame({"city": ["Pune", "Delhi"] * 100, "size": list(range(200)), "rent": [10.0 + i % 7 / 10 if i % 2 == 0 else 30.0 + i % 7 / 10 for i in range(200)]})
    res = tree.grow(df, profile_dataframe(df), "rent")
    assert res["task"] == "regression"
    assert {(" ".join(r["when"]), round(r["value"])) for r in tree.grow(df, profile_dataframe(df), "rent", 1)["rules"]} == {("city is Pune", 10), ("city is Delhi", 30)}


@pytest.fixture()
def churn(client):
    d = client.post("/api/datasets/samples/customer_churn.csv").json()
    yield d
    client.delete(f"/api/datasets/{d['id']}")


def ask(client, d, text):
    return client.post("/api/autopilot/message", json={"text": text, "model": "builtin", "dataset_id": d["id"]}).text


def test_questions_about_models(client, churn):
    assert "not trained a model" in ask(client, churn, "how accurate is the model")
    assert "no date" in ask(client, churn, "forecast revenue")
    out = ask(client, churn, "build a decision tree")
    assert "contract is Month-to-month" in out and "had not seen" in out
    assert "hardly better than guessing" in ask(client, churn, "decision tree for monthly charges")
    out = ask(client, churn, "train a model to predict monthly charges")
    assert "total_charges divided by tenure_months" in out
    out = ask(client, churn, "how accurate is the model")
    assert "monthly_charges" in out and "off by" in out and "total_charges" in out
    out = ask(client, churn, "difference between precision and recall")
    assert "**Precision**" in out and "**Recall**" in out
    assert "many decision trees" in ask(client, churn, "explain random forest")


def test_a_model_without_a_target_is_asked_about(client):
    d = client.post("/api/datasets/samples/retail_sales.csv").json()
    try:
        assert "Which column should it predict" in ask(client, d, "train a model")
    finally:
        client.delete(f"/api/datasets/{d['id']}")
