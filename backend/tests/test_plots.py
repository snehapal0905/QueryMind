"""Plots from statistics class, and filters, columns and group counts that must not be ignored."""
import json

import numpy as np
import pandas as pd
import pytest

from app.database import SessionLocal
from app.database.models import Dataset
from app.services import plots
from app.services.profiling import profile_dataframe
from app.sql.subset import only_rows
from app.tools.registry import ToolContext, ToolError
from app.tools import data as data_tools


@pytest.fixture(scope="module")
def churn(client):
    d = client.post("/api/datasets/samples/customer_churn.csv").json()
    yield d, pd.read_csv("../datasets/sample_data/customer_churn.csv")
    client.delete(f"/api/datasets/{d['id']}")


def ask(client, d, text):
    raw = client.post("/api/autopilot/message", json={"text": text, "model": "builtin", "dataset_id": d["id"]}).text
    ev = [json.loads(x) for x in raw.splitlines() if x.strip()]
    result = next((e for e in ev if e["type"] == "tool_result"), {})
    return [e for e in ev if e["type"] == "message"][-1]["text"], result.get("charts") or [], result.get("result") or {}


def test_histogram_counts_every_row():
    df = pd.DataFrame({"x": np.random.default_rng(0).normal(50, 10, 1000)})
    r, c = plots.histogram(df, "x")
    assert sum(b["y"] for b in c["data"]) == 1000 and 8 <= len(c["data"]) <= 40 and r["median"] == pytest.approx(df.x.median(), abs=0.01)
    _, c = plots.histogram(pd.DataFrame({"x": np.linspace(20, 120, 3001)}), "x")
    assert sum(b["y"] for b in c["data"]) == 3001 and min(b["y"] for b in c["data"]) > 100  # no stray bar for the maximum
    r, c = plots.histogram(pd.DataFrame({"kids": [0, 1, 1, 2, 5, None]}), "kids")
    assert [(b["x"], b["y"]) for b in c["data"]] == [("0", 1), ("1", 2), ("2", 1), ("3", 0), ("4", 0), ("5", 1)] and "1 empty" in r["summary"]


def test_box_uses_the_usual_fences():
    r, c = plots.box(pd.DataFrame({"x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 100]}), "x")
    b = c["data"][0]
    assert (b["q1"], b["median"], b["q3"], b["high"], b["outliers"]) == (3.25, 5.5, 7.75, 9, [100]) and r["outside"] == 1 and "100" in r["summary"]


def test_scatter_and_correlations():
    x = np.arange(200.0)
    df = pd.DataFrame({"a": x, "b": 3 * x + 5, "c": np.random.default_rng(1).normal(size=200)})
    r, c = plots.scatter(df, "a", "b")
    assert r["r"] == 1 and c["trend"][0]["y"] == pytest.approx(5) and "each extra 1" in r["summary"] and "3" in r["summary"]
    r, c = plots.correlations(df, ["a", "b", "c"])
    assert r["pairs"][0]["r"] == 1 and len(c["data"]) == 9


def test_filters_in_words(churn):
    _, df = churn
    p = profile_dataframe(df)
    where = only_rows("outliers in total charges for fiber customers", "t", p)[0]
    assert where == "internet_service = 'Fiber'"
    assert only_rows("customers likely to churn in fiber", "t", p, {"churn"})[0] == "internet_service = 'Fiber'"
    assert only_rows("histogram of monthly charges", "t", p)[0] is None
    assert "tenure_months > 12" in only_rows("histogram of monthly charges for tenure above 12", "t", p)[0]


def test_the_measure_is_not_taken_for_the_condition(churn):
    from app.sql.generator import rule_based_sql
    sql = rule_based_sql("average monthly charges for tenure above 12", "t", profile_dataframe(churn[1]))["sql"]
    assert "AVG(monthly_charges)" in sql and "tenure_months > 12" in sql


def test_a_filter_cannot_smuggle_sql(client, churn):
    d, df = churn
    with SessionLocal() as db:
        ctx = ToolContext(db)
        _, _, some = data_tools.frame(ctx, str(d["id"]), "internet_service = 'Fiber'")
        assert len(some) == (df.internet_service == "Fiber").sum()
        for bad in ("1=1) UNION SELECT * FROM x --", "1=1; DROP TABLE x", "x IN (SELECT 1 FROM read_csv('a'))", "1=1 LIMIT 1", "nope = 1"):
            with pytest.raises(ToolError):
                data_tools.frame(ctx, str(d["id"]), bad)
        assert db.get(Dataset, d["id"])


def test_plots_in_chat(client, churn):
    d, df = churn
    text, charts, _ = ask(client, d, "histogram of tenure")
    assert charts[0]["type"] == "histogram" and "tenure_months" in text and sum(b["y"] for b in charts[0]["data"]) == len(df)
    text, charts, _ = ask(client, d, "distribution of monthly charges for fiber customers")
    assert sum(b["y"] for b in charts[0]["data"]) == (df.internet_service == "Fiber").sum() and "Fiber" in text
    _, charts, _ = ask(client, d, "boxplot of monthly charges by contract")
    assert charts[0]["type"] == "box" and {b["x"] for b in charts[0]["data"]} == set(df.contract)
    _, charts, _ = ask(client, d, "scatter plot of tenure vs total charges")
    assert charts[0]["type"] == "points" and (charts[0]["x_label"], charts[0]["y_label"]) == ("tenure_months", "total_charges")
    assert ask(client, d, "correlation matrix")[1][0]["type"] == "heatmap"
    text, charts, _ = ask(client, d, "pie chart of contract")
    assert charts[0]["type"] == "pie" and "did not find" not in text
    assert "did not find" not in ask(client, d, "distribution of contract")[0]
    text, charts, _ = ask(client, d, "bar chart of average monthly charges by contract")
    assert charts[0]["type"] == "bar" and "did not find" not in text
    assert ask(client, d, "pie chart of average monthly charges by contract")[1][0]["type"] == "bar"
    assert "two number columns" in ask(client, d, "draw a scatter plot")[0]


def test_what_is_named_is_used(client, churn):
    d, df = churn
    text, charts, _ = ask(client, d, "find outliers in monthly charges")
    assert charts[0]["type"] == "box" and "monthly_charges" in text and "support_tickets" not in text
    out = ask(client, d, "segment customers into 4 groups by tenure and monthly charges")[2]
    assert len(out["segments"]) == 4 and set(out["segments"][0]["means"]) == {"tenure_months", "monthly_charges"}
    out = ask(client, d, "which customers are likely to churn in fiber")[2]
    fiber = set(df[df.internet_service == "Fiber"].customer_id)
    assert all(r["customer_id"] in fiber for r in out["rows"]) and out["considered"] == ((df.internet_service == "Fiber") & (df.churn == "No")).sum()
    text, _, out = ask(client, d, "find unusual customers with month-to-month contract")
    assert out["rows_scanned"] == (df.contract == "Month-to-month").sum() and "Month-to-month" in text
    assert "differs between churn groups" in ask(client, d, "is the difference in monthly charges between churned and not churned significant")[0]
