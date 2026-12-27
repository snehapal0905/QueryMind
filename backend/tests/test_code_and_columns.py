"""The Python code for an answer gives the same numbers when it is run, and new columns are calculated as asked."""
import json
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from app.config import settings  # noqa: F401  (loads the test environment)
from app.services import new_column, pandas_code
from app.sql.generator import rule_based_sql

SAMPLES = Path(__file__).parents[2] / "datasets" / "sample_data"


@pytest.fixture(scope="module")
def tables():
    out = {}
    for f in ("retail_sales.csv", "customer_churn.csv"):
        df = pd.read_csv(SAMPLES / f)
        if "order_date" in df:
            df["order_date"] = pd.to_datetime(df["order_date"])
        from app.services.profiling import profile_dataframe
        out[f] = df, profile_dataframe(df)
    return out


def run(code):
    scope = {}
    exec(code.split("# Chart")[0], scope)  # our own generated code
    return scope["result"]


def table(df):
    def one(v):
        if v is None or v is pd.NaT or isinstance(v, float) and np.isnan(v):
            return "-"
        return str(round(float(v), 2)) if isinstance(v, (int, float, np.number)) else str(pd.Timestamp(v).date()) if hasattr(v, "year") else str(v)
    return [tuple(one(v) for v in r) for r in pd.DataFrame(df).itertuples(index=False)]


@pytest.mark.parametrize("file, question, pandas_only", [
    ("retail_sales.csv", "revenue by region", True), ("retail_sales.csv", "total revenue", True),
    ("retail_sales.csv", "revenue by month", True), ("retail_sales.csv", "orders by week in 2024", True),
    ("retail_sales.csv", "revenue by quarter for electronics", True), ("retail_sales.csv", "average order value by category", True),
    ("retail_sales.csv", "how many customers in the north region", True), ("retail_sales.csv", "median unit price by category", True),
    ("retail_sales.csv", "revenue by region and category", True), ("retail_sales.csv", "how many orders with quantity above 5", True),
    ("retail_sales.csv", "revenue excluding west by category", True), ("retail_sales.csv", "compare 2023 and 2024 revenue by region", True),
    ("retail_sales.csv", "which day of the week has the most orders", True), ("retail_sales.csv", "top 5 customers by revenue", True),
    ("customer_churn.csv", "churn rate by contract", True), ("customer_churn.csv", "how many customers left", True),
    ("customer_churn.csv", "average monthly charges for customers who churned", True),
    ("retail_sales.csv", "running total of revenue by month", False), ("retail_sales.csv", "top 2 categories in each region by revenue", False),
    ("retail_sales.csv", "share of revenue from top 10 customers", False), ("retail_sales.csv", "how many customers never bought electronics", False),
])
def test_code_gives_the_same_numbers(tables, monkeypatch, file, question, pandas_only):
    df, profile = tables[file]
    sql = rule_based_sql(question, "t", profile)["sql"]
    con = duckdb.connect()
    con.register("t", df)
    want = con.execute(sql).df()
    code = pandas_code.from_sql(sql, "t", file, profile)
    monkeypatch.chdir(SAMPLES)
    got = run(code)
    a, b = sorted(table(got)), sorted(table(want))
    assert len(a) == len(b), code
    for x, y in zip(a, b):  # half a cent may round either way
        assert all(m == n or abs(float(m) - float(n)) < 0.011 for m, n in zip(x, y)), (code, x, y)
    assert list(got.columns) == list(want.columns)
    assert ("duckdb" not in code) == pandas_only, code


NAMES = ["quantity", "unit_price", "discount", "order_date", "region"]
COLS = [{"name": n, "semantic_type": t} for n, t in zip(NAMES, ["numeric", "numeric", "numeric", "datetime", "categorical"])]


@pytest.mark.parametrize("said, name, value", [
    ("add a column total = quantity * unit price", "total", lambda d: d.quantity * d.unit_price),
    ("create a new column called profit as unit price times quantity minus 10", "profit", lambda d: d.unit_price * d.quantity - 10),
    ("add column net price which is unit_price * (1 - discount)", "net_price", lambda d: d.unit_price * (1 - d.discount)),
    ("make a column ratio = quantity divided by discount", "ratio", lambda d: (d.quantity / d.discount).replace(np.inf, np.nan)),
    ("margin = 20% of unit price", "margin", lambda d: d.unit_price * 0.2),
    ("add a month column from order date", "month", lambda d: d.order_date.dt.month),
    ("extract year from order date", "year", lambda d: d.order_date.dt.year),
    ("add a weekday column", "weekday", lambda d: d.order_date.dt.day_name()),
])
def test_new_columns(tables, said, name, value):
    df = tables["retail_sales.csv"][0]
    got_name, sql, _ = new_column.parse(said, COLS, df)
    assert got_name == name
    got = new_column.add(df, name, sql)
    want = value(df)
    pd.testing.assert_series_equal(got[name].astype(want.dtype), want, check_names=False)
    assert list(got.columns) == [*df.columns, name] and len(got) == len(df)


def test_groups_from_a_number(tables):
    df = tables["retail_sales.csv"][0]
    name, sql, _ = new_column.parse("split unit price into 4 groups", COLS, df)
    got = new_column.add(df, name, sql)
    sizes = got[name].value_counts()
    assert name == "unit_price_group" and len(sizes) == 4 and sizes.min() > 0.2 * len(df)
    ends = got.groupby(name).unit_price.agg(["min", "max"]).sort_values("min")
    assert (ends["max"].to_numpy()[:-1] < ends["min"].to_numpy()[1:]).all()
    name, sql, _ = new_column.parse("group quantity at 2 and 5", COLS, df)
    got = new_column.add(df, name, sql)
    assert set(got[name]) == {"below 2", "2 to below 5", "5 or more"} and (got.loc[got[name] == "below 2", "quantity"] < 2).all()


@pytest.mark.parametrize("said, part", [("create a new column profit", "formula"), ("add a column x = quantity * cost", "cost"), ("add a column region = quantity * 2", "already"),
                                        ("add a column x = read_csv('a.csv')", "understand"), ("add a column x = (select 1)", "understand")])
def test_what_is_missing_is_asked(tables, said, part):
    assert part in new_column.parse(said, COLS, tables["retail_sales.csv"][0])


@pytest.mark.parametrize("said", ["revenue by region", "add up all revenue", "which column has missing values", "show orders where quantity = 5", "revenue by month", "group customers into 3 segments"])
def test_ordinary_requests_are_not_columns(tables, said):
    assert new_column.parse(said, COLS, tables["retail_sales.csv"][0]) is None


def test_expressions_are_checked(tables):
    for bad in ("(SELECT 1)", "read_text('x')", "quantity; DROP TABLE t", "SUM(quantity)", "nope + 1"):
        with pytest.raises(ValueError):
            new_column.add(tables["retail_sales.csv"][0], "x", bad)


def test_in_chat(client):
    d = client.post("/api/datasets/samples/retail_sales.csv").json()
    session, made = None, []

    def say(text):
        nonlocal session
        raw = client.post("/api/autopilot/message", json={"text": text, "model": "builtin", "session_id": session, "dataset_id": d["id"]}).text
        ev = [json.loads(x) for x in raw.splitlines() if x.strip()]
        session = ev[-1]["session_id"]
        return [e for e in ev if e["type"] == "message"][-1]["text"], next((e["result"] for e in ev if e["type"] == "tool_result"), {})
    try:
        assert "first" in say("show me the python code")[0]
        say("revenue by region")
        text, _ = say("write the python code for this")
        assert "```python" in text and "groupby" in text and "region" in text
        assert "groupby" in say("give me pandas code for average quantity by payment method")[0]
        assert "```sql" in say("show me the sql")[0]
        say("t test quantity between card and cash")
        code = re.search(r"```python\n(.*?)```", say("python code for this")[0], re.S)[1]
        assert "ttest_ind" in code
        text, r = say("add a column gross = quantity * unit price")
        made.append(r["new_dataset"]["id"])
        assert "gross" in text and "original" in text
        text, r = say("average gross by region")
        assert "avg_gross" in r["sql"], text
        assert "formula" in say("create a new column profit")[0]
        text, r = say("split unit price into 4 groups")
        made.append(r["new_dataset"]["id"])
        text, r = say("average gross by unit price group")
        assert "avg_gross" in r["sql"] and "unit_price_group" in r["sql"], text
        code = re.search(r"```python\n(.*?)```", say("python code for this")[0], re.S)[1]
        assert "groupby(['unit_price_group']" in code
    finally:
        for i in [*made, d["id"]]:
            client.delete(f"/api/datasets/{i}")
