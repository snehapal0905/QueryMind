"""Discounts are written as a share, a percentage or an amount. Revenue must be right for each."""
import duckdb
import numpy as np
import pandas as pd
import pytest

from app.rag.chunking import infer_metrics
from app.services.profiling import profile_dataframe
from app.sql.generator import rule_based_sql

R = np.random.default_rng(3)
N = 400
BASE = pd.DataFrame({"order_id": range(N), "region": R.choice(["North", "West"], N), "quantity": R.integers(1, 6, N), "unit_price": R.uniform(500, 900, N).round(2)})
GROSS = BASE.quantity * BASE.unit_price


@pytest.mark.parametrize("name, values, want", [
    ("discount", R.choice([0, .05, .1, .5], N), lambda d: GROSS * (1 - d)),
    ("discount", R.choice([0, 5, 10, 50], N), lambda d: GROSS * (1 - d / 100)),
    ("discount_percent", R.choice([0, 5, 10, 100], N), lambda d: GROSS * (1 - d / 100)),
    ("discount_pct", R.choice([0, .1, .2], N), lambda d: GROSS * (1 - d)),
    ("discount_amount", R.choice([0, 20, 50], N), lambda d: GROSS - d),
    ("discount", R.choice([0, 20, 250], N), lambda d: GROSS - d),
])
def test_discount(name, values, want):
    df = BASE.assign(**{name: values})
    out = rule_based_sql("total revenue", "t", profile_dataframe(df))
    con = duckdb.connect()
    con.register("t", df)
    assert float(con.execute(out["sql"]).fetchone()[0]) == pytest.approx(want(df[name]).sum(), abs=0.02), out["sql"]
    assert name in out["explanation"]  # the formula is shown


def test_empty_discount_is_no_discount():
    df = BASE.assign(discount=np.where(np.arange(N) % 2, 0.1, np.nan))
    sql = rule_based_sql("total revenue", "t", profile_dataframe(df))["sql"]
    con = duckdb.connect()
    con.register("t", df)
    assert float(con.execute(sql).fetchone()[0]) == pytest.approx((GROSS * (1 - df.discount.fillna(0))).sum(), abs=0.02)


def test_without_values_a_share_is_assumed():
    cols = [{"name": n, "semantic_type": "numeric"} for n in ("quantity", "unit_price", "discount")]
    assert infer_metrics("t", cols)[0]["sql"] == "SUM(quantity * unit_price * (1 - discount))"
