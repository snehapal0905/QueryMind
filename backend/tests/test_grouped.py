"""Two groupings, the best few in each group, spread and percentiles, customers who came back: each against hand-written SQL."""
import duckdb
import numpy as np
import pandas as pd
import pytest

from app.agents.insight_agent import sql_findings
from app.llm.hinglish import to_english
from app.services.profiling import profile_dataframe
from app.sql.generator import rule_based_sql

rng = np.random.default_rng(7)
N = 3000
SHOP = pd.DataFrame({
    "order_id": np.arange(N), "order_date": pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 730, N), unit="D"),
    "customer_id": rng.integers(1, 1400, N), "region": rng.choice(["North", "West", "East"], N, p=[.5, .3, .2]),
    "product_category": rng.choice(["Toys", "Books", "Garden", "Food"], N, p=[.4, .3, .2, .1]),
    "payment_method": rng.choice(["UPI", "Card", "Cash"], N), "customer_segment": rng.choice(["New", "Regular"], N),
    "quantity": rng.integers(1, 9, N), "unit_price": rng.gamma(2, 20, N).round(2)})
REV = "ROUND(SUM(quantity * unit_price), 2)"


def best(measure, outer, inner, n, order="DESC"):
    return f"SELECT {outer}, {inner}, {measure} v FROM t GROUP BY 1, 2 QUALIFY RANK() OVER (PARTITION BY {outer} ORDER BY v {order}) <= {n}"


@pytest.fixture(scope="module")
def ask():
    con = duckdb.connect()
    con.register("t", SHOP)
    profile = profile_dataframe(SHOP)

    def go(question):
        out = rule_based_sql(to_english(question), "t", profile)
        return con.execute(out["sql"]).fetchall(), out
    go.sql = lambda s: con.execute(s).fetchall()
    return go


def same(a, b):
    def clean(rows):
        return sorted(tuple(sorted(str(round(float(x), 1)) if isinstance(x, (int, float)) or hasattr(x, "quantize") else str(x) for x in r)) for r in rows)
    return clean(a) == clean(b)


@pytest.mark.parametrize("question, gold", [
    ("revenue by region and category", f"SELECT region, product_category, {REV} FROM t GROUP BY 1, 2"),
    ("orders by category and region", "SELECT region, product_category, COUNT(*) FROM t GROUP BY 1, 2"),
    ("average unit price by segment and payment method", "SELECT customer_segment, payment_method, AVG(unit_price) FROM t GROUP BY 1, 2"),
    ("top 2 categories in each region by revenue", best(REV, "region", "product_category", 2)),
    ("top 2 categories in each region", best(REV, "region", "product_category", 2)),
    ("best category in each region", best(REV, "region", "product_category", 1)),
    ("which category has the highest revenue in each region", best(REV, "region", "product_category", 1)),
    ("which payment method has the most orders in each region", best("COUNT(*)", "region", "payment_method", 1)),
    ("worst category for each segment by revenue", best(REV, "customer_segment", "product_category", 1, "ASC")),
    ("top 2 regions in each category by orders", best("COUNT(*)", "product_category", "region", 2)),
    ("har region me sabse zyada revenue wali category", best(REV, "region", "product_category", 1)),
    ("har region ki sabse acchi category", best(REV, "region", "product_category", 1)),
    ("in each region, which category sells the most units", best("SUM(quantity)", "region", "product_category", 1)),
    ("revenue from march to may 2024", f"SELECT {REV} FROM t WHERE order_date >= '2024-03-01' AND order_date < '2024-06-01'"),
    ("revenue between january and march 2024 by region", f"SELECT region, {REV} FROM t WHERE order_date >= '2024-01-01' AND order_date < '2024-04-01' GROUP BY 1"),
    ("revenue in march and april 2024", f"SELECT date_trunc('month', order_date), {REV} FROM t WHERE order_date >= '2024-03-01' AND order_date < '2024-05-01' GROUP BY 1"),
    ("orders from West in january 2023 and march 2024", "SELECT date_trunc('month', order_date), COUNT(*) FROM t WHERE region = 'West' AND (date_trunc('month', order_date) IN ('2023-01-01', '2024-03-01')) GROUP BY 1"),
    ("how did revenue change from 2023 to 2024", f"SELECT date_trunc('year', order_date), {REV} FROM t GROUP BY 1"),
    ("orders above 200", "SELECT COUNT(*) FROM t WHERE quantity * unit_price > 200"),
    ("how many orders worth more than 200 in 2024", "SELECT COUNT(*) FROM t WHERE quantity * unit_price > 200 AND year(order_date) = 2024"),
    ("orders over 200 by region", "SELECT region, COUNT(*) FROM t WHERE quantity * unit_price > 200 GROUP BY 1"),
    ("which regions have more than 900 orders", "SELECT region, COUNT(*) c FROM t GROUP BY 1 HAVING c > 900"),
    ("what percentage of orders in West are paid by UPI", "SELECT 100.0 * COUNT(*) FILTER (WHERE payment_method = 'UPI') / COUNT(*) FROM t WHERE region = 'West'"),
    ("what percentage of orders are paid by UPI in West", "SELECT 100.0 * COUNT(*) FILTER (WHERE payment_method = 'UPI') / COUNT(*) FROM t WHERE region = 'West'"),
    ("what percentage of orders are paid by UPI by region", "SELECT region, 100.0 * COUNT(*) FILTER (WHERE payment_method = 'UPI') / COUNT(*) FROM t GROUP BY 1"),
    ("what percentage of orders are paid by UPI by month", "SELECT date_trunc('month', order_date), ROUND(100.0 * COUNT(*) FILTER (WHERE payment_method = 'UPI') / COUNT(*), 1) FROM t GROUP BY 1"),
    ("what percent of customers bought Toys", "SELECT 'Toys', COUNT(DISTINCT customer_id) FILTER (WHERE product_category = 'Toys'), 100.0 * COUNT(DISTINCT customer_id) FILTER (WHERE product_category = 'Toys') / COUNT(DISTINCT customer_id) FROM t"),
    ("which category sells the most", "SELECT product_category, SUM(quantity) FROM t GROUP BY 1"),
    ("did we sell more in 2024 than in 2023", "SELECT date_trunc('year', order_date), SUM(quantity) FROM t GROUP BY 1"),
    ("standard deviation of unit price", "SELECT STDDEV(unit_price) FROM t"),
    ("standard deviation of unit price by region", "SELECT region, STDDEV(unit_price) FROM t GROUP BY 1"),
    ("variance of quantity by category", "SELECT product_category, VARIANCE(quantity) FROM t GROUP BY 1"),
    ("90th percentile of unit price", "SELECT QUANTILE_CONT(unit_price, 0.9) FROM t"),
    ("correlation between quantity and unit price", "SELECT CORR(quantity, unit_price) FROM t"),
    ("average number of orders per customer", "SELECT COUNT(DISTINCT order_id) * 1.0 / COUNT(DISTINCT customer_id) FROM t"),
    ("how many repeat customers", "SELECT COUNT(*) FROM (SELECT customer_id FROM t GROUP BY 1 HAVING COUNT(DISTINCT order_id) > 1)"),
    ("how many customers ordered only once", "SELECT COUNT(*) FROM (SELECT customer_id FROM t GROUP BY 1 HAVING COUNT(DISTINCT order_id) = 1)"),
    ("new customers by month", "SELECT date_trunc('month', order_date), COUNT(DISTINCT customer_id) FROM t WHERE customer_segment = 'New' GROUP BY 1"),
    ("revenue in the first quarter of 2024 vs the second quarter", None),
])
def test_against_gold(ask, question, gold):
    rows, out = ask(question)
    if gold is None:
        q1, q2 = (ask.sql(f"SELECT {REV} FROM t WHERE year(order_date) = 2024 AND quarter(order_date) = {n}")[0][0] for n in (1, 2))
        assert {q1, q2} <= {v for r in rows for v in r} and len(rows) <= 2 or out["notes"], out["sql"]
        return
    assert same(rows, ask.sql(gold)) and not out["notes"], (out["sql"], out["notes"], rows[:3])


@pytest.mark.parametrize("question", [
    "top 3 warehouses in each region", "standard deviation of happiness", "90th percentile by region", "average days between orders",
    "repeat customer rate by region", "correlation between quantity and mood",
])
def test_what_is_not_covered_is_said(ask, question):
    assert ask(question)[1]["notes"]


def test_the_answer_names_both_groups(ask):
    def words(question):
        rows, out = ask(question)
        cols = ["region", "product_category", "revenue"]
        return " ".join(f["finding"] for f in sql_findings("", {**out, "result": {"columns": cols, "rows": [list(r) for r in rows]}}))
    assert words("best category in each region").count("Toys (") == 3
    assert words("revenue by region and category").startswith("North, Toys ranks first on revenue")
