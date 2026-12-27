"""Side by side, differences, parts of a period, customers who stopped, and concentration: each against hand-written SQL."""
import pytest
from test_grouped import REV, ask, same  # noqa: F401  (ask is a fixture)

from app.agents.insight_agent import sql_findings


def pair(measure, a, b, label=None, first_minus_second=False, where="TRUE"):
    x, y = (measure.replace("t.*", "*") + f" FILTER (WHERE {c})" for c in (a, b))
    d = f"{x} - {y}" if first_minus_second else f"{y} - {x}"
    x, y, d = (f"ROUND({v}, 2)" for v in (x, y, d))
    return f"SELECT {label + ', ' if label else ''}{x}, {y}, {d} FROM t WHERE {where}" + (" GROUP BY 1" if label else "")


SUM = "SUM(quantity * unit_price)"
Y23, Y24 = "year(order_date) = 2023", "year(order_date) = 2024"
N, W = "region = 'North'", "region = 'West'"
STOPPED = "SELECT customer_id FROM t GROUP BY 1 HAVING MAX(order_date) <= (SELECT MAX(order_date) FROM t) - INTERVAL 6 MONTH"
NO_TOYS = "SELECT customer_id FROM t GROUP BY 1 HAVING COUNT(*) FILTER (WHERE product_category = 'Toys') = 0"


def top_share(label, keep):
    return f"WITH g AS (SELECT {label}, {SUM} v, ROW_NUMBER() OVER (ORDER BY {SUM} DESC) p, COUNT(*) OVER () n FROM t GROUP BY 1) SELECT SUM(v) FILTER (WHERE {keep}), 100 * SUM(v) FILTER (WHERE {keep}) / SUM(v) FROM g"


def between(a, b, what=REV):
    return f"SELECT {what} FROM t WHERE order_date >= '{a}' AND order_date < '{b}'"


@pytest.mark.parametrize("question, gold", [
    ("compare 2023 and 2024 revenue by region", pair(SUM, Y23, Y24, "region")),
    ("revenue by region 2024 vs 2023", pair(SUM, Y23, Y24, "region")),
    ("compare revenue by category between 2023 and 2024", pair(SUM, Y23, Y24, "product_category")),
    ("compare number of orders by region in 2023 and 2024", pair("COUNT(*)", Y23, Y24, "region")),
    ("compare average unit price by category in 2023 vs 2024", pair("AVG(unit_price)", Y23, Y24, "product_category")),
    ("compare march 2024 and april 2024 revenue by region", pair(SUM, "date_trunc('month', order_date) = '2024-03-01'", "date_trunc('month', order_date) = '2024-04-01'", "region")),
    ("change in revenue between 2023 and 2024 by region", pair(SUM, Y23, Y24, "region")),
    ("compare north and west revenue by category", pair(SUM, N, W, "product_category", True)),
    ("compare revenue of north and west by month", pair(SUM, N, W, "date_trunc('month', order_date)", True)),
    ("compare north and west revenue by category in 2024", pair(SUM, N, W, "product_category", True, Y24)),
    ("difference in revenue between north and west", pair(SUM, N, W, None, True)),
    ("what is the difference between north and west in revenue", pair(SUM, N, W, None, True)),
    ("difference in average unit price between new and regular", pair("AVG(unit_price)", "customer_segment = 'New'", "customer_segment = 'Regular'", None, True)),
    ("difference in revenue between north and west in 2024", pair(SUM, N, W, None, True, Y24)),
    ("difference in revenue between 2023 and 2024", pair(SUM, Y23, Y24)),
    ("which region grew the most from 2023 to 2024", pair(SUM, Y23, Y24, "region")),
    ("which category's orders dropped the most between 2023 and 2024", pair("COUNT(*)", Y23, Y24, "product_category")),
    ("how much more revenue did we make in 2024 than in 2023 by region", pair(SUM, Y24, Y23, "region", True)),
    ("compare toys and books", f"SELECT product_category, {REV} FROM t WHERE product_category IN ('Toys', 'Books') GROUP BY 1"),
    ("2024 vs 2023", f"SELECT date_trunc('year', order_date), {REV} FROM t GROUP BY 1"),
    ("compare 2023 and 2024 by region", pair(SUM, Y23, Y24, "region")),
    ("median revenue by region", "SELECT region, MEDIAN(quantity * unit_price) FROM t GROUP BY 1"),
    ("median order value", "SELECT MEDIAN(quantity * unit_price) FROM t"),
    ("median unit price by category", "SELECT product_category, MEDIAN(unit_price) FROM t GROUP BY 1"),
    ("revenue on weekends vs weekdays", f"SELECT CASE WHEN dayofweek(order_date) IN (0, 6) THEN 'Weekend' ELSE 'Weekday' END, {REV} FROM t GROUP BY 1"),
    ("do we get more orders on weekdays or weekends", "SELECT CASE WHEN dayofweek(order_date) IN (0, 6) THEN 'Weekend' ELSE 'Weekday' END, COUNT(*) FROM t GROUP BY 1"),
    ("revenue on weekends", f"SELECT {REV} FROM t WHERE dayofweek(order_date) IN (0, 6)"),
    ("revenue in the first week of march 2024", between("2024-03-01", "2024-03-08")),
    ("revenue in the second week of march 2024", between("2024-03-08", "2024-03-15")),
    ("revenue in the last week of february 2024", between("2024-02-23", "2024-03-01")),
    ("how many orders in the first 10 days of march 2024", between("2024-03-01", "2024-03-11", "COUNT(*)")),
    ("revenue in the last 3 months of 2024", between("2024-10-01", "2025-01-01")),
    ("revenue in the first half of 2024", between("2024-01-01", "2024-07-01")),
    ("revenue in h2 2023", between("2023-07-01", "2024-01-01")),
    ("revenue in the last quarter of 2023", between("2023-10-01", "2024-01-01")),
    ("revenue in the first half of march 2024", between("2024-03-01", "2024-03-16")),
    ("revenue by region in the first half of 2024", f"SELECT region, {REV} FROM t WHERE order_date >= '2024-01-01' AND order_date < '2024-07-01' GROUP BY 1"),
    ("how many customers have not ordered in the last 6 months", f"SELECT COUNT(*) FROM ({STOPPED})"),
    ("how many customers haven't bought anything since july 2024", "SELECT COUNT(*) FROM (SELECT customer_id FROM t GROUP BY 1 HAVING MAX(order_date) < '2024-07-01')"),
    ("how many customers did not order in 2024", "SELECT COUNT(*) FROM (SELECT customer_id FROM t GROUP BY 1 HAVING COUNT(*) FILTER (WHERE year(order_date) = 2024) = 0)"),
    ("how many customers never bought toys", f"SELECT COUNT(*) FROM ({NO_TOYS})"),
    ("how many customers in west never bought toys", "SELECT COUNT(*) FROM (SELECT customer_id FROM t WHERE region = 'West' GROUP BY 1 HAVING COUNT(*) FILTER (WHERE product_category = 'Toys') = 0)"),
    ("what percentage of customers never bought toys", f"SELECT 100.0 * (SELECT COUNT(*) FROM ({NO_TOYS})) / COUNT(DISTINCT customer_id) FROM t"),
    ("share of revenue from top 10 customers", top_share("customer_id", "p <= 10")),
    ("what percentage of revenue comes from the top 2 categories", top_share("product_category", "p <= 2")),
    ("how much of our revenue comes from the top 20% of customers", top_share("customer_id", "p <= CEIL(0.2 * n)")),
])
def test_against_sql(ask, question, gold):  # noqa: F811
    rows, out = ask(question)
    assert same(rows, ask.sql(gold)), (out["sql"], rows[:3], ask.sql(gold)[:3])
    assert not [n for n in out["notes"] if "counted back" not in n], out["notes"]


def test_customers_who_stopped_are_listed(ask):  # noqa: F811
    rows, out = ask("which customers have not ordered in the last 6 months")
    assert {r[0] for r in rows} == {r[0] for r in ask.sql(STOPPED)} and "last_order" in out["sql"]
    assert "haven" not in out["sql"]
    rows, _ = ask("list customers who never bought toys")
    assert {r[0] for r in rows} == {r[0] for r in ask.sql(NO_TOYS)}


@pytest.mark.parametrize("question", ["how many customers never bought spaceships", "difference in revenue between north and narnia", "median profit by region"])
def test_what_is_not_known_is_said(ask, question):  # noqa: F811
    assert ask(question)[1]["notes"]


def test_charts_draw_one_line_or_colour_per_group():
    from app.agents.charts import chart_from_sql

    def draw(cols, rows):
        return chart_from_sql({"columns": cols, "rows": rows}, "T")
    c = draw(["region", "revenue_2023", "revenue_2024", "change"], [["West", 1.0, 2.0, 1.0], ["East", 3.0, None, None]])
    assert (c["type"], c["series"], c["data"][0]) == ("bars", ["2023", "2024"], {"x": "West", "2023": 1.0, "2024": 2.0}) and c["y_label"] == "revenue"
    c = draw(["month", "orders_mar_2024", "orders_apr_2024", "difference"], [["2024-01-01T00:00:00", 1, 2, -1]] * 1)
    assert c["series"] == ["mar 2024", "apr 2024"]
    long = [[f"2024-0{m}-01T00:00:00", g, m * k] for m in range(1, 6) for k, g in enumerate(["A", "B"], 1)]
    c = draw(["month", "region", "revenue"], long[::-1])
    assert c["type"] == "lines" and c["series"] == ["B", "A"] and len(c["data"]) == 5 and c["data"][0] == {"x": "2024-01-01", "A": 1, "B": 2}
    many = [[f"p{i}", s, i + 1] for i in range(9) for s in ("X", "Y")]
    assert draw(["product", "size", "orders"], many)["series"] == ["X", "Y"]
    assert len(draw(["a", "b", "v"], [[f"a{i}", f"b{j}", i + j] for i in range(9) for j in range(8)])["series"]) == 6
    assert draw(["region", "revenue"], [["West", 1.0], ["East", 2.0]])["type"] == "bar"


def test_a_series_per_group_is_not_read_as_one():
    rows = [["2024-01-01T00:00:00", "A", 10.0], ["2024-01-01T00:00:00", "B", 100.0], ["2024-02-01T00:00:00", "A", 20.0], ["2024-02-01T00:00:00", "B", 50.0]]
    text = " ".join(f["finding"] for f in sql_findings("q", {"result": {"columns": ["month", "region", "revenue"], "rows": rows}, "explanation": ""}))
    assert "A: 10.00 in 2024-01 to 20.00 in 2024-02 (+100.0%)" in text and "(-50.0%)" in text


def test_wording():
    def say(cols, rows):
        return " ".join(f["finding"] for f in sql_findings("q", {"result": {"columns": cols, "rows": rows}, "explanation": ""}))
    text = say(["region", "revenue_2023", "revenue_2024", "change"], [["West", 100.0, 150.0, 50.0], ["East", 80.0, 60.0, -20.0]])
    assert "West" in text and "+50.0%" in text and "East" in text and "-25.0%" in text and "1 of 2" in text
    text = say(["region", "revenue_2023", "revenue_2024", "change"], [["West", None, 150.0, None]] * 2)
    assert "None" not in text
