"""Single days and ranges of days. They used to be read as the whole month."""
import pandas as pd
import pytest
from test_grouped import REV, SHOP, ask, same  # noqa: F401  (ask is a fixture)

from app.agents.followup import merge
from app.services.profiling import profile_dataframe
from app.sql.generator import rule_based_sql
from app.sql.subset import only_rows

COUNT = "COUNT(*)"


def days(a, b, what=COUNT, extra=""):
    return f"SELECT {what} FROM t WHERE order_date >= '{a}' AND order_date < DATE '{b}' + 1 {extra}"


@pytest.mark.parametrize("question, gold", [
    ("orders on 5 march 2024", days("2024-03-05", "2024-03-05")),
    ("orders on 5th of March, 2024", days("2024-03-05", "2024-03-05")),
    ("orders on march 5 2024", days("2024-03-05", "2024-03-05")),
    ("orders on March 5th, 2024", days("2024-03-05", "2024-03-05")),
    ("orders on 2024-03-05", days("2024-03-05", "2024-03-05")),
    ("orders on 05/03/2024", days("2024-03-05", "2024-03-05")),
    ("orders on 03/25/2024", days("2024-03-25", "2024-03-25")),
    ("revenue on 25-12-2023", days("2023-12-25", "2023-12-25", REV)),
    ("revenue between 5 march 2024 and 12 april 2024", days("2024-03-05", "2024-04-12", REV)),
    ("revenue between 5 and 12 march 2024", days("2024-03-05", "2024-03-12", REV)),
    ("revenue from 5 march to 12 march 2024", days("2024-03-05", "2024-03-12", REV)),
    ("revenue from 5-12 march 2024", days("2024-03-05", "2024-03-12", REV)),
    ("revenue from 2024-03-05 to 2024-03-12", days("2024-03-05", "2024-03-12", REV)),
    ("how many orders from 5 march 2024", "SELECT COUNT(*) FROM t WHERE order_date >= '2024-03-05'"),
    ("how many orders since 5 march 2024", "SELECT COUNT(*) FROM t WHERE order_date >= '2024-03-05'"),
    ("how many orders after 5 march 2024", "SELECT COUNT(*) FROM t WHERE order_date >= '2024-03-06'"),
    ("how many orders before 5 march 2024", "SELECT COUNT(*) FROM t WHERE order_date < '2024-03-05'"),
    ("how many orders until 5 march 2024", "SELECT COUNT(*) FROM t WHERE order_date < '2024-03-06'"),
    ("revenue by region between 1 january 2024 and 15 february 2024", f"SELECT region, {REV} FROM t WHERE order_date >= '2024-01-01' AND order_date < '2024-02-16' GROUP BY 1"),
    ("orders on 5 march 2024 and 7 march 2024", "SELECT date_trunc('day', order_date), COUNT(*) FROM t WHERE order_date::DATE IN ('2024-03-05', '2024-03-07') GROUP BY 1"),
    ("revenue by day from 1 march 2024 to 10 march 2024", f"SELECT date_trunc('day', order_date), {REV} FROM t WHERE order_date >= '2024-03-01' AND order_date < '2024-03-11' GROUP BY 1"),
    ("orders with quantity above 5 on 5 march 2024", days("2024-03-05", "2024-03-05", COUNT, "AND quantity > 5")),
    ("revenue in march 2024", f"SELECT {REV} FROM t WHERE date_trunc('month', order_date) = '2024-03-01'"),
])
def test_against_sql(ask, question, gold):  # noqa: F811
    rows, out = ask(question)
    assert same(rows, ask.sql(gold)), (out["sql"], rows[:3], ask.sql(gold)[:3])
    assert not out["notes"], out["notes"]


def test_a_day_without_a_year(ask):  # noqa: F811
    assert any("year" in n for n in ask("orders on 5 march")[1]["notes"])  # the data covers two years
    one = SHOP[SHOP.order_date.dt.year == 2024]
    out = rule_based_sql("orders on 5 march", "t", profile_dataframe(one))
    assert "2024-03-05" in out["sql"] and not out["notes"]


@pytest.mark.parametrize("question, gold, warned", [
    ("revenue in march", f"SELECT {REV} FROM t WHERE month(order_date) = 3", True),
    ("how many orders in december and january", "SELECT COUNT(*) FROM t WHERE month(order_date) IN (1, 12)", True),
    ("revenue in q1", f"SELECT {REV} FROM t WHERE quarter(order_date) = 1", True),
    ("revenue from march to may", f"SELECT {REV} FROM t WHERE month(order_date) BETWEEN 3 AND 5", True),
    ("revenue in march by year", f"SELECT date_trunc('year', order_date), {REV} FROM t WHERE month(order_date) = 3 GROUP BY 1", False),
    ("revenue in march for 2024", f"SELECT {REV} FROM t WHERE date_trunc('month', order_date) = '2024-03-01'", False),
    ("compare march and april revenue", f"SELECT date_trunc('month', order_date), {REV} FROM t WHERE month(order_date) IN (3, 4) GROUP BY 1", False),
    ("orders by region in june", "SELECT region, COUNT(*) FROM t WHERE month(order_date) = 6 GROUP BY 1", True),
])
def test_a_month_without_a_year(ask, question, gold, warned):  # noqa: F811
    rows, out = ask(question)
    assert same(rows, ask.sql(gold)), (out["sql"], rows[:3], ask.sql(gold)[:3])
    assert bool(out["notes"]) == warned and all("2023" in n for n in out["notes"]), out["notes"]


def test_may_is_also_a_verb(ask):  # noqa: F811
    assert "MONTH(" not in ask("what may be the total revenue")[1]["sql"]


def test_why_on_a_day():
    from app.ml.change import parse
    cols = profile_dataframe(SHOP)["column_profiles"]
    assert parse("why did revenue drop on 5 march 2024", "t", cols)["b"] == "2024-03-05"


def test_days_that_do_not_exist_or_are_not_covered(ask):  # noqa: F811
    assert ask("orders on 31 february 2024")[1]["notes"]
    assert any("covers" in n for n in ask("orders on 5 march 2021")[1]["notes"])


def test_elsewhere():
    profile = profile_dataframe(SHOP)
    assert "2024-03-05" in only_rows("outliers in quantity since 5 march 2024", "t", profile)[0]
    assert "2024-03-06" in rule_based_sql(merge("orders on 5 march 2024", "and on 6 march 2024", profile), "t", profile)["sql"]
    out = rule_based_sql("compare 5 march 2024 and 6 march 2024 revenue by region", "t", profile)
    assert "2024-03-05" in out["sql"] and "2024-04-01" not in out["sql"]
    assert pd.Timestamp("2024-03-05") in set(SHOP.order_date)
