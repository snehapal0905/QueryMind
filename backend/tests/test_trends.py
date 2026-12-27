"""Growth, running totals and moving averages, against values worked out by hand."""
import duckdb
import pandas as pd
import pytest

from app.agents.insight_agent import sql_findings
from app.services.profiling import profile_dataframe
from app.sql.generator import rule_based_sql

# Revenue: 2023 Nov 100, Dec 200 | 2024 Jan 150, Feb 300, (no March), Apr 330
ROWS = [("2023-11-01", 1, "North", 60), ("2023-11-30", 2, "West", 40), ("2023-12-01", 1, "North", 120), ("2023-12-31", 3, "West", 80),
        ("2024-01-01", 1, "North", 90), ("2024-01-31", 2, "West", 60), ("2024-02-01", 1, "North", 100), ("2024-02-29", 1, "West", 200),
        ("2024-04-01", 2, "North", 130), ("2024-04-30", 3, "West", 200)]
SHOP = pd.DataFrame([{"order_id": i, "order_date": pd.Timestamp(d), "customer_id": c, "region": r, "quantity": 1, "unit_price": float(p) + 0.0}
                     for i, (d, c, r, p) in enumerate(ROWS)])


def run(question, frame=SHOP):
    out = rule_based_sql(question, "t", profile_dataframe(frame))
    con = duckdb.connect()
    con.register("t", frame)
    cur = con.execute(out["sql"])
    cols = [c[0] for c in cur.description]
    return cols, [tuple(str(x)[:7] if hasattr(x, "year") else x for x in r) for r in cur.fetchall()], out["notes"]


@pytest.mark.parametrize("question", ["month over month revenue growth", "monthly revenue growth", "revenue growth by month"])
def test_growth_by_month(question):
    cols, rows, notes = run(question)
    assert cols[-1] == "growth_pct" and not notes
    assert [r[2] for r in rows] == [None, 100.0, -25.0, 100.0, None]  # April has no March to be compared with


def test_growth_in_a_year_still_sees_the_month_before():
    _, rows, _ = run("monthly revenue growth in 2024")
    assert [(r[0], r[2]) for r in rows] == [("2024-01", -25.0), ("2024-02", 100.0), ("2024-04", None)]


def test_which_month():
    assert run("which month had the biggest drop in revenue")[1][0] == ("2024-01", 150.0, -25.0)
    assert run("which month had the highest revenue growth")[1][0][2] == 100.0


def test_groups_between_two_years_and_an_incomplete_year_is_said():
    cols, rows, notes = run("which region grew the most in 2024")
    assert cols == ["region", "revenue_2023", "revenue_2024", "growth_pct"]
    assert rows == [("West", 120.0, 460.0, 283.3), ("North", 180.0, 320.0, 77.8)]
    assert any("ends on 2024-04-30" in n for n in notes) and any("starts on 2023-11-01" in n for n in notes)


def test_running_total_and_moving_average():
    assert [r[2] for r in run("cumulative revenue by month")[1]] == [100, 300, 450, 750, 1080]
    assert [r[2] for r in run("cumulative revenue by month in 2024")[1]] == [150, 450, 780]
    assert [r[2] for r in run("ytd revenue")[1]] == [100, 300, 150, 450, 780]
    assert [r[2] for r in run("2 month moving average of revenue")[1]] == [None, 150, 175, 225, None]


@pytest.mark.parametrize("question", ["cumulative customers by month", "revenue growth by region", "cumulative growth of revenue"])
def test_what_cannot_be_done_is_said(question):
    assert run(question)[2]


def test_customers_are_people_not_rows():
    assert sorted(run("customers by region")[1]) == [("North", 2), ("West", 3)]
    assert run("customers in 2024")[1] == [(3,)]
    assert run("products by region")[2]


def test_a_long_series_is_not_cut_short():
    days = pd.DataFrame({"order_id": range(400), "order_date": pd.date_range("2023-01-01", periods=400), "quantity": 1, "unit_price": 2.5})
    assert len(run("daily revenue", days)[1]) == 400


def test_the_answer_in_words():
    cols, rows, _ = run("month over month revenue growth")
    text = " ".join(f["finding"] for f in sql_findings("", {"result": {"columns": cols, "rows": [list(r) for r in rows]}}))
    assert "+100.0%" in text and "-25.0% (2024-01)" in text and "None" not in text
