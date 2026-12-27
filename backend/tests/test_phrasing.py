"""Everyday wording, spelling, and saying so when part of a question was not understood."""
import pandas as pd
import pytest

from app.llm.hinglish import to_english
from app.services.profiling import profile_dataframe
from app.sql.generator import rule_based_sql
from app.sql.phrasing import adapt, fix_spelling, not_understood, vocabulary

SHOP = profile_dataframe(pd.DataFrame({
    "order_id": range(8), "region": ["North", "West"] * 4, "product_category": ["Toys", "Books"] * 4,
    "quantity": [1, 2, 3, 4, 5, 6, 7, 8], "unit_price": [5.5, 6.1, 7.2, 8.3, 9.4, 1.5, 2.6, 3.7], "payment_method": ["UPI", "Card", "Cash", "UPI"] * 2}))
CLASS = profile_dataframe(pd.DataFrame({
    "student_name": [f"Student {i}" for i in range(9)], "gender": ["Male", "Female", "Female"] * 3, "section": list("ABC") * 3,
    "maths_marks": range(40, 49), "science_marks": range(60, 69), "result": ["Pass", "Pass", "Fail"] * 3}))


def sql(question, profile):
    return rule_based_sql(question, "t", profile)


def test_spelling_is_corrected_and_reported():
    out = sql("wich regoin has highst revenue", SHOP)
    assert "GROUP BY region" in out["sql"] and "DESC" in out["sql"]
    assert any('"regoin" as "region"' in n for n in out["notes"])


@pytest.mark.parametrize("word", ["prime", "profit", "salary", "case", "returned", "where", "stores"])
def test_real_words_are_not_corrected(word):
    assert fix_spelling(word, vocabulary(SHOP)) == (word, [])


def test_unknown_words_are_reported_not_ignored():
    assert not_understood("what is our profit margin by region", SHOP) == ["profit", "margin"]
    assert any('"profit"' in n for n in sql("what is our profit margin by region", SHOP)["notes"])
    assert not_understood("how many orders per region?", SHOP) == []


def test_everyday_words_become_values_only_when_the_data_has_them():
    assert "Fail" in sql("how many students failed", CLASS)["sql"]
    assert "gender = 'Female'" in sql("how many girls are there", CLASS)["sql"]
    assert adapt("how many girls are there", SHOP) == "how many girls are there"


def test_short_value_needs_its_column_name():
    assert "section = 'B'" in sql("average maths marks of section B", CLASS)["sql"]
    assert "WHERE section = 'A'" not in sql("what is a typical maths marks value", CLASS)["sql"]


def test_who_names_a_person():
    out = sql("who got the highest marks in maths", CLASS)["sql"]
    assert out.startswith("SELECT student_name") and "maths_marks" in out and "DESC" in out


def test_part_of_a_column_name():
    assert "AVG(unit_price)" in sql("average price of Toys", SHOP)["sql"]
    assert "SUM(quantity)" in sql("Which category sold the most units?", SHOP)["sql"]  # units are not unit_price


def test_comparing_two_values_shows_both():
    assert "GROUP BY payment_method" in sql("do people use UPI or Card more?", SHOP)["sql"]


@pytest.mark.parametrize("said, wanted", [
    ("kitne customer chhod ke chale gaye", "left"), ("kitne bachche fail hue", "students"), ("science me sabse zyada number kiske aaye", "who has")])
def test_hinglish(said, wanted):
    assert wanted in to_english(said)


SALES = profile_dataframe(pd.DataFrame({
    "order_id": range(12), "order_date": pd.date_range("2023-10-01", periods=12, freq="MS"), "customer_id": [1, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6],
    "region": ["North", "West", "East"] * 4, "quantity": [1, 2, 3, 4] * 3, "unit_price": [5.5, 6.1, 7.2, 8.3, 9.4, 1.5, 2.6, 3.7, 4.4, 5.1, 6.6, 7.7]}))
TELECOM = profile_dataframe(pd.DataFrame({
    "customer_id": range(9), "tenure_months": range(3, 12), "monthly_charges": [20.5, 30.1, 40.2] * 3,
    "internet_service": ["Fiber", "DSL", "No internet"] * 3, "contract": ["Two year", "One year", "Monthly"] * 3, "churn": ["Yes", "No", "No"] * 3}))


@pytest.mark.parametrize("question, profile, part", [
    ("which region has the second highest sales", SALES, "= 2"),
    ("what is the biggest single order", SALES, "MAX(quantity * unit_price)"),
    ("average number of items per order", SALES, "SUM(quantity) * 1.0 / COUNT(DISTINCT order_id)"),
    ("how many orders on weekends", SALES, "dayofweek(order_date) IN (0, 6)"),
    ("which day of the week has the most sales", SALES, "dayname(order_date)"),
    ("how many customers ordered more than 2 times", SALES, "HAVING COUNT(DISTINCT order_id) > 2"),
    ("how many customers spent more than 50", SALES, "HAVING SUM(quantity * unit_price) > 50"),
    ("how much more did we sell in 2024 than in 2023", SALES, "AS difference"),
    ("how many customers don't have internet", TELECOM, "'No internet'"),
    ("average monthly charges of people who stayed", TELECOM, "<> 'yes'"),
    ("how long do customers usually stay with us", TELECOM, "AVG(tenure_months)"),
])
def test_shapes_that_used_to_be_answered_wrongly(question, profile, part):
    out = sql(question, profile)
    assert part in out["sql"] and not out["notes"], out
    import duckdb
    con = duckdb.connect()
    con.register("t", _frame(profile))
    con.execute(out["sql"])  # it runs


def _frame(profile):
    kinds = {"numeric": 1.5, "identifier": 1, "datetime": pd.Timestamp("2024-01-06")}
    return pd.DataFrame({c["name"]: [kinds.get(c["semantic_type"], "x")] for c in profile["column_profiles"]})


@pytest.mark.parametrize("question, profile, warning", [
    ("how many customers are not on a paper bill", TELECOM, "does not exclude anything"),
    ("how many new customers did we get", SALES, "which ones are \"new\""),
    ("sales in december 2026", SALES, "it has nothing for december 2026"),
    ("how many orders 2 weeks ago", SALES, "was not applied"),
])
def test_what_the_sql_does_not_do_is_said(question, profile, warning):
    assert any(warning in n for n in sql(question, profile)["notes"])


def test_a_number_condition_is_not_a_missing_difference():
    assert not sql("how many customers have tenure less than 5 months", TELECOM)["notes"]


@pytest.mark.parametrize("question, profile, part", [
    ("hey can you quickly tell me roughly how many orders we received altogether", SALES, "COUNT(DISTINCT order_id)"),
    ("give me the number of orders placed by our shoppers", SALES, "COUNT(DISTINCT order_id)"),
    ("which area brings in the least revenue", SALES, "GROUP BY region"),
    ("sales not including west please", SALES, "region <> 'West'"),
    ("which month was strongest", SALES, "AS revenue"),
    ("how many subscribers do we currently have on fiber, i mean in total", TELECOM, "internet_service = 'Fiber'"),
    ("what does a typical customer pay each month", TELECOM, "AVG(monthly_charges)"),
    ("what is the longest time any customer has been with us in months", TELECOM, "MAX(tenure_months)"),
    ("name the student with the best maths score", CLASS, "SELECT student_name"),
    ("how many kids are in section A", CLASS, "section = 'A'"),
])
def test_chatty_wording_is_answered_without_a_warning(question, profile, part):
    out = sql(question, profile)
    assert part in out["sql"] and not out["notes"], out


@pytest.mark.parametrize("word", ["profit", "late", "early", "cricket", "online", "refund", "delivered", "family", "city", "age"])
def test_words_that_could_name_data_are_still_reported(word):
    assert word in not_understood(f"hey how many {word} orders did we roughly get", SALES)


STEPS = pd.DataFrame({
    "order_id": range(10), "order_date": pd.date_range("2024-01-01", periods=10), "customer_id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
    "region": ["North"] * 6 + ["West"] * 4, "category": ["Toys", "Toys", "Toys", "Toys", "Books", "Books", "Books", "Books", "Books", "Toys"],
    "payment": ["UPI", "UPI", "UPI", "Card", "Card", "Card", "UPI", "UPI", "Card", "Card"],
    "quantity": [1, 1, 1, 1, 2, 1, 5, 5, 5, 9], "unit_price": [2.51, 2.52, 2.53, 2.54, 2.55, 2.56, 10.51, 10.52, 10.53, 10.54]})


@pytest.mark.parametrize("question, row", [  # West has the most revenue, North the most orders
    ("in the region with the highest revenue, which category sells the most units", ("Books", "West", 15)),
    ("which category sells the most units in our best region", ("Books", "West", 15)),
    ("how many orders came from the region with the most orders", ("North", 6)),
    ("average quantity in the region with the second highest revenue", ("North", 1.17)),
])
def test_two_steps(question, row):
    import duckdb
    profile = profile_dataframe(STEPS)
    out = sql(question, profile)
    con = duckdb.connect()
    con.register("t", STEPS)
    assert con.execute(out["sql"]).fetchone() == row and not out["notes"], out


def test_a_share_inside_the_best_group():
    import duckdb
    out = sql("what percentage of orders in our best region are paid by UPI", profile_dataframe(STEPS))
    con = duckdb.connect()
    con.register("t", STEPS)
    row = con.execute(out["sql"]).fetchdf().iloc[0]
    assert (row["payment"], row["percent_of_total"], row["region"]) == ("UPI", 50.0, "West") and not out["notes"]


def test_a_second_step_that_cannot_be_done_is_said():
    out = sql("average quantity in our best warehouse", profile_dataframe(STEPS))
    assert out["notes"]


def test_revenue_without_any_amount_is_not_a_row_count_in_disguise():
    out = sql("which section has the highest revenue", CLASS)
    assert any("no price or amount" in n for n in out["notes"])


def test_two_steps_in_hinglish():
    said = to_english("sabse zyada revenue wale region me kaunsi category sabse zyada bikti hai")
    assert said.startswith("in the region with the highest revenue, which category has")
    assert "first_step" in sql(said, profile_dataframe(STEPS))["sql"]
    assert "first_step" not in sql(to_english("sabse zyada bikri kaunse region me hui"), profile_dataframe(STEPS))["sql"]
