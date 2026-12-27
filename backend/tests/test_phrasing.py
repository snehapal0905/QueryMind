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
