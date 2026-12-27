"""Short follow-ups change one part of the previous question. Anything that stands on its own is left alone."""
import json

import pandas as pd
import pytest

from app.agents.followup import merge, suggest
from app.services.profiling import profile_dataframe
from app.sql.generator import rule_based_sql

SHOP = profile_dataframe(pd.DataFrame({
    "order_id": range(12), "order_date": pd.date_range("2023-10-01", periods=12, freq="MS"), "customer_id": [1, 1, 2, 2, 3, 3] * 2,
    "region": ["North", "West", "East"] * 4, "product_category": ["Toys", "Books"] * 6, "quantity": [1, 2, 3, 4] * 3,
    "unit_price": [5.5, 6.1, 7.2, 8.3, 9.4, 1.5, 2.6, 3.7, 4.4, 5.1, 6.6, 7.7], "returned": ["Yes", "No"] * 6}))


@pytest.mark.parametrize("before, said, after", [
    ("revenue by region", "what about 2024", "revenue by region in 2024"),
    ("revenue by region in 2023", "and 2024?", "revenue by region in 2024"),
    ("revenue in march 2024", "and april 2024", "revenue in april 2024"),
    ("revenue by region", "last 3 months", "revenue by region last 3 months"),
    ("revenue by region", "by month", "revenue by month"),
    ("revenue by region", "category wise", "revenue by category"),
    ("which region has the highest revenue", "by category", "revenue by category"),
    ("revenue by region", "only toys", "revenue by region for Toys"),
    ("revenue by region for Toys", "now for books", "revenue by region for Books"),
    ("revenue by region", "excluding toys", "revenue by region excluding Toys"),
    ("revenue by region", "aur 2023 me", "revenue by region in 2023"),
    ("total revenue by region", "average instead", "average revenue by region"),
    ("revenue by region", "what about orders", "number of orders by region"),
    ("how many orders in 2024", "and customers", "number of customers in 2024"),
    ("revenue by region", "top 2", "top 2 revenue by region"),
    ("revenue by region", "but only toys in 2024", "revenue by region in 2024 for Toys"),
    ("revenue by region", "what about mumbai", "revenue by region for mumbai"),
    ("revenue by region", "how much did it grow in 2024?", "how much did revenue grow in 2024"),
    ("average unit price by region", "why?", "what drives unit price"),
    ("histogram of unit price", "only for the north region", "histogram of unit price for North"),
    ("histogram of unit price for North", "now by region", "histogram of unit price by region"),
    ("revenue by category for the west region", "by region", "revenue by region"),
    ("anova of quantity by region", "by category", "anova of quantity by category"),
    ("forecast revenue", "for the north region", "forecast revenue for North"),
    ("forecast revenue for North", "next 6 months", "forecast revenue for North for the next 6 months"),
    ("forecast revenue for the next 6 months", "and for the next 2 quarters", "forecast revenue for the next 2 quarters"),
    ("revenue by region in 2024", "and unit price by category", "unit price in 2024 by category"),
])
def test_one_part_changes(before, said, after):
    assert merge(before, said, SHOP) == after


@pytest.mark.parametrize("said", [
    "how many customers", "which region has the lowest revenue", "revenue", "monthly revenue", "average unit price", "top 5 products", "hello",
    "and which category sells most", "make a dashboard", "thanks", "check my data for problems", "", "?",
    "compare toys and books", "delete this dataset", "returned rate by region",
])
def test_a_message_of_its_own_is_left_alone(said):
    assert merge("revenue by region in 2024", said, SHOP) is None


def test_in_a_chat(client, retail, churn):
    session = None

    def say(text):
        nonlocal session
        r = client.post("/api/autopilot/message", json={"text": text, "model": "builtin", "session_id": session, "dataset_id": churn["id"]})
        events = [json.loads(x) for x in r.text.splitlines()]
        session = events[-1]["session_id"]
        return [e for e in events if e["type"] == "message"][-1]["text"], next((e for e in events if e["type"] == "tool_result"), None)
    say("revenue by region in retail sales")
    text, result = say("only electronics")
    assert "for Electronics" in text and "product_category = 'Electronics'" in result["result"]["sql"]  # still the same dataset
    text, result = say("and in 2024")
    assert "'Electronics'" in result["result"]["sql"] and "2024-01-01" in result["result"]["sql"]
    text, _ = say("churn rate by contract")
    assert "Month-to-month" in text and "Electronics" not in text


@pytest.mark.parametrize("question", ["revenue by region", "total revenue", "revenue by month", "how many orders in 2024 for Toys", "average unit price by product category"])
def test_suggestions_can_all_be_answered(question):
    ideas = suggest(question, "t", SHOP)
    assert 1 <= len(ideas) <= 3
    for idea in ideas:
        out = rule_based_sql(merge(question, idea, SHOP) or idea, "t", SHOP)
        assert not out["notes"] and out["sql"] != rule_based_sql(question, "t", SHOP)["sql"]


def test_follow_ups_to_plots_tests_and_forecasts(client, retail):
    session = None

    def say(text, fresh=False):
        nonlocal session
        r = client.post("/api/autopilot/message", json={"text": text, "model": "builtin", "session_id": None if fresh else session, "dataset_id": retail["id"]})
        events = [json.loads(x) for x in r.text.splitlines()]
        session = events[-1]["session_id"]
        return [e for e in events if e["type"] == "message"][-1]["text"], next((e for e in events if e["type"] == "tool_call"), {})
    say("histogram of unit price", True)
    text, call = say("only for north region")
    assert call["name"] == "plot" and "'North'" in call["args"]["where"] and "Histogram of unit price for North" in text
    text, call = say("and for the south region")
    assert "'South'" in call["args"]["where"] and "North" not in call["args"]["where"]
    say("anova of quantity by region", True)
    assert say("by payment method")[1]["args"]["by"] == "payment_method"
    say("forecast revenue", True)
    assert "region is North" in say("for the north region")[0]
    text, _ = say("next 6 months")
    assert "region is North" in text and "June 2025" in text


def test_a_filter_a_tool_cannot_use_is_said(client, retail):
    def say(text):
        r = client.post("/api/autopilot/message", json={"text": text, "model": "builtin", "dataset_id": retail["id"]})
        return [e for e in map(json.loads, r.text.splitlines()) if e["type"] == "message"][-1]["text"]
    assert "region is North" in say("what drives revenue in the north region") and "not applied" in say("check data quality problems in the north region")
    assert "\"toys\"" in say("find outliers in unit price for toys")
    for fine in ("find outliers in unit price", "z score of unit price", "chi square test of independence between region and payment method",
                 "segment customers into 3 groups by quantity", "scatter plot of quantity vs unit price for card payments"):
        assert "did not find" not in say(fine) and "not applied" not in say(fine), fine
    assert "not applied" not in say("why did revenue fall in june 2024") and "not applied" not in say("what drives revenue")
