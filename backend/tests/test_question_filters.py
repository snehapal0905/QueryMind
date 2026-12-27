"""Filters, time windows and rankings, checked by comparing results with hand-written SQL."""
import pytest

REV = "ROUND(SUM(quantity*unit_price*(1-discount)), 2)"
Y24 = "order_date >= DATE '2024-01-01' AND order_date < DATE '2025-01-01'"
GOLD = [
    ("retail", "What is the revenue in 2024?", f"SELECT {REV} FROM retail_sales WHERE {Y24}"),
    ("retail", "Monthly revenue in 2024",
     f"SELECT date_trunc('month', order_date), {REV} FROM retail_sales WHERE {Y24} GROUP BY 1 ORDER BY 1"),
    ("retail", "revenue in March 2023 by region",
     f"SELECT region, {REV} FROM retail_sales WHERE order_date >= DATE '2023-03-01' AND order_date < DATE '2023-04-01' "
     "GROUP BY 1 ORDER BY 2 DESC"),
    ("retail", "Total sales in Q4 2023",
     f"SELECT {REV} FROM retail_sales WHERE order_date >= DATE '2023-10-01' AND order_date < DATE '2024-01-01'"),
    ("retail", "Compare revenue 2023 vs 2024",
     f"SELECT date_trunc('year', order_date), {REV} FROM retail_sales GROUP BY 1 ORDER BY 1"),
    ("retail", "orders since 2024", f"SELECT COUNT(DISTINCT order_id) FROM retail_sales WHERE {Y24}"),
    ("retail", "revenue in the last 3 months",
     f"SELECT {REV} FROM retail_sales WHERE order_date > (SELECT MAX(order_date) FROM retail_sales) - INTERVAL 3 MONTH"),
    ("retail", "Top 10 customers by revenue",
     f"SELECT customer_id, {REV} FROM retail_sales GROUP BY 1 ORDER BY 2 DESC LIMIT 10"),
    ("retail", "Which 5 products sold the most units?",
     "SELECT product_category, SUM(quantity) FROM retail_sales GROUP BY 1 ORDER BY 2 DESC LIMIT 5"),
    ("retail", "Revenue for North and South by product category",
     f"SELECT product_category, {REV} FROM retail_sales WHERE region IN ('North','South') GROUP BY 1 ORDER BY 2 DESC"),
    ("retail", "Revenue by product category excluding Electronics",
     f"SELECT product_category, {REV} FROM retail_sales WHERE product_category <> 'Electronics' GROUP BY 1 ORDER BY 2 DESC"),
    ("retail", "How many orders with unit price above 100?",
     "SELECT COUNT(DISTINCT order_id) FROM retail_sales WHERE unit_price > 100"),
    ("retail", "Which product categories have revenue over 500,000?",
     f"SELECT product_category, {REV} FROM retail_sales GROUP BY 1 HAVING {REV} > 500000 ORDER BY 2 DESC"),
    ("churn", "average monthly charges for customers with tenure over 12 months",
     "SELECT ROUND(AVG(monthly_charges), 2) FROM customer_churn WHERE tenure_months > 12"),
    ("churn", "How many customers have at least 3 support tickets?",
     "SELECT COUNT(DISTINCT customer_id) FROM customer_churn WHERE support_tickets >= 3"),
    ("churn", "Churn rate by contract for customers with fewer than 6 tenure months",
     "SELECT contract, ROUND(AVG(CASE WHEN churn='Yes' THEN 1.0 ELSE 0 END), 4) FROM customer_churn "
     "WHERE tenure_months < 6 GROUP BY 1 ORDER BY 2 DESC"),
]


def _dataset(info):
    from app.database import SessionLocal
    from app.database.models import Dataset
    with SessionLocal() as db:  # an unclosed session keeps a pooled connection
        return db.get(Dataset, info["id"])


def _ask(info, question):
    from app.sql.executor import safe_execute
    from app.sql.generator import rule_based_sql
    ds = _dataset(info)
    gen = rule_based_sql(question, ds.table_name, ds.profile)
    out = safe_execute(None, ds, gen["sql"])
    assert out["ok"], (gen["sql"], out["errors"])
    return gen, out["result"]


@pytest.mark.parametrize("fixture, question, gold", GOLD)
def test_same_result_as_gold_sql(request, fixture, question, gold):
    from app.sql.executor import safe_execute
    info = request.getfixturevalue(fixture)
    expected = safe_execute(None, _dataset(info), gold)
    assert expected["ok"], expected["errors"]
    gen, result = _ask(info, question)
    # rows with equal measures may come back in any order
    assert sorted(result["rows"], key=str) == sorted(expected["result"]["rows"], key=str), gen["sql"]


@pytest.mark.parametrize("fixture, question, text", [
    ("retail", "hello", "could not match"),
    ("churn", "How many customers joined in 2024?", "no date column"),
    ("retail", "revenue where weight above 5", "was not applied"),
])
def test_unsupported_parts_are_reported(request, fixture, question, text):
    gen, _ = _ask(request.getfixturevalue(fixture), question)
    assert any(text in n for n in gen["notes"])


@pytest.mark.parametrize("question, grain, horizon", [
    ("Predict next 3 months revenue", "month", 3), ("forecast sales for the next two quarters", "quarter", 2),
    ("What will revenue be next month?", "month", 1), ("predict revenue for next year", "month", 12),
    ("forecast orders for the next 14 days", "day", 14),
])
def test_forecast_questions_reach_the_forecaster(retail, question, grain, horizon):
    from app.agents.planner import rule_plan
    from app.ml.task_detection import forecast_spec
    ds = _dataset(retail)
    assert "forecasting" in rule_plan(question, ds.profile)["tasks"]
    spec = forecast_spec(question, ds.table_name, ds.profile)
    assert (spec["grain"], spec["horizon"]) == (grain, horizon)


def test_likely_to_leave_is_about_churn(churn):
    from app.agents.planner import rule_plan
    profile = _dataset(churn).profile
    assert rule_plan("Which customers are most likely to leave, by contract?", profile)["tasks"] == ["sql"]
    plan = rule_plan("Which customers are likely to leave given their contract?", profile)
    assert (plan["tasks"], plan["target"]) == (["prediction"], "churn")


def test_messy_file_works_end_to_end_and_is_fully_deleted(client):
    from app.config import settings
    header = "Order Date;Total Sales ($);Store-Name;Café;Returned?;order;2024 Goal"
    rows = [f"2024-{i % 12 + 1:02d}-{i % 27 + 1:02d};{100 + i % 40};{'North' if i % 3 else 'South'} Hub;"
            f"{'Málaga' if i % 2 else 'Köln'};{'Yes' if i % 5 == 0 else 'No'};{i};{i % 17}" for i in range(300)]
    body = "\n".join([header, *rows]).encode("cp1252")
    ds = client.post("/api/datasets/upload", files={"file": ("order.csv", body)}).json()
    names = [c["name"] for c in client.get(f"/api/datasets/{ds['id']}").json()["profile"]["column_profiles"]]
    assert names == ["Order_Date", "Total_Sales", "Store_Name", "Café", "Returned", "order_", "c_2024_Goal"]
    for question in ("total sales by store name", "sales by café", "Analyze this dataset and give me insights",
                     "total order"):
        res = client.post("/api/agent/run", json={"dataset_id": ds["id"], "question": question}).json()
        assert res["status"] == "completed" and res["sql"]["final"], (question, res["trace"][-1])
    client.delete(f"/api/datasets/{ds['id']}")
    assert not list(settings.uploads_dir.rglob(f"{ds['id']}_*"))
