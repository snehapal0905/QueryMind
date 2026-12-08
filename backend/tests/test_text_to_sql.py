import pytest

QUESTIONS = [
    ("Which region has the highest revenue?", "region", 4),
    ("What are the top 3 product categories by sales?", "product_category", 3),
    ("What is the average transaction value?", "avg_order_value", 1),
    ("how many customers per customer segment", "customer_segment", 4),
]


@pytest.mark.parametrize("question, expected_col, rows", QUESTIONS)
def test_rule_based_sql_answers_common_questions(client, retail, question, expected_col, rows):
    from app.database import SessionLocal
    from app.database.models import Dataset
    from app.sql.executor import safe_execute
    from app.sql.generator import rule_based_sql

    db = SessionLocal()
    ds = db.get(Dataset, retail["id"])
    gen = rule_based_sql(question, ds.table_name, ds.profile)
    out = safe_execute(None, ds, gen["sql"])
    assert out["ok"], out["errors"]
    assert expected_col in out["result"]["columns"]
    assert out["result"]["row_count"] == rows


# Exact output columns: dimensions in the order the question names them, then the measure.
SHAPES = [
    ("retail", "Revenue by region and customer segment", ["region", "customer_segment", "revenue"]),
    ("churn", "Average tenure months by churn", ["churn", "avg_tenure_months"]),
    ("churn", "Churn rate for senior citizens vs others", ["senior_citizen", "churn_rate"]),
    ("churn", "Which customers are most likely to leave, by contract?", ["contract", "churn_rate"]),
]


@pytest.mark.parametrize("fixture, question, columns", SHAPES)
def test_rule_based_sql_output_shape(request, fixture, question, columns):
    from app.database import SessionLocal
    from app.database.models import Dataset
    from app.sql.executor import safe_execute
    from app.sql.generator import rule_based_sql

    ds = SessionLocal().get(Dataset, request.getfixturevalue(fixture)["id"])
    out = safe_execute(None, ds, rule_based_sql(question, ds.table_name, ds.profile)["sql"])
    assert out["ok"], out["errors"]
    assert out["result"]["columns"] == columns
