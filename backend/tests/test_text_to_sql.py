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

    with SessionLocal() as db:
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

    with SessionLocal() as db:
        ds = db.get(Dataset, request.getfixturevalue(fixture)["id"])
    out = safe_execute(None, ds, rule_based_sql(question, ds.table_name, ds.profile)["sql"])
    assert out["ok"], out["errors"]
    assert out["result"]["columns"] == columns


@pytest.mark.parametrize("question, expected", [
    ("What percentage of total revenue comes from the West region?", [["West", 33.5]]),
    ("What share of revenue does each region have?", [["West", 33.5], ["South", 24.5], ["North", 22.5], ["East", 19.5]]),
])
def test_share_uses_the_total_over_every_group(client, retail, question, expected):
    ds = client.get(f"/api/datasets/{retail['id']}").json()
    from app.sql.generator import rule_based_sql
    out = client.post(f"/api/datasets/{retail['id']}/sql",
                      json={"sql": rule_based_sql(question, ds["table_name"], ds["profile"])["sql"]}).json()
    assert out["ok"], out["errors"]
    assert [[r[0], r[-1]] for r in out["result"]["rows"]] == expected


def test_two_step_question_is_answered_or_flagged(client, retail):
    from app.sql.generator import rule_based_sql
    ds = client.get(f"/api/datasets/{retail['id']}").json()
    ask = lambda q: rule_based_sql(q, ds["table_name"], ds["profile"])  # noqa: E731
    out = ask("In the region with the highest revenue, which product category sells the most units?")
    assert "first_step" in out["sql"] and not out["notes"]
    out = ask("In the warehouse with the highest revenue, which product category sells the most units?")
    assert any("two steps" in n for n in out["notes"])


def test_words_inside_other_words_and_true_false_columns(tmp_path):
    import duckdb
    import pandas as pd
    from app.services.profiling import profile_dataframe
    from app.sql.generator import rule_based_sql
    people = pd.DataFrame({"survived": [1, 0, 1, 0] * 5, "sex": ["male", "female"] * 10, "age": range(20, 40),
                           "fare": [10.0, 20.0, 30.0, 40.0] * 5, "alone": [True, False, True, True] * 5})
    profile, con = profile_dataframe(people), duckdb.connect()
    con.register("people", people)
    ask = lambda q: con.execute(rule_based_sql(q, "people", profile)["sql"]).fetchall()  # noqa: E731
    assert ask("What is the average fare?") == [(25.0,)]                    # not the age column
    assert ask("How many people were travelling alone?")[0][-1] == 15       # 'true' and 'True' are the same value
    assert ask("What was the survival rate for males?")[0][-1] == 1.0
    assert rule_based_sql("What is the refund rate?", "people", profile)["notes"]
