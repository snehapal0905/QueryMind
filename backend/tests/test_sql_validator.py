import pytest

from app.sql.validator import validate_sql

SCHEMA = {"retail_sales": ["region", "quantity", "unit_price", "order_date"]}


@pytest.mark.parametrize("sql", [
    "SELECT region, SUM(quantity * unit_price) AS revenue FROM retail_sales GROUP BY region ORDER BY revenue DESC",
    "WITH m AS (SELECT date_trunc('month', order_date) AS month, SUM(quantity) AS q FROM retail_sales GROUP BY 1) "
    "SELECT month, q FROM m ORDER BY q DESC",
    "SELECT r.region FROM retail_sales r",
])
def test_allows_read_only_queries(sql):
    assert validate_sql(sql, SCHEMA).ok


@pytest.mark.parametrize("sql, message", [
    ("DROP TABLE retail_sales", "read-only"),
    ("DELETE FROM retail_sales", "read-only"),
    ("SELECT 1; DELETE FROM retail_sales", "single SQL statement"),
    ("SELECT * FROM read_csv('C:/secrets.csv')", "not allowed"),
    ("SELECT getenv('HOME')", "not allowed"),
    ("SELECT * FROM users", "Unknown table"),
    ("SELECT revenue FROM retail_sales", "Unknown column 'revenue'"),
    ("COPY retail_sales TO 'out.csv'", "read-only"),
    ("ATTACH 'other.db' AS o", "read-only"),
])
def test_blocks_unsafe_or_invalid_queries(sql, message):
    result = validate_sql(sql, SCHEMA)
    assert not result.ok
    assert any(message in e for e in result.errors)
