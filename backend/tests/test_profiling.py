import pandas as pd

from app.services.profiling import profile_dataframe


def test_semantic_types_and_missing_values():
    df = pd.DataFrame({
        "order_id": range(100),
        "customer_id": [i % 10 for i in range(100)],
        "region": ["North", "South", "East", "West"] * 25,
        "amount": [float(i) for i in range(100)],
        "churn": ["Yes", "No"] * 50,
        "order_date": pd.date_range("2024-01-01", periods=100),
    })
    df.loc[:9, "amount"] = None
    prof = profile_dataframe(df)
    types = {c["name"]: c["semantic_type"] for c in prof["column_profiles"]}
    assert types == {"order_id": "identifier", "customer_id": "identifier", "region": "categorical",
                     "amount": "numeric", "churn": "boolean", "order_date": "datetime"}
    amount = next(c for c in prof["column_profiles"] if c["name"] == "amount")
    assert amount["missing_pct"] == 10.0
    assert prof["rows"] == 100
