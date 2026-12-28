"""UnitPrice, customerID and invoiceno work like unit_price, customer_id and invoice_no, as in many public datasets."""
import json
import re

import duckdb
import numpy as np
import pandas as pd
import pytest

from app.rag.chunking import infer_metrics
from app.services import data_engine, pandas_code
from app.services.data_engine import safe_column_names
from app.services.profiling import profile_dataframe
from app.sql.generator import rule_based_sql

R = np.random.default_rng(5)
N = 600
RETAIL = pd.DataFrame({
    "InvoiceNo": 536365 + np.arange(N) // 3, "StockCode": R.choice(["85123A", "71053", "84406B"], N), "Quantity": R.integers(1, 9, N),
    "InvoiceDate": pd.date_range("2011-01-01", periods=N, freq="12h").strftime("%Y-%m-%d %H:%M"), "UnitPrice": R.uniform(1, 9, N).round(2),
    "CustomerID": R.integers(12000, 12200, N), "Country": R.choice(["France", "Spain", "Italy"], N)})
TELCO = pd.DataFrame({"customerID": [f"{i:04d}-AB" for i in range(N)], "tenure": R.integers(1, 72, N), "PaymentMethod": R.choice(["Card", "Check", "Cash"], N),
                      "MonthlyCharges": R.uniform(20, 90, N).round(2), "Churn": R.choice(["Yes", "No"], N)})
HOUSE = pd.DataFrame({"SalePrice": R.integers(90000, 400000, N), "YearBuilt": R.integers(1900, 2010, N), "SibSp": R.integers(0, 3, N), "Total Area": R.integers(500, 900, N)})


def test_names():
    said = ["UnitPrice", "customerID", "InvoiceNo", "unitprice", "CUSTOMERID", "invoiceno", "orderdate", "Q1Sales", "HTMLCode", "SalePrice"]
    assert [safe_column_names([n])[0] for n in said] == ["Unit_Price", "customer_ID", "Invoice_No", "unit_price", "CUSTOMER_ID", "invoice_no", "order_date", "Q1_Sales", "HTML_Code", "Sale_Price"]
    same = ["unit_price", "pH", "IDs", "tenure", "Pclass", "PRICE", "region_PayPal", "username", "latitude", "paid", "mean", "candidate", "piano"]
    assert safe_column_names(same) == same
    assert safe_column_names(["UnitPrice", "unit_price"]) == ["Unit_Price", "unit_price_2"]
    once = safe_column_names(said)
    assert safe_column_names(once) == once


def load(df, tmp_path):
    f = tmp_path / "file.csv"
    df.to_csv(f, index=False)
    out = data_engine.read_file(f)
    return out, {**profile_dataframe(out), "original_names": out.attrs["original_names"]}


@pytest.mark.parametrize("df, question, gold", [
    (RETAIL, "revenue by country", "SELECT Country, SUM(Quantity * UnitPrice) FROM raw GROUP BY 1"),
    (RETAIL, "average unit price by country", "SELECT Country, AVG(UnitPrice) FROM raw GROUP BY 1"),
    (RETAIL, "average unitprice by country", "SELECT Country, AVG(UnitPrice) FROM raw GROUP BY 1"),
    (RETAIL, "average UnitPrice by country", "SELECT Country, AVG(UnitPrice) FROM raw GROUP BY 1"),
    (RETAIL, "how many orders", "SELECT COUNT(DISTINCT InvoiceNo) FROM raw"),
    (RETAIL, "how many customers", "SELECT COUNT(DISTINCT CustomerID) FROM raw"),
    (RETAIL, "average order value", "SELECT SUM(Quantity * UnitPrice) / COUNT(DISTINCT InvoiceNo) FROM raw"),
    (RETAIL, "revenue in march 2011", "SELECT SUM(Quantity * UnitPrice) FROM raw WHERE InvoiceDate LIKE '2011-03%'"),
    (TELCO, "average monthly charges by payment method", "SELECT PaymentMethod, AVG(MonthlyCharges) FROM raw GROUP BY 1"),
    (TELCO, "average monthlycharges by paymentmethod", "SELECT PaymentMethod, AVG(MonthlyCharges) FROM raw GROUP BY 1"),
    (TELCO, "churn rate by payment method", "SELECT PaymentMethod, AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0 END) FROM raw GROUP BY 1"),
    (TELCO, "average monthly charges for tenure above 12", "SELECT AVG(MonthlyCharges) FROM raw WHERE tenure > 12"),
    (HOUSE, "average sale price", "SELECT AVG(SalePrice) FROM raw"),
    (HOUSE, "average sale price by sibsp", "SELECT SibSp, AVG(SalePrice) FROM raw GROUP BY 1"),
    (HOUSE, "average total area", 'SELECT AVG("Total Area") FROM raw'),
    (HOUSE, "average year built", "SELECT AVG(YearBuilt) FROM raw"),
])
def test_answers_and_code(tmp_path, monkeypatch, df, question, gold):
    clean, profile = load(df, tmp_path)
    out = rule_based_sql(question, "t", profile)
    con = duckdb.connect()
    con.register("t", clean)
    con.register("raw", df)

    def rows(found):
        return sorted(tuple(float(v) if isinstance(v, (int, float, np.number)) or hasattr(v, "quantize") else str(v) for v in r) for r in found)

    def alike(got):
        return len(got) == len(want) and all(x == y if isinstance(x, str) else abs(x - y) < 0.011 for r, w in zip(got, want) for x, y in zip(r, w, strict=True))
    want = rows(con.execute(gold).fetchall())
    assert alike(rows(con.execute(out["sql"]).fetchall())), out["sql"]
    assert not out["notes"], out["notes"]
    monkeypatch.chdir(tmp_path)
    scope: dict = {}
    code = pandas_code.from_sql(out["sql"], "t", "file.csv", profile)
    exec(code.split("# Chart")[0], scope)  # our own code, on the file as the person has it
    assert alike(rows(scope["result"].itertuples(index=False))), code


def test_an_invoice_number_is_not_a_number():
    kinds = {c["name"]: c["semantic_type"] for c in profile_dataframe(RETAIL.rename(columns={"InvoiceNo": "Invoice_No", "CustomerID": "Customer_ID"}))["column_profiles"]}
    assert kinds["Invoice_No"] == kinds["Customer_ID"] == "identifier"
    small = profile_dataframe(pd.DataFrame({"order_number": R.integers(1, 30, N)}))["column_profiles"][0]
    assert small["semantic_type"] == "numeric"  # the customer's 3rd order, not the order's name


def test_a_dataset_loaded_before_still_finds_its_price():
    cols = [{"name": n, "semantic_type": "numeric"} for n in ("Quantity", "UnitPrice")]
    assert infer_metrics("t", cols)[0]["sql"] == "SUM(Quantity * UnitPrice)"


def test_in_chat(client):
    d = client.post("/api/datasets/upload", files={"file": ("online_retail_test.csv", RETAIL.to_csv(index=False).encode(), "text/csv")}).json()
    try:
        def say(text):
            raw = client.post("/api/autopilot/message", json={"text": text, "model": "builtin", "dataset_id": d["id"]}).text
            return [e for e in map(json.loads, raw.splitlines()) if e["type"] == "message"][-1]["text"]
        assert f"{RETAIL.UnitPrice.std():.4g}" in say("describe UnitPrice")
        assert "Unit_Price" in say("histogram of unitprice")
        assert "'UnitPrice': 'Unit_Price'" in say("python code for average unit price by country")
        assert re.search(r"copy", say("rename UnitPrice to cost"))
    finally:
        for x in client.get("/api/datasets").json():
            if x["file_name"].startswith("online_retail_test"):
                client.delete(f"/api/datasets/{x['id']}")
