"""Why a number changed, dashboards with filters, and the shareable report."""
import numpy as np
import pandas as pd
import pytest

from app.database import SessionLocal
from app.ml import change
from app.services import datasets


@pytest.fixture(scope="module")
def shop(client, tmp_path_factory):
    """Two months of orders. In February the North region halves; nothing else changes."""
    rng = np.random.default_rng(3)
    days = pd.date_range("2025-01-01", "2025-02-28")
    n = 6000
    df = pd.DataFrame({"order_id": range(n), "order_date": rng.choice(days, n), "region": rng.choice(["North", "South", "East"], n),
                       "colour": rng.choice(["red", "blue"], n), "revenue": rng.gamma(20, 5, n).round(2)})
    df = df[~((df.region == "North") & (df.order_date >= "2025-02-01") & (rng.random(n) < .5))]
    path = tmp_path_factory.mktemp("shop") / "shop.csv"
    df.to_csv(path, index=False)
    with SessionLocal() as db:
        yield datasets.dataset_summary(datasets.ingest_file(db, path, "shop.csv")), df


def test_the_planted_cause_is_named_and_the_innocent_column_is_not(client, shop):
    from app import tools
    ds, df = shop
    with SessionLocal() as db:
        r = tools.call(tools.ToolContext(db), "explain_change", {"dataset": ds["table_name"], "measure": "revenue", "a": "2025-01", "b": "2025-02"})
    month = df.order_date.dt.month
    assert r["change"] == pytest.approx(df.revenue[month == 2].sum() - df.revenue[month == 1].sum(), rel=1e-6)
    assert "North" in r["verdict"] and "colour" not in r["verdict"]


def test_filters_are_values_never_sql(client, shop):
    ds, df = shop
    d = client.post("/api/dashboards", json={"name": "Shop", "dataset": str(ds["id"])}).json()
    url = f"/api/dashboards/{d['id']}/data"
    everything = client.post(url, json={}).json()
    north = client.post(url, json={"filters": {"region": ["North"]}}).json()
    total = lambda r: next(t["value"] for t in r["tiles"] if t["title"] == "Revenue")  # noqa: E731
    assert total(everything) == pytest.approx(df.revenue.sum(), rel=1e-6)
    assert total(north) == pytest.approx(df.revenue[df.region == "North"].sum(), rel=1e-6)
    nasty = client.post(url, json={"filters": {"region": ["x' OR 1=1 --"]}})
    assert nasty.status_code == 200 and not total(nasty.json())


def test_report_escapes_the_data_and_loads_nothing(client):
    rows = "product,price\n" + "".join(f"{'<script>alert(1)</script>' if i % 2 else 'plain'},{i % 9 + (i % 2) * 20}\n" for i in range(200))
    ds = client.post("/api/datasets/upload", files={"file": ("evil.csv", rows.encode())}).json()
    html = client.get(f"/api/datasets/{ds['id']}/report").text
    assert "<script>alert(1)" not in html and "&lt;script&gt;" in html
    assert "src=\"http" not in html and "Content-Security-Policy" in html
    client.delete(f"/api/datasets/{ds['id']}")


@pytest.mark.parametrize("text", ["total revenue by region", "how many orders in february", "which colour sells most"])
def test_ordinary_questions_are_not_taken_for_change_questions(text):
    cols = [{"name": "order_date", "semantic_type": "datetime"}, {"name": "revenue", "semantic_type": "numeric"}, {"name": "region", "semantic_type": "categorical"}]
    assert not change.parse(text, "shop", cols)
