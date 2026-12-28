"""Questions over several linked files, against hand-written SQL."""
import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from app.agents import autopilot
from app.agents.autopilot import AgentSession
from app.database import SessionLocal
from app.services import datasets
from app.sql import joined

r = np.random.default_rng(1)
FILES = {
    "zorders": pd.DataFrame({"order_id": range(1000), "customer_id": r.integers(1, 101, 1000), "product_id": r.integers(1, 21, 1000), "quantity": r.integers(1, 6, 1000),
                             "order_date": pd.Timestamp("2023-01-01") + pd.to_timedelta(r.integers(0, 730, 1000), unit="D")}),
    "zcustomers": pd.DataFrame({"customer_id": range(1, 98), "customer_name": [f"Cust {i}" for i in range(1, 98)], "city": r.choice(["Delhi", "Mumbai", "Pune"], 97),
                                "age": r.integers(18, 70, 97)}),  # 98, 99 and 100 have no row here
    "zproducts": pd.DataFrame({"product_id": range(1, 21), "name": [f"Prod {i}" for i in range(1, 21)], "category": r.choice(["Toys", "Books", "Food"], 20),
                               "unit_price": r.uniform(5, 90, 20).round(2)}),
}
ALL = "zorders o LEFT JOIN zcustomers c USING (customer_id) LEFT JOIN zproducts p USING (product_id)"
REV = "ROUND(SUM(quantity * unit_price), 2)"


@pytest.fixture(scope="module")
def db(tmp_path_factory, client):
    folder, session = tmp_path_factory.mktemp("linked"), SessionLocal()
    made = []
    for name, frame in FILES.items():
        frame.to_csv(folder / f"{name}.csv", index=False)
        made.append(datasets.ingest_file(session, folder / f"{name}.csv", f"{name}.csv", index=False))
    yield session
    for ds in made:
        datasets.delete_dataset(session, ds)  # searching for an answer indexed it
    session.close()


def gold(sql):
    con = duckdb.connect()
    for name, frame in FILES.items():
        con.register(name, frame)
    return con.execute(sql).fetchall()


def clean(rows):
    return sorted(tuple(sorted(str(round(float(x), 1)) if isinstance(x, (int, float)) else str(x)[:10] for x in row)) for row in rows)


@pytest.mark.parametrize("question, sql", [
    ("total quantity by city", f"SELECT city, SUM(quantity) FROM {ALL} WHERE city IS NOT NULL GROUP BY 1"),
    ("revenue by category", f"SELECT category, {REV} FROM {ALL} GROUP BY 1"),
    ("revenue by month", f"SELECT date_trunc('month', order_date), {REV} FROM {ALL} GROUP BY 1"),
    ("which city has the most orders", f"SELECT city, COUNT(*) FROM {ALL} WHERE city IS NOT NULL GROUP BY 1"),
    ("top 5 products by revenue", f"SELECT p.name, {REV} v FROM {ALL} GROUP BY 1 ORDER BY v DESC LIMIT 5"),
    ("orders by category in 2024", f"SELECT category, COUNT(*) FROM {ALL} WHERE year(order_date) = 2024 GROUP BY 1"),
    ("revenue by city and category", f"SELECT city, category, {REV} FROM {ALL} WHERE city IS NOT NULL GROUP BY 1, 2"),
    ("best category in each city by revenue", f"SELECT city, category, {REV} v FROM {ALL} WHERE city IS NOT NULL GROUP BY 1, 2 QUALIFY RANK() OVER (PARTITION BY city ORDER BY v DESC) = 1"),
    ("average age of customers who bought Toys", f"SELECT AVG(age) FROM (SELECT DISTINCT customer_id, age FROM {ALL} WHERE category = 'Toys')"),
    ("average age of customers by category", f"SELECT category, AVG(age) FROM (SELECT DISTINCT customer_id, age, category FROM {ALL}) GROUP BY 1"),
    ("how many customers in Delhi bought Books", f"SELECT COUNT(DISTINCT customer_id) FROM {ALL} WHERE city = 'Delhi' AND category = 'Books'"),
    ("how many products were ordered in Pune", f"SELECT COUNT(DISTINCT product_id) FROM {ALL} WHERE city = 'Pune'"),
])
def test_against_gold(db, question, sql):
    out = joined.answer(db, question, "zorders")
    assert out and out["star"].base == "zorders", question
    assert clean(out["result"]["rows"]) == clean(gold(sql)), out["sql"]


def test_rows_without_a_partner_are_counted(db):
    missing = gold("SELECT COUNT(*) FROM zorders WHERE customer_id > 97")[0][0]
    assert missing and any(f"{missing} rows of zorders have no match in zcustomers" in n for n in joined.answer(db, "total quantity by city", "zorders")["notes"])
    assert not joined.answer(db, "revenue by category", "zorders")["notes"]


@pytest.mark.parametrize("question", ["average happiness by city", "average age by month", "how many suppliers in Pune", "total quantity"])
def test_not_understood_or_not_needed(db, question):
    assert joined.answer(db, question, "zorders") is None or "zorders" not in joined.answer(db, question, "zorders")["tables"]


def test_a_shared_column_name_alone_is_not_a_link(client, tmp_path):
    session = SessionLocal()
    made = []
    for name, frame in {"zvisits": pd.DataFrame({"visit_id": range(300), "place_id": range(1000, 1300), "minutes": r.integers(5, 90, 300)}).sample(300, replace=True, random_state=1),
                        "zplaces": pd.DataFrame({"place_id": range(1000, 1040), "kind": ["Park", "Museum"] * 20})}.items():
        frame.to_csv(tmp_path / f"{name}.csv", index=False)
        made.append(datasets.ingest_file(session, tmp_path / f"{name}.csv", f"{name}.csv", index=False))
    assert joined.answer(session, "average minutes by kind", "zvisits") is None  # 6 of 7 visits have no place
    for ds in made:
        datasets.delete_dataset(session, ds)  # searching for an answer indexed it
    session.close()


def test_in_the_chat(db):
    row = AgentSession(title="x", events=[])
    db.add(row)
    db.commit()
    open_id = next(d.id for n, d in autopilot.catalog.tables(db).items() if n == "zorders")

    def say(text):
        events = list(autopilot.send(db, row, text, "builtin", dataset_id=open_id))
        json.dumps(events)
        return [e for e in events if e["type"] == "message"][-1], [e for e in events if e["type"] == "tool_result"][-1]
    message, result = say("revenue by category")
    assert "zorders and zproducts, joined" in message["text"] and result["charts"] and message["next"]
    message, result = say("only 2024")
    assert "2024" in result["result"]["sql"] and clean(result["result"]["rows"]) == clean(gold(f"SELECT category, {REV} FROM {ALL} WHERE year(order_date) = 2024 GROUP BY 1"))
    assert say("total quantity")[1]["name"] == "classic_pipeline"
