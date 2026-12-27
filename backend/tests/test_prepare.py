"""Preparing data by asking: each step makes a copy and says what it did. Expected results are made with pandas."""
import json

import numpy as np
import pandas as pd
import pytest

from app.services import prepare

DF = pd.DataFrame({"city": ["Pune", "Delhi", None, "Pune", "Agra"], "plan": ["a", "b", "a", None, "b"], "price": [10.0, 20.0, None, 40.0, 1000.0],
                   "units": [1, 2, 3, 4, 5], "sold_on": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01", "2024-03-05", "2023-05-01"])})
DF = pd.concat([DF] * 8, ignore_index=True)


def do(said):
    from app.services.profiling import profile_dataframe
    steps = prepare.parse(said, "t", profile_dataframe(DF))
    assert isinstance(steps, dict), steps
    return prepare.run(DF, "t", **steps)


@pytest.mark.parametrize("said, want", [
    ("remove rows where units is more than 3", DF[DF.units <= 3]),
    ("delete rows with price above 30", DF[~(DF.price > 30)]),  # an empty price is not above 30, so the row stays
    ("keep only rows where units is above 2", DF[DF.units > 2]),
    ("keep only pune", DF[DF.city == "Pune"]),
    ("filter the data to rows from 2024", DF[DF.sold_on.dt.year == 2024]),
    ("remove pune", DF[DF.city != "Pune"]),
    ("drop rows with missing price", DF[DF.price.notna()]),
    ("remove rows with missing values", DF.dropna()),
    ("drop the city column", DF.drop(columns="city")),
    ("remove columns city and plan", DF.drop(columns=["city", "plan"])),
    ("keep only the columns price and units", DF[["price", "units"]]),
    ("rename price to cost", DF.rename(columns={"price": "cost"})),
    ("rename the column units as quantity sold", DF.rename(columns={"units": "quantity_sold"})),
    ("fill missing price with 0", DF.fillna({"price": 0})),
    ("replace missing price with the median", DF.fillna({"price": 30.0})),
    ("fill missing price with mean", DF.fillna({"price": 267.5})),
    ("fill missing city with unknown", DF.fillna({"city": "unknown"})),
    ("one hot encode plan", DF.assign(plan_a=[1, 0, 1, 0, 0] * 8, plan_b=[0, 1, 0, 0, 1] * 8)),
    ("create dummy variables for plan", DF.assign(plan_a=[1, 0, 1, 0, 0] * 8, plan_b=[0, 1, 0, 0, 1] * 8)),
    ("normalize units", DF.assign(units_normalized=[0, .25, .5, .75, 1] * 8)),
    ("standardize units", DF.assign(units_standardized=(DF.units - 3) / DF.units.std())),
    ("take the log of units", DF.assign(units_log=np.log(DF.units))),
    ("remove outliers from price", DF[DF.price != 1000]),
])
def test_steps(said, want):
    got, log = do(said)
    pd.testing.assert_frame_equal(got.reset_index(drop=True), want.reset_index(drop=True), check_dtype=False)
    assert log


@pytest.mark.parametrize("said, part", [("remove rows where weight is above 3", "weight"), ("drop the colour column", "colour"), ("rename price to units", "already"), ("fill missing price with unknown", "number"),
                                        ("keep only rows where units is above 100", "No rows"), ("drop columns city and plan and price and units and sold on", "at least one")])
def test_what_cannot_be_done_is_said(said, part):
    from app.services.profiling import profile_dataframe
    steps = prepare.parse(said, "t", profile_dataframe(DF))
    if isinstance(steps, dict):
        with pytest.raises(ValueError, match=part):
            prepare.run(DF, "t", **steps)
    else:
        assert part in steps


@pytest.mark.parametrize("said", ["revenue by city", "only pune", "price without pune", "how many rows have price above 30", "clean my data", "remove duplicates", "fill missing values", "delete this dataset", "excluding pune"])
def test_ordinary_requests_are_left_alone(said):
    from app.services.profiling import profile_dataframe
    assert prepare.parse(said, "t", profile_dataframe(DF)) is None


def test_in_chat(client):
    d = client.post("/api/datasets/samples/retail_sales.csv").json()
    df, session, made = pd.read_csv("../datasets/sample_data/retail_sales.csv"), None, []

    def say(text, fresh=False):
        nonlocal session
        raw = client.post("/api/autopilot/message", json={"text": text, "model": "builtin", "session_id": None if fresh else session, "dataset_id": d["id"]}).text
        ev = [json.loads(x) for x in raw.splitlines() if x.strip()]
        session = ev[-1]["session_id"]
        r = next((e["result"] for e in ev if e["type"] == "tool_result"), {})
        made.extend([r["new_dataset"]["id"]] if "new_dataset" in r else [])
        return [e for e in ev if e["type"] == "message"][-1]["text"], r
    try:
        text, r = say("remove rows where quantity is more than 50")
        assert r["new_dataset"]["rows"] == (df.quantity <= 50).sum() and "33" in text and "copy" in text
        text, r = say("rename discount to price cut")
        assert "Take care" in text and "revenue" in text  # the discount is no longer taken off
        assert "Revenue is quantity × unit_price." in say("revenue by region")[0]
        text, r = say("rename price cut to rebate")
        assert "rebate" in text
        assert "avg_rebate" in say("average rebate by region")[1]["sql"]
        assert "(1 - discount)" in say("revenue by region", True)[0]
        rows = say("top 10 rows by quantity", True)[1]["rows"]
        assert [r[-4] for r in rows] == sorted(df.quantity, reverse=True)[:10]
        rows = say("sort by unit price descending", True)[1]["rows"]
        assert rows[0][-3] == df.unit_price.max() and len(rows) == 20
        text, r = say("show the 5 most expensive orders", True)
        worth = (df.quantity * df.unit_price * (1 - df.discount)).nlargest(5).round(2)
        assert [round(x[-1], 2) for x in r["rows"]] == list(worth), r
        text, _ = say("how many rows and columns", True)
        assert "20,000 rows" in text and "10 columns" in text
        text, _ = say("data types of the columns", True)
        assert "unit_price" in text and "number" in text and "date" in text
    finally:
        for i in [*made, d["id"]]:
            client.delete(f"/api/datasets/{i}")
