"""Forecasts: the right series is continued, the method is chosen on enough evidence, and the range is honest."""
import numpy as np
import pandas as pd
import pytest

from app.ml import forecasting
from app.ml.task_detection import forecast_spec
from app.services.profiling import profile_dataframe
from app.sql import series


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    """Three years of daily sales. North sells 100 a day, South 10 a day and rising."""
    days = pd.date_range("2022-01-01", "2024-12-31")
    r = np.random.default_rng(0)
    rows = [{"order_id": i * 2 + k, "order_date": d, "region": ["North", "South"][k], "quantity": 1,
             "unit_price": round(100 + r.normal(0, 3), 2) if k == 0 else round(10 + i / 100 + r.normal(0, 0.5), 2)}
            for i, d in enumerate(days) for k in (0, 1)]
    df = pd.DataFrame(rows)
    path = tmp_path_factory.mktemp("shop") / "shop.parquet"
    df.to_parquet(path)
    return df, path, profile_dataframe(df)


def run(shop, q):
    _, path, profile = shop
    return forecasting.run(path, "shop", profile, q)


def test_a_filter_is_kept(shop):
    df = shop[0]
    res = run(shop, "forecast revenue for the north region next month")
    north = df[(df.region == "North") & (df.order_date >= "2024-12-01")]
    assert res["history"][-1] == {"period": "2024-12-01", "value": pytest.approx((north.quantity * north.unit_price).sum(), abs=0.1)}
    assert 2700 < res["forecast"][0]["value"] < 3300 and "North" in res["measure_text"]


def test_next_month_is_the_same_however_far_you_look(shop):
    one, six = run(shop, "forecast revenue next month"), run(shop, "forecast revenue for the next 6 months")
    assert one["forecast"][0] == six["forecast"][0] and len(six["forecast"]) == 6


def test_averages_and_counts(shop):
    res = run(shop, "forecast average unit price for the south region")
    assert 19 < res["forecast"][0]["value"] < 23 and not res["additive"]
    assert run(shop, "predict orders next week")["forecast"][0]["value"] == pytest.approx(14, abs=0.5)
    assert run(shop, "how many orders will we get next month")["forecast"][0]["value"] == pytest.approx(62, abs=4)


def test_by_group(shop):
    res = run(shop, "forecast revenue by region")
    assert [g["name"] for g in res["groups"]] == ["North", "South"]
    assert res["groups"][0]["forecast"][0]["value"] > 4 * res["groups"][1]["forecast"][0]["value"]


def test_a_named_future_period(shop):
    assert [p["period"] for p in run(shop, "forecast revenue for March 2025")["forecast"]] == ["2025-01-01", "2025-02-01", "2025-03-01"]
    assert len(run(shop, "predict revenue in 2025")["forecast"]) == 12


@pytest.mark.parametrize("q, text", [("forecast temperature", "temperature"), ("forecast revenue for mars colony", "mars"),
                                     ("forecast revenue for the next 40 years", "too far")])
def test_what_is_not_understood_is_refused(shop, q, text):
    with pytest.raises(ValueError, match=text):
        run(shop, q)


def test_an_unfinished_month_is_left_out(shop, tmp_path):
    df = shop[0][lambda d: d.order_date <= "2024-12-20"]
    df.to_parquet(tmp_path / "x.parquet")
    res = forecasting.run(tmp_path / "x.parquet", "shop", profile_dataframe(df), "forecast revenue")
    assert res["history"][-1]["period"] == "2024-11-01" and res["forecast"][0]["period"] == "2024-12-01"
    assert any("not complete" in n for n in res["notes"])


def test_a_real_collapse_is_not_mistaken_for_an_unfinished_month(shop, tmp_path):
    df = shop[0].copy()
    df.loc[df.order_date >= "2024-12-01", "unit_price"] *= 0.2
    df.to_parquet(tmp_path / "x.parquet")
    res = forecasting.run(tmp_path / "x.parquet", "shop", profile_dataframe(df), "forecast revenue")
    assert res["history"][-1]["period"] == "2024-12-01"


def test_months_without_sales_count_as_zero(tmp_path):
    days = [d for d in pd.date_range("2023-01-01", "2024-12-31") if d.strftime("%Y-%m") != "2023-05"]
    df = pd.DataFrame({"order_date": days, "revenue": 10.0})
    df.to_parquet(tmp_path / "x.parquet")
    res = forecasting.run(tmp_path / "x.parquet", "t", profile_dataframe(df), "forecast total revenue")
    assert {h["period"]: h["value"] for h in res["history"]}["2023-05-01"] == 0


def test_monthly_records_cannot_be_forecast_by_day(tmp_path):
    df = pd.DataFrame({"month": pd.date_range("2020-01-01", periods=40, freq="MS"), "revenue": range(100, 140)})
    df.to_parquet(tmp_path / "x.parquet")
    p = profile_dataframe(df)
    with pytest.raises(ValueError, match="not recorded every day"):
        forecasting.run(tmp_path / "x.parquet", "t", p, "forecast total revenue for the next 5 days")
    res = forecasting.run(tmp_path / "x.parquet", "t", p, "forecast total revenue")
    assert res["history"][-1]["period"] == "2023-04-01" and res["forecast"][0]["value"] == pytest.approx(140, abs=1.5)


def test_seasons_are_found():
    t = np.arange(60)
    s = pd.Series(100 + 30 * np.sin(2 * np.pi * t / 12) + np.random.default_rng(3).normal(0, 2, 60), index=pd.date_range("2020-01-01", periods=60, freq="MS"))
    res = forecasting.forecast(s, "month", 6)
    truth = 100 + 30 * np.sin(2 * np.pi * np.arange(60, 66) / 12)
    assert np.abs([p["value"] for p in res["forecast"]] - truth).max() < 8 and res["error_pct"] < res["naive_error_pct"]


def test_the_range_holds_what_really_happens():
    """On series whose future is known, most real values must fall inside the range."""
    r, inside, total = np.random.default_rng(7), 0, 0
    for k in range(24):
        noise = r.normal(0, 8, 33)
        s = 200 + (np.cumsum(noise) if k % 2 else noise) + k % 3 * np.arange(33)
        res = forecasting.forecast(pd.Series(s[:30], index=pd.date_range("2021-01-01", periods=30, freq="MS")), "month", 3, quick=True)
        for p, real in zip(res["forecast"], s[30:]):
            inside += p["lower"] <= real <= p["upper"]
            total += 1
    assert 0.8 <= inside / total <= 0.99, inside / total


def test_the_plan_reads_the_question(shop):
    p = shop[2]
    assert series.plan("forecast revenue", "shop", p)["group"] is None
    spec = forecast_spec("predict revenue for the next two quarters", "shop", p)
    assert (spec["grain"], spec["horizon"]) == ("quarter", 2)


def test_in_chat(client):
    d = client.post("/api/datasets/samples/retail_sales.csv").json()
    ask = lambda t: client.post("/api/autopilot/message", json={"text": t, "model": "builtin", "dataset_id": d["id"]}).text  # noqa: E731
    try:
        out = ask("forecast revenue for the north region")
        assert "January 2025" in out and "North" in out and "tests on the past" in out
        out = ask("how many units will we sell in march")
        assert "units sold in March 2025" in out and "51,902" not in out
        assert "Together" not in ask("forecast number of customers")  # the same people come back each month
        assert "tests on the past" in ask("how accurate is the forecast")
        assert "temperature" in ask("forecast temperature") and "row count" not in ask("forecast average order value")
    finally:
        client.delete(f"/api/datasets/{d['id']}")
