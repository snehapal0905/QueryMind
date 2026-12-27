"""Statistics-course questions. Expected numbers come from scipy, statsmodels or by hand."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from app.ml import classroom as cl

CSV = "../datasets/sample_data/retail_sales.csv"


@pytest.fixture(scope="module")
def marks():
    r = np.random.default_rng(4)
    hours = r.uniform(0, 10, 120)
    return pd.DataFrame({"hours": hours, "sleep": r.normal(7, 1, 120), "marks": 40 + 5 * hours + r.normal(0, 4, 120),
                         "section": r.choice(["A", "B"], 120), "city": r.choice(["Pune", "Delhi", "Agra"], 120)})


def test_describe_by_hand():
    d = cl.describe(pd.DataFrame({"x": [2, 4, 4, 4, 5, 5, 7, 9, None]}), "x")
    assert (d["n"], d["missing"], d["mean"], d["median"], d["mode"], d["range"], d["iqr"]) == (8, 1, 5, 4.5, [4], 7, 1.5)
    assert d["std"] == pytest.approx(2.1381, abs=1e-4) and d["variance"] == pytest.approx(4.5714, abs=1e-4)
    assert d["standard_error"] == pytest.approx(0.7559, abs=1e-4)
    assert d["ci"] == pytest.approx([3.2125, 6.7875], abs=1e-3)
    assert cl.describe(pd.DataFrame({"x": [1, 2, 3]}), "x")["mode"] == []  # nothing repeats
    assert cl.describe(pd.DataFrame({"x": [2, 4, 4, 4, 5, 5, 7, 9]}), "x", value=9)["z"] == pytest.approx(4 / 2.1381, abs=1e-3)


def test_t_tests(marks):
    a, b = (marks[marks.section == s].marks for s in "AB")
    r, want = cl.t_test(marks, "marks", by="section"), stats.ttest_ind(a, b, equal_var=False)
    assert abs(r["t"]) == pytest.approx(abs(want.statistic), abs=1e-3) and r["p"] == pytest.approx(want.pvalue) and r["df"] == pytest.approx(want.df, abs=0.01)
    r, want = cl.t_test(marks, "marks", mean=60), stats.ttest_1samp(marks.marks, 60)
    assert r["p"] == pytest.approx(want.pvalue) and r["df"] == 119
    with pytest.raises(ValueError, match="ANOVA"):
        cl.t_test(marks, "marks", by="city")


def test_anova_and_chi_square(marks):
    want = stats.f_oneway(*(g.marks for _, g in marks.groupby("city")))
    r = cl.anova(marks, "marks", "city")
    assert r["f"] == pytest.approx(want.statistic, abs=1e-3) and r["p"] == pytest.approx(want.pvalue) and r["df"] == [2, 117]
    t = pd.crosstab(marks.section, marks.city)
    want = stats.chi2_contingency(t)
    r = cl.chi_square(marks, "section", "city")
    assert r["chi2"] == pytest.approx(want.statistic, abs=1e-3) and r["df"] == want.dof == 2 and r["p"] == pytest.approx(want.pvalue)


def test_normality():
    r = np.random.default_rng(1)
    assert cl.normality(pd.DataFrame({"x": r.normal(size=300)}), "x")["normal"]
    assert not cl.normality(pd.DataFrame({"x": r.exponential(size=300)}), "x")["normal"]


def test_regression(marks):
    import statsmodels.api as sm
    want = sm.OLS(marks.marks, sm.add_constant(marks[["hours", "sleep"]])).fit()
    r = cl.regression(marks, "marks", ["hours", "sleep"])
    assert [c["value"] for c in r["coefficients"]] == pytest.approx(list(want.params), abs=1e-3)
    assert [c["p"] for c in r["coefficients"]] == pytest.approx(list(want.pvalues)) and r["r2"] == pytest.approx(want.rsquared, abs=1e-4)
    assert "marks = " in r["summary"]


@pytest.fixture(scope="module")
def shop(client):
    d = client.post("/api/datasets/samples/retail_sales.csv").json()
    yield d, pd.read_csv(CSV)
    client.delete(f"/api/datasets/{d['id']}")


def ask(client, d, text):
    raw = client.post("/api/autopilot/message", json={"text": text, "model": "builtin", "dataset_id": d["id"]}).text
    ev = [json.loads(x) for x in raw.splitlines() if x.strip()]
    return [e for e in ev if e["type"] == "message"][-1]["text"], next((e["result"] for e in ev if e["type"] == "tool_result"), {})


def test_in_chat(client, shop):
    d, df = shop
    q = df.quantity.dropna()
    text, r = ask(client, d, "95% confidence interval for average quantity")
    assert r["ci"] == pytest.approx(list(stats.t.interval(0.95, len(q) - 1, q.mean(), q.sem())), abs=1e-3) and "95%" in text
    assert ask(client, d, "99% confidence interval of quantity")[1]["confidence"] == 0.99
    card, cash = (df[df.payment_method == m].quantity.dropna() for m in ("Card", "Cash"))
    assert ask(client, d, "t test quantity between card and cash")[1]["p"] == pytest.approx(stats.ttest_ind(card, cash, equal_var=False).pvalue, abs=1e-6)
    assert ask(client, d, "t test whether average quantity is equal to 2.5")[1]["p"] == pytest.approx(stats.ttest_1samp(q, 2.5).pvalue, abs=1e-6)
    assert ask(client, d, "anova of quantity by region")[1]["df"][0] == df.region.nunique() - 1
    assert ask(client, d, "chi square test between region and payment method")[1]["df"] == (df.region.nunique() - 1) * (df.payment_method.nunique() - 1)
    text, r = ask(client, d, "regression of quantity on discount")
    assert [c["name"] for c in r["coefficients"]] == ["intercept", "discount"]
    assert ask(client, d, "mode of quantity")[1]["mode"] == [q.mode()[0]]
    assert ask(client, d, "standard error of quantity")[0].startswith("The standard error of the mean of **quantity** is **0.0231**")
    text, r = ask(client, d, "z score of 500 in unit price")
    assert r["z"] == pytest.approx((500 - df.unit_price.mean()) / df.unit_price.std(), abs=1e-3)
    assert "normal" in ask(client, d, "is quantity normally distributed")[0]
    assert ask(client, d, "probability that quantity is more than 5")[1]["probability"] == pytest.approx((df.quantity > 5).mean(), abs=1e-4)
    text, r = ask(client, d, "summary statistics")
    assert {x["column"] for x in r["columns"]} == {"quantity", "unit_price", "discount"}
    assert ask(client, d, "confidence interval of quantity for the north region")[1]["n"] == df[df.region == "North"].quantity.notna().sum()
    assert "two groups" in ask(client, d, "t test of quantity by region")[0]
    assert "Which" in ask(client, d, "do a t test")[0] and "analysis of variance" in ask(client, d, "what is anova")[0].lower()


def test_ordinary_questions_stay_ordinary(client, shop):
    d, df = shop
    assert "did not find" not in ask(client, d, "revenue by mode of payment")[0]
    assert "sql" in ask(client, d, "average quantity by region")[1]
    assert "sql" in ask(client, d, "orders with quantity in the range of 2 to 4")[1]
