"""Practice, project packs, preferences, Hinglish and the built-in agent's plain-sentence requests."""
import io
import json
import zipfile

import pytest

from app.database import SessionLocal
from app.llm.hinglish import is_hinglish, to_english
from app.services import data_engine, practice


@pytest.fixture()
def db(client):
    with SessionLocal() as s:
        yield s


def ask(client, text, dataset=None):
    r = client.post("/api/autopilot/message", json={"text": text, "model": "builtin", "dataset_id": dataset and dataset["id"]})
    return [json.loads(line) for line in r.text.splitlines()]


def test_every_generated_exercise_is_answerable_and_accepts_its_own_solution(db, churn, retail):
    made = 0
    for ds in (churn, retail):
        t, _ = practice.table(db, str(ds["id"]))
        for skill in practice.SKILLS:
            for level in (1, 2, 3):
                for seed in (1, 2, 3):
                    try:
                        e = practice.build(t, skill, level, seed)
                    except practice.NotPossible:
                        continue
                    made += 1
                    assert practice.by_id(t, e.id).prompt == e.prompt
                    assert "solution" not in practice.public(e)
                    if e.kind == "choice":
                        assert e.solution in e.options and len(set(e.options)) == len(e.options)
                    else:
                        r = data_engine.run_query(e.solution, t.name, t.path, max_rows=2000)
                        assert r.rows and practice.compare(r, r, e.ordered) is None
    assert made > 60


def test_practice_over_http(client, db, churn):
    did = churn["id"]
    first = client.get(f"/api/practice/{did}/next?skill=filter").json()
    e = first["exercise"]
    assert "solution" not in e
    wrong = client.post(f"/api/practice/{did}/{e['id']}/check", json={"answer": "SELECT 1 AS x"}).json()
    assert not wrong["correct"] and "solution" not in wrong
    typo = client.post(f"/api/practice/{did}/{e['id']}/check", json={"answer": "SELEC"}).json()
    assert typo["error"]
    unsafe = client.post(f"/api/practice/{did}/{e['id']}/check", json={"answer": "DROP TABLE customer_churn"}).json()
    assert not unsafe["correct"]
    for _ in range(2):  # two right answers in a row finish a level
        e = client.get(f"/api/practice/{did}/next?skill=filter").json()["exercise"]
        t, _ds = practice.table(db, str(did))
        r = client.post(f"/api/practice/{did}/{e['id']}/check", json={"answer": practice.by_id(t, e["id"]).solution}).json()
        assert r["correct"]
    assert r["progress"]["filter"]["level"] == 2
    assert client.get(f"/api/practice/{did}/nope/check").status_code in (404, 405)
    assert client.post(f"/api/practice/{did}/nope/check", json={"answer": "x"}).status_code == 400


def test_compare_accepts_rounding_but_not_a_wrong_number():
    q = lambda rows: data_engine.QueryResult(["a", "b"], rows, len(rows), False, 0)  # noqa: E731
    want = q([["x", 12.3456], ["y", 0.0021]])
    assert practice.compare(q([["y", 0.0021], ["x", 12.35]]), want, False) is None
    assert practice.compare(q([["y", 0.0021], ["x", 12.35]]), want, True)
    assert practice.compare(q([["x", 12.36], ["y", 0.0021]]), want, False)
    assert practice.compare(q([["x", 12.3456], ["y", 0.0061]]), want, False)


def test_project_pack_files_open_and_the_notebook_runs(client, churn, tmp_path, monkeypatch):
    from docx import Document
    from pptx import Presentation
    r = client.get(f"/api/datasets/{churn['id']}/project", params={"title": "Why <customers> leave", "author": "Test Person"})
    assert r.status_code == 200
    z = zipfile.ZipFile(io.BytesIO(r.content))
    files = {n.split("/")[-1]: z.read(n) for n in z.namelist()}
    assert set(files) == {"README.md", "analysis.ipynb", "report.docx", "slides.pptx", "viva.md", "report.html", "customer_churn.csv"}
    words = "\n".join(p.text for p in Document(io.BytesIO(files["report.docx"])).paragraphs)
    assert "Why <customers> leave" in words and "Test Person" in words
    slides = Presentation(io.BytesIO(files["slides.pptx"])).slides
    assert sum(s.has_chart for x in slides for s in x.shapes) >= 3 and all(x.shapes.title.text for x in slides)
    (tmp_path / "customer_churn.csv").write_bytes(files["customer_churn.csv"])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    import matplotlib
    matplotlib.use("Agg")
    space: dict = {}
    for c in json.loads(files["analysis.ipynb"])["cells"]:
        if c["cell_type"] == "code":
            exec(compile(c["source"], "cell", "exec"), space)  # noqa: S102 - our own generated code
    assert "models" in space
    rate = space["customer_churn"]["churn"].astype(str).isin(["Yes", "True", "true", "1"]).mean()
    assert f"{rate:.1%}" in files["viva.md"].decode()


def test_a_copy_of_the_answer_is_kept_out_of_the_model(client):
    rows = "id,age,group,left_company,status\n" + "".join(
        f"{i},{20 + i * 7 % 40},{'ab'[i % 2]},{'Yes' if i * 7 % 40 > 22 else 'No'},{'gone' if i * 7 % 40 > 22 else 'here'}\n" for i in range(400))
    ds = client.post("/api/datasets/upload", files={"file": ("staff.csv", rows.encode())}).json()
    z = zipfile.ZipFile(io.BytesIO(client.get(f"/api/datasets/{ds['id']}/project", params={"focus": "left_company_rate"}).content))
    nb = z.read("staff_project/analysis.ipynb").decode()
    assert "Left out because they repeat the answer: status" in nb
    client.delete(f"/api/datasets/{ds['id']}")


@pytest.mark.parametrize("text, tool", [
    ("make a dashboard", "create_dashboard"),
    ("mujhe project bana do with ppt", "create_project"),
    ("make a full report", "create_report"),
    ("clean my data", "clean_dataset"),
    ("export this to excel", "export_dataset"),
    ("check my data for problems", "check_data_quality"),
    ("why did revenue change last month?", "explain_change"),
    ("word report chahiye", "create_project"),
    ("excel mein download karna hai", "export_dataset"),
    ("show me the first 10 rows", "run_sql"),
    ("does discount affect revenue?", "test_relationship"),
    ("what drives revenue", "find_drivers"),
    ("group my customers into segments", "segment_rows"),
])
def test_one_sentence_is_enough(client, retail, text, tool, request):
    from app.config import settings
    before = settings.local_mode
    object.__setattr__(settings, "local_mode", True)
    request.addfinalizer(lambda: object.__setattr__(settings, "local_mode", before))
    events = ask(client, text, retail)
    calls = [e["name"] for e in events if e["type"] == "tool_call"]
    assert calls == [tool]
    assert all(e["ok"] for e in events if e["type"] == "tool_result"), events


def test_the_open_dataset_is_used_unless_another_is_named(client, retail, churn):
    used = lambda text, ds: next(e["args"]["dataset"] for e in ask(client, text, ds) if e["type"] == "tool_call")  # noqa: E731
    assert used("check my data for problems", churn) == "customer_churn"
    assert used("check my data for problems", retail) == "retail_sales"
    assert used("check retail sales for problems", churn) == "retail_sales"


def test_a_file_called_data_does_not_take_over(client, retail):
    ds = client.post("/api/datasets/upload", files={"file": ("data.csv", b"city,n\nPune,1\nDelhi,2\n")}).json()
    try:
        assert "20,000 rows" in ask(client, "summarize the data", retail)[-2]["text"]
        assert "2 rows" in ask(client, "summarize data.csv", retail)[-2]["text"]
    finally:
        client.delete(f"/api/datasets/{ds['id']}")


@pytest.mark.parametrize("text, part", [
    ("hi", "Hello"), ("kya kya kar sakte ho", "You can ask for"), ("p-value ka matlab kya hai", "no real difference"),
    ("what is a p-value?", "no real difference"), ("mujhe is data ke baare mein batao", "20,000 rows"),
    ("summarize the data", "20,000 rows"), ("which columns have missing values", "payment_method"),
    ("delete this dataset", "Datasets page"), ("sales next month kitni hogi", "Forecast for revenue in January 2025"),
])
def test_everyday_talk(client, retail, text, part):
    assert part in [e for e in ask(client, text, retail) if e["type"] == "message"][-1]["text"]


def test_two_conditions_are_both_applied(client, retail, churn):
    import pandas as pd
    from conftest import SAMPLES
    d = pd.read_csv(SAMPLES / "customer_churn.csv")
    n = ((d.contract == "Month-to-month") & (d.support_tickets > 3)).sum()
    out = ask(client, "how many customers have month-to-month contract and more than 3 support tickets", churn)
    assert f"customers = {n}" in out[-2]["text"]
    out = ask(client, "average tenure of churned customers", retail)  # the open dataset has no tenure
    assert f"{d[d.churn == 'Yes'].tenure_months.mean():.2f}" in out[-2]["text"]


def test_risk_list_is_calibrated_and_skips_those_who_left(db, churn):
    import numpy as np
    import pandas as pd
    from app import tools
    from app.services import catalog, model_registry
    r = tools.call(tools.ToolContext(db), "rank_at_risk", {"dataset": "customer_churn", "target": "churn", "limit": 20})
    _, ds = catalog.resolve(db, "customer_churn")
    df = pd.read_parquet(ds.file_path)
    status = df.set_index("customer_id")["churn"].astype(str)
    assert len(r["rows"]) == 20 and all(status[x["customer_id"]] == "No" for x in r["rows"])
    assert [x["chance"] for x in r["rows"]] == sorted((x["chance"] for x in r["rows"]), reverse=True)
    p = model_registry.chances(db, model_registry.get(db, r["model_id"]), df)
    y = (df.churn.astype(str) == "Yes").to_numpy()
    for lo, hi in ((0, .1), (.1, .25), (.25, .5), (.5, .75)):
        k = (p >= lo) & (p < hi)
        assert np.isclose(p[k].mean(), y[k].mean(), atol=0.06)


def test_practice_request_links_to_the_page(client, retail):
    assert any(e.get("link") == "/practice" for e in ask(client, "quiz me on this", retail))


def test_preferences_shape_the_answer_not_the_number(client, retail):
    plain = ask(client, "total revenue", retail)[-2]["text"]
    body = {"ready": True, "name": "Asha", "role": "student", "level": "beginner", "teach": True}
    assert client.put("/api/preferences", json=body).status_code == 200
    taught = ask(client, "total revenue", retail)[-2]["text"]
    assert "How it works" in taught and taught.startswith(plain.split("\n")[0])
    assert client.put("/api/preferences", json={**body, "level": "wizard"}).status_code == 422
    client.put("/api/preferences", json={"ready": False})


def test_hinglish_is_understood_and_english_is_left_alone():
    assert is_hinglish("sabse zyada revenue kis region ka hai")
    assert "region" in to_english("sabse zyada revenue kis region ka hai")
    for q in ("Which region has the highest revenue?", "average fare by class", "How many rows are there?"):
        assert to_english(q) == q


def test_buying_words_pick_sales_data_and_never_leave_the_open_dataset_for_spending(client, retail, churn):
    used = lambda text, ds=None: next(e["args"]["dataset"] for e in ask(client, text, ds) if e["type"] == "tool_call")  # noqa: E731
    # Other tests may leave a cleaned copy, which is an equally good match.
    assert used("how many customers bought something in 2024").startswith("retail_sales")
    assert used("which customers are spending the most", churn) == "customer_churn"
    assert used("who are our biggest spending customers").startswith("retail_sales")
