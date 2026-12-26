"""The shared toolbox: joins, saved models, cleaning, documents, and what it must refuse."""
import json
from pathlib import Path

import pandas as pd
import pytest

from app import tools
from app.config import settings
from app.database import SessionLocal
from app.ml import statistics
from app.tools.data import save_frame

SAMPLES = Path(__file__).resolve().parents[2] / "datasets" / "sample_data"


@pytest.fixture
def ctx(client):
    db = SessionLocal()
    yield tools.ToolContext(db)
    db.close()


@pytest.fixture
def local(monkeypatch):
    before = settings.local_mode, settings.folders
    object.__setattr__(settings, "local_mode", True)
    object.__setattr__(settings, "folders", str(SAMPLES))
    yield
    object.__setattr__(settings, "local_mode", before[0])
    object.__setattr__(settings, "folders", before[1])


def test_join_across_datasets(ctx):
    save_frame(ctx, pd.DataFrame({"store_id": range(1, 101), "city": ["Pune", "Delhi"] * 50}), "stores")
    save_frame(ctx, pd.DataFrame({"sale": range(200), "store_id": [i % 100 + 1 for i in range(200)], "units": 2}), "store_sales")
    rel = tools.call(ctx, "find_relationships", {})["relationships"]
    assert any({r["left"], r["right"]} == {"stores.store_id", "store_sales.store_id"} and "many" in r["kind"] for r in rel)
    out = tools.call(ctx, "run_sql", {"sql": "SELECT city, SUM(units) u FROM store_sales JOIN stores USING (store_id) GROUP BY 1 ORDER BY 1"})
    assert out["rows"] == [["Delhi", 200], ["Pune", 200]]


@pytest.mark.parametrize("sql", ["DROP TABLE stores", "SELECT * FROM read_csv('C:/x.csv')", "SELECT 1; SELECT 2",
                                 "SELECT * FROM missing_table", "SELECT * FROM 'C:/x.parquet'"])
def test_sql_policy_applies_to_the_agent(ctx, sql):
    with pytest.raises(tools.ToolError):
        tools.call(ctx, "run_sql", {"sql": sql})


def test_saved_model_scores_new_rows_and_reports_drift(ctx, churn):
    m = tools.call(ctx, "train_model", {"dataset": str(churn["id"]), "target": "churn", "features": ["tenure_months", "contract", "monthly_charges"]})
    risky = tools.call(ctx, "predict_one", {"model_id": m["model_id"], "values": {"tenure_months": 1, "contract": "Month-to-month", "monthly_charges": 110}})
    safe = tools.call(ctx, "predict_one", {"model_id": m["model_id"], "values": {"tenure_months": 70, "contract": "Two year", "monthly_charges": 30}})
    assert risky["probability_Yes"] > 0.6 > 0.3 > safe["probability_Yes"]
    df = pd.read_csv(SAMPLES / "customer_churn.csv").head(500).assign(monthly_charges=lambda d: d.monthly_charges + 80)
    new = save_frame(ctx, df, "shifted")
    res = tools.call(ctx, "predict_with_model", {"model_id": m["model_id"], "dataset": new["table"]})
    assert res["drift"][0]["feature"] == "monthly_charges" and res["drift"][0]["level"] == "large"
    with pytest.raises(tools.ToolError, match="Not inputs"):
        tools.call(ctx, "predict_one", {"model_id": m["model_id"], "values": {"nope": 1}})


def test_classifier_works_without_xgboost(monkeypatch, client, churn):
    from app.ml import supervised
    monkeypatch.setattr(supervised, "XGBClassifier", None)
    assert "Gradient Boosting" in supervised._candidates("classification", 2)


def test_regression_interval_covers_about_90_percent(ctx, churn):
    m = tools.call(ctx, "train_model", {"dataset": str(churn["id"]), "target": "monthly_charges", "features": ["tenure_months", "total_charges", "internet_service"]})
    assert 0.85 <= m["calibration"]["interval_coverage"] <= 0.95


def test_clean_keeps_the_original_and_logs_changes():
    df = pd.DataFrame({"city": [" Pune", "pune", "Pune", "Pune", None], "price": ["1,200", "$5", "7", "8", "9"], "n": [1, 2, None, 4, 5]})
    out, log = statistics.clean(df, ["trim_text", "normalize_case", "parse_numbers", "fill_missing"])
    assert set(out["city"]) == {"Pune"} and out["price"].tolist() == [1200, 5, 7, 8, 9] and out["n"].isna().sum() == 0
    assert df["city"][0] == " Pune" and len(log) >= 4


def test_compare_groups_separates_real_from_random():
    df = pd.DataFrame({"g": ["a", "b"] * 200, "same": range(400), "diff": [i % 7 + (i % 2) * 5 for i in range(400)]})
    assert statistics.compare_groups(df, "diff", "g")["significant"]
    assert not statistics.compare_groups(df, "same", "g")["significant"]


def test_files_stay_inside_granted_folders(ctx, local):
    names = [Path(f["path"]).name for f in tools.call(ctx, "list_files", {"folder": str(SAMPLES)})["files"]]
    assert "retail_sales.csv" in names
    for bad in ["C:/Windows/win.ini", "/etc/passwd", "../querymind.sqlite3", str(SAMPLES / ".." / "generate_samples.py")]:
        with pytest.raises(tools.ToolError):
            tools.call(ctx, "read_text_file", {"path": bad})
    (settings.workspace_dir / ".env").write_text("KEY=1")
    with pytest.raises(tools.ToolError, match="secret"):
        tools.call(ctx, "read_text_file", {"path": ".env"})
    a = tools.call(ctx, "write_text_file", {"name": "../../notes.md", "text": "Refunds are paid within 30 days."})
    b = tools.call(ctx, "write_text_file", {"name": "notes.md", "text": "second"})
    assert Path(a["path"]).parent == settings.workspace_dir and a["file"] != b["file"]
    tools.call(ctx, "import_file", {"path": a["file"]})
    hit = tools.call(ctx, "search_documents", {"query": "how long do refunds take"})["results"][0]
    assert "30 days" in hit["text"] and hit["document"] == a["file"]


def test_python_runs_without_api_keys_and_stops_on_timeout(ctx, local, monkeypatch, retail):
    monkeypatch.setenv("GROQ_API_KEY", "sk-secret")
    out = tools.call(ctx, "run_python", {"code": "import os\nprint(len(load('retail_sales')), os.getenv('GROQ_API_KEY'))"})
    assert out["output"] == "20000 None"
    from app.services import python_runner
    res = python_runner.run("while True: pass", {}, timeout=4)
    assert not res["ok"] and "Stopped" in res["output"] and res["seconds"] < 15


def test_hosted_mode_hides_file_and_code_tools(client):
    names = {t.name for t in tools.available()}
    assert "run_sql" in names and not names & {"run_python", "list_files", "read_text_file", "import_file"}
    assert client.post("/mcp", json={}).status_code in {404, 405}


def test_every_schema_is_plain_json(client):
    for t in tools.REGISTRY.values():
        s = json.loads(json.dumps(t.schema))
        assert s["type"] == "object" and len(t.description) > 20


def test_cut_off_result_reports_the_real_row_count(ctx, retail):
    from app.config import settings
    r = tools.call(ctx, "run_sql", {"sql": f"SELECT * FROM {retail['table_name']}"})
    assert r["row_count"] == 20000 > settings.sql_max_rows
    assert "20000 rows in total" in r["note"]
