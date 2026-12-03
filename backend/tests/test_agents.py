def test_sql_question_runs_full_graph_without_llm(client, retail):
    res = client.post("/api/agent/run", json={"dataset_id": retail["id"],
                                              "question": "Which region has the highest revenue?"}).json()
    agents = [t["agent"] for t in res["trace"]]
    assert agents[:3] == ["Planner", "Data Analyst", "RAG Retriever"]
    assert "ML Agent" not in agents  # pure SQL question skips ML
    assert res["sql"]["final"]["result"]["columns"][0] == "region"
    assert res["review"]["grounded"] is True
    assert res["charts"][0]["type"] == "bar"


def test_ml_question_skips_sql(client, churn):
    res = client.post("/api/agent/run", json={"dataset_id": churn["id"],
                                              "question": "Predict whether customers will churn"}).json()
    agents = [t["agent"] for t in res["trace"]]
    assert "SQL Agent" not in agents and "ML Agent" in agents
    assert res["plan"]["target"] == "churn"
    assert res["ml_results"]["prediction"]["task"] == "classification"


def test_reports_download(client, retail):
    run_id = client.get("/api/agent/runs").json()[-1]["id"]
    assert client.get(f"/api/reports/{run_id}.pdf").content[:4] == b"%PDF"
    assert "# QueryMind analysis report" in client.get(f"/api/reports/{run_id}.md").text


def test_upload_rejects_bad_file_type(client):
    r = client.post("/api/datasets/upload", files={"file": ("notes.txt", b"hello")})
    assert r.status_code == 400
