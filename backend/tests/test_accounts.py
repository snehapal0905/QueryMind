"""Accounts: one person must never reach another person's data, whatever the route."""
import pytest
from sqlalchemy import select

from app.config import settings
from app.database import SessionLocal, tenancy
from app.database.models import Dataset, User
from app.services import accounts

PASSWORD = "correct horse battery"


@pytest.fixture(scope="module")
def two(client):
    """Two signed-in browsers. The first has a dataset, model, dashboard, chat, run and document."""
    from fastapi.testclient import TestClient

    from app.main import app
    object.__setattr__(settings, "accounts_wanted", True)
    a, b = TestClient(app), TestClient(app)
    for c, email in ((a, "a@example.com"), (b, "b@example.com")):
        assert c.post("/api/auth/signup", json={"email": email, "password": PASSWORD}).status_code == 200
    ds = a.post("/api/datasets/samples/customer_churn.csv").json()["id"]
    ids = {"dataset": ds,
           "model": a.post("/api/models", json={"dataset": str(ds), "target": "churn", "features": ["tenure_months", "contract"]}).json()["model_id"],
           "dashboard": a.post("/api/dashboards", json={"name": "Mine", "dataset": str(ds)}).json()["id"],
           "run": a.post("/api/agent/run", json={"dataset_id": ds, "question": "churn rate by contract"}).json()["run_id"],
           "document": a.post("/api/documents", files={"file": ("secret.md", b"The launch code is 4711.")}).json()["id"]}
    a.post("/api/autopilot/message", json={"text": "how many customers", "model": "builtin"})
    ids["chat"] = a.get("/api/autopilot/sessions").json()[0]["id"]
    yield a, b, ids
    object.__setattr__(settings, "accounts_wanted", False)


def test_without_accounts_nothing_changes(client):
    assert client.get("/api/auth/me").json() == {"accounts": False, "user": None}
    assert client.get("/api/datasets").status_code == 200


def test_lists_are_separate(two):
    a, b, _ = two
    for path in ("datasets", "models", "dashboards", "documents", "agent/runs", "autopilot/sessions"):
        assert a.get(f"/api/{path}").json(), path
        assert b.get(f"/api/{path}").json() == [], path


def test_every_route_with_an_id_hides_other_peoples_rows(two):
    """Walks the real route table, so a route added later is covered too."""
    from app.main import app
    a, b, ids = two
    kinds = {"dataset_id": "dataset", "model_id": "model", "dashboard_id": "dashboard", "run_id": "run", "doc_id": "document",
             "session_id": "chat"}
    bodies = {"sql": {"sql": "SELECT * FROM customer_churn"}, "predict": {"target": "churn", "values": {"contract": "One year"}},
              "anomalies": {}, "clusters": {}, "forecast": {"question": "revenue"}, "score": {"dataset": str(ids["dataset"])},
              "data": {}, "tiles": {"title": "t", "sql": "SELECT 1 AS a, 2 AS b"}, "decision": {"call_id": "x", "approve": True}, "check": {"answer": "SELECT 1"}}
    seen = 0
    for path, operations in app.openapi()["paths"].items():
        names = [n for n in kinds if "{" + n + "}" in path]
        if not names:
            continue
        url = path.replace("{" + names[0] + "}", str(ids[kinds[names[0]]]))
        url = url.replace("{exercise_id}", "filter-1-1").replace("{number}", "1")
        assert "{" not in url, f"teach this test about {path}"
        for method in operations:
            r = b.request(method.upper(), url, json=None if method in {"get", "delete"} else bodies.get(url.split("/")[-1], {"name": "stolen", "keep": []}),
                          params={"q": "churn"})
            assert r.status_code in {400, 404}, f"{method} {path} -> {r.status_code} {r.text[:200]}"
            seen += 1
    assert seen > 20
    for path in ("datasets", "models", "dashboards", "documents", "agent/runs", "autopilot/sessions"):
        assert a.get(f"/api/{path}").json(), f"{path} lost its data"
    assert a.get("/api/dashboards").json()[0]["name"] == "Mine"


def test_saved_files_belong_to_one_account(two):
    a, b, ids = two
    events = a.post("/api/autopilot/message", json={"text": "make a full report", "model": "builtin", "dataset_id": ids["dataset"]}).text
    name = a.get("/api/files").json()[0]["path"]
    assert name in events and a.get(f"/api/files/{name}").status_code == 200
    assert b.get("/api/files").json() == []
    folder = settings.storage_dir / "workspace"
    owner = next(p.name for p in folder.glob("account_*") if (p / name).exists())
    for path in (name, f"..%2F{owner}%2F{name}", f"%2e%2e/{owner}/{name}"):
        assert b.get(f"/api/files/{path}").status_code in {400, 404}, path
        assert b.delete(f"/api/files/{path}").status_code in {400, 404}, path
    assert (folder / owner / name).exists()


def test_agent_and_sql_cannot_name_other_peoples_tables(two):
    a, b, ids = two
    r = b.post("/api/dashboards", json={"name": "x", "tiles": [{"title": "t", "kind": "table", "sql": "SELECT * FROM customer_churn"}]})
    assert r.status_code == 400 and "Unknown table" in r.text
    r = b.post("/api/agent/run", json={"dataset_id": ids["dataset"], "question": "churn rate"})
    assert r.status_code == 404
    r = b.post("/api/autopilot/message", json={"text": "churn rate by contract", "model": "builtin"})
    assert "Load a dataset first" in r.text
    r = b.post("/api/autopilot/message", json={"text": "hello", "model": "builtin", "session_id": ids["chat"]})
    assert r.status_code == 404


def test_not_signed_in_gets_nothing(two):
    from fastapi.testclient import TestClient

    from app.main import app
    c = TestClient(app)
    assert c.get("/api/datasets").status_code == 401
    assert c.post("/api/autopilot/message", json={"text": "hi"}).status_code == 401
    assert c.get("/api/auth/me").json()["user"] is None
    with SessionLocal() as db:  # code that forgets who is asking finds nothing and cannot write
        assert db.scalars(select(Dataset)).all() == []
        db.add(Dataset(project_id=1, file_name="x", table_name="x", file_path="x", rows=1, columns=1))
        with pytest.raises(Exception, match="No signed-in user"):
            db.commit()


def test_other_sites_cannot_post_with_the_cookie(two):
    a, _, ids = two
    r = a.delete(f"/api/datasets/{ids['dataset']}", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403 and a.get(f"/api/datasets/{ids['dataset']}").status_code == 200


def test_passwords(two):
    from fastapi.testclient import TestClient

    from app.main import app
    c = TestClient(app)
    assert c.post("/api/auth/signup", json={"email": "c@example.com", "password": "short"}).status_code == 400
    assert c.post("/api/auth/signup", json={"email": "A@example.com ", "password": PASSWORD}).status_code == 400  # same address
    wrong = [c.post("/api/auth/signin", json={"email": e, "password": "wrong password"}).json()["detail"] for e in ("a@example.com", "nobody@example.com")]
    assert wrong[0] == wrong[1]
    with SessionLocal() as db:
        stored = db.scalar(select(User).where(User.email == "a@example.com")).password_hash
    assert PASSWORD not in stored and stored.startswith("scrypt$")
    for _ in range(10):
        last = c.post("/api/auth/signin", json={"email": "a@example.com", "password": "wrong password"})
    assert "Too many attempts" in last.text


def test_reset_link_works_once_and_signs_out_everywhere(two, monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app
    sent = []
    monkeypatch.setattr(accounts, "_send", lambda to, subject, text: "/reset" in text and sent.append(text))
    for k, v in (("smtp_host", "x"), ("mail_from", "x@x.co"), ("public_url", "https://qm.example")):
        object.__setattr__(settings, k, v)
    try:
        c = TestClient(app)
        c.post("/api/auth/signup", json={"email": "r@example.com", "password": PASSWORD})
        c = TestClient(app, base_url="https://testserver")
        c.post("/api/auth/signin", json={"email": "r@example.com", "password": PASSWORD})
        assert c.get("/api/datasets").status_code == 200
        assert c.post("/api/auth/forgot", json={"email": "nobody@example.com"}).json() == c.post("/api/auth/forgot", json={"email": "r@example.com"}).json()
        import time
        for _ in range(50):
            if sent:
                break
            time.sleep(0.02)
        token = sent[0].split("token=")[1].split()[0]
        assert len(sent) == 1 and "https://qm.example/reset" in sent[0]
        assert c.post("/api/auth/reset", json={"token": token, "password": "a brand new password"}).status_code == 200
        assert c.get("/api/datasets").status_code == 401
        assert c.post("/api/auth/reset", json={"token": token, "password": "another new password"}).status_code == 400
    finally:
        for k in ("smtp_host", "mail_from", "public_url"):
            object.__setattr__(settings, k, "")


def test_confirming_the_address_gives_the_full_allowance(two, monkeypatch):
    import re
    import time

    from fastapi.testclient import TestClient

    from app.main import app
    sent = []
    monkeypatch.setattr(accounts, "_send", lambda to, subject, text: sent.append(text))
    accounts.new_accounts.seen.clear()
    for k, v in (("smtp_host", "x"), ("mail_from", "x@x.co"), ("public_url", "https://qm.example")):
        object.__setattr__(settings, k, v)

    def token(n):
        for _ in range(100):
            if len(sent) >= n:
                break
            time.sleep(0.02)
        assert len(sent) == n
        return re.search(r"https://qm\.example/confirm\?token=(\S+)", sent[-1])[1]
    try:
        c = TestClient(app, base_url="https://testserver")
        c.post("/api/auth/signup", json={"email": "new@example.com", "password": PASSWORD})
        me = lambda: c.get("/api/auth/me").json()["user"]  # noqa: E731
        assert me()["confirmed"] is False and me()["limits"]["messages"] == 10
        assert c.post("/api/datasets/samples/customer_churn.csv").status_code == 200
        assert "Confirm your email" in c.post("/api/datasets/samples/customer_churn.csv").json()["detail"]
        first = token(1)
        assert c.post("/api/auth/confirm/resend").status_code == 200
        second = token(2)
        assert c.post("/api/auth/confirm", json={"token": first}).status_code == 400  # only the newest link works
        assert c.post("/api/auth/reset", json={"token": second, "password": "a brand new password"}).status_code == 400  # not a reset link
        assert TestClient(app).post("/api/auth/confirm", json={"token": second}).status_code == 200  # opened on another device
        assert me()["confirmed"] is True and me()["limits"]["messages"] == accounts.PLANS["free"]["messages"]
        assert c.post("/api/auth/confirm", json={"token": second}).status_code == 400
        assert TestClient(app).post("/api/auth/confirm/resend").status_code == 401
    finally:
        for k in ("smtp_host", "mail_from", "public_url"):
            object.__setattr__(settings, k, "")


def test_plan_limits(two, monkeypatch):
    _, b, _ = two
    monkeypatch.setitem(accounts.PLANS, "free", {"label": "Free", "datasets": 1, "upload_mb": 1, "messages": 4, "trainings": 0})
    assert b.post("/api/datasets/samples/customer_churn.csv").status_code == 200
    r = b.post("/api/datasets/samples/customer_churn.csv")
    assert r.status_code == 429 and "holds 1 datasets" in r.json()["detail"]
    codes = [b.post("/api/autopilot/message", json={"text": "how many rows", "model": "builtin"}).status_code for _ in range(5)]
    assert 200 in codes and codes[-1] == 429
    assert b.get("/api/auth/me").json()["user"]["used"]["messages"] == 4


def test_deleting_an_account_removes_its_data(two):
    from pathlib import Path
    a, _, ids = two
    with SessionLocal() as db:
        uid = db.scalar(select(User.id).where(User.email == "a@example.com"))
        with tenancy.act_as(uid):
            path = Path(db.get(Dataset, ids["dataset"]).file_path)
    accounts.tries_account.seen.clear()
    assert path.is_file()
    assert a.post("/api/auth/delete", json={"password": "wrong password"}).status_code == 400
    assert a.post("/api/auth/delete", json={"password": PASSWORD}).status_code == 200
    assert not path.exists() and a.get("/api/datasets").status_code == 401
    with SessionLocal() as db, tenancy.act_as(uid):
        assert db.scalars(select(Dataset)).all() == [] and db.get(User, uid) is None
