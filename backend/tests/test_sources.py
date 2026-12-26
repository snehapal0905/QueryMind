"""JSON, databases, workbooks with several sheets, and what a web link may reach."""
import sqlite3
from contextlib import closing

import httpx
import pandas as pd
import pytest

from app import tools
from app.config import settings
from app.database import SessionLocal
from app.services import data_engine, sources


@pytest.fixture
def ctx(client, monkeypatch, tmp_path):
    before = settings.local_mode, settings.folders
    object.__setattr__(settings, "local_mode", True)
    object.__setattr__(settings, "folders", str(tmp_path))
    db = SessionLocal()
    yield tools.ToolContext(db)
    db.close()
    object.__setattr__(settings, "local_mode", before[0])
    object.__setattr__(settings, "folders", before[1])


@pytest.mark.parametrize("name, text", [
    ("a.json", '[{"id": 1, "at": {"city": "Pune"}, "tags": ["x"]}, {"id": 2, "at": {"city": "Delhi"}, "tags": []}]'),
    ("b.json", '{"count": 2, "results": [{"id": 1, "at": {"city": "Pune"}}, {"id": 2, "at": {"city": "Delhi"}}]}'),
    ("c.jsonl", '{"id": 1, "at": {"city": "Pune"}}\n{"id": 2, "at": {"city": "Delhi"}}\n'),
    ("d.tsv", "id\tat_city\n1\tPune\n2\tDelhi\n"),
])
def test_records_become_rows(tmp_path, name, text):
    (tmp_path / name).write_text(text, encoding="utf-8")
    df = data_engine.read_file(tmp_path / name)
    assert df["at_city"].tolist() == ["Pune", "Delhi"] and df["id"].tolist() == [1, 2]


def test_sqlite_tables_become_joinable_datasets(ctx, tmp_path):
    with closing(sqlite3.connect(tmp_path / "shop.db")) as con:
        con.executescript("CREATE TABLE buyers(id INTEGER, city TEXT); INSERT INTO buyers VALUES (1,'Pune'),(2,'Delhi');"
                          "CREATE TABLE sales(buyer_id INTEGER, amount); INSERT INTO sales VALUES (1,10),(1,5),(2,'n/a');"
                          "CREATE TABLE blank(x INTEGER);")
    out = tools.call(ctx, "import_file", {"path": "shop.db"})
    assert {d["table"] for d in out["datasets"]} == {"buyers", "sales"} and out["empty_tables_skipped"] == ["blank"]
    r = tools.call(ctx, "run_sql", {"sql": "SELECT city, SUM(TRY_CAST(amount AS DOUBLE)) AS total FROM sales JOIN buyers ON buyer_id = id "
                                           "GROUP BY city ORDER BY total DESC NULLS LAST"})
    assert r["rows"][0] == ["Pune", 15.0]


def test_every_excel_sheet_is_loaded(ctx, tmp_path):
    with pd.ExcelWriter(tmp_path / "book.xlsx") as w:
        pd.DataFrame({"a": [1]}).to_excel(w, sheet_name="First", index=False)
        pd.DataFrame({"b": [2, 3]}).to_excel(w, sheet_name="Second one", index=False)
    assert [d["rows"] for d in tools.call(ctx, "import_file", {"path": "book.xlsx"})["datasets"]] == [1, 2]
    with pytest.raises(tools.ToolError, match="First, Second one"):
        tools.call(ctx, "import_file", {"path": "book.xlsx", "table": "Third"})


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/x.csv", "http://localhost:11434/api/tags", "http://10.0.0.5/a.csv", "http://192.168.1.1/", "http://[::1]/a",
    "http://169.254.169.254/latest/meta-data", "http://[::ffff:127.0.0.1]/a", "http://2130706433/", "http://0.0.0.0/",
    "file:///C:/Windows/win.ini", "ftp://example.com/a.csv", "http://user:pw@example.com/a.csv", "http://100.64.0.1/a",
])
def test_links_to_private_places_are_refused(ctx, url):
    with pytest.raises(tools.ToolError):
        tools.call(ctx, "import_url", {"url": url})


def _fake_web(monkeypatch, handler):
    real = httpx.Client
    monkeypatch.setattr(sources.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(sources.socket, "getaddrinfo",
                        lambda host, port, **kw: [(0, 0, 0, "", ("127.0.0.1" if host == "inside.test" else "93.184.216.34", port))])


def test_download_connects_to_the_checked_address(ctx, monkeypatch):
    seen = []

    def handler(request):
        seen.append((request.url.host, request.headers["host"], request.extensions["sni_hostname"]))
        if request.url.path == "/go":
            return httpx.Response(302, headers={"location": "https://files.test/data"})
        return httpx.Response(200, headers={"content-type": "text/csv"}, content=b"city,n\nPune,1\nDelhi,2\n")
    _fake_web(monkeypatch, handler)
    out = tools.call(ctx, "import_url", {"url": "https://start.test/go"})
    assert out["dataset"]["rows"] == 2
    assert seen == [("93.184.216.34", "start.test", "start.test"), ("93.184.216.34", "files.test", "files.test")]


def test_unreachable_address_falls_back_to_the_next(ctx, monkeypatch):
    def handler(request):
        if request.url.host == "93.184.216.34":
            raise httpx.ConnectTimeout("timed out")
        return httpx.Response(200, content=b"a,b\n1,2\n")
    _fake_web(monkeypatch, handler)
    monkeypatch.setattr(sources.socket, "getaddrinfo",
                        lambda host, port, **kw: [(0, 0, 0, "", (a, port)) for a in ("93.184.216.34", "93.184.216.35")])
    assert tools.call(ctx, "import_url", {"url": "https://start.test/x.csv"})["dataset"]["rows"] == 1


def test_redirect_to_a_private_address_is_refused(ctx, monkeypatch):
    _fake_web(monkeypatch, lambda r: httpx.Response(302, headers={"location": "http://inside.test/admin"}))
    with pytest.raises(tools.ToolError, match="private network"):
        tools.call(ctx, "import_url", {"url": "https://start.test/go"})


def test_download_needs_approval():
    assert tools.REGISTRY["import_url"].risk == "execute" and tools.REGISTRY["import_url"].local
