"""Dashboards: named lists of SQL tiles that are run again each time they are opened."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import Dashboard
from app.services import catalog, explore

MAX_TILES = 24


class Tile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: Annotated[str, Field(min_length=1, max_length=120)]
    kind: Literal["number", "bar", "hbar", "line", "table"] = "bar"
    sql: Annotated[str, Field(description="Read-only SELECT. Charts: x column first, then the number. number: one value")]
    percent: Annotated[bool, Field(description="The value is a fraction to show as a percentage")] = False


def get(db: Session, dashboard_id: int) -> Dashboard:
    row = db.get(Dashboard, dashboard_id)
    if row is None:
        have = ", ".join(f"{d.id} ({d.name})" for d in listing(db))
        raise ValueError(f"No dashboard {dashboard_id}. Available: {have or 'none'}.")
    return row


def listing(db: Session) -> list[Dashboard]:
    return list(db.scalars(select(Dashboard).order_by(Dashboard.updated_at.desc())))


def summary(d: Dashboard) -> dict:
    return {"id": d.id, "name": d.name, "tiles": len(d.tiles), "updated_at": d.updated_at.isoformat()}


def run_tile(db: Session, tile: dict, filters: dict[str, list[str]] | None = None) -> dict:
    out = catalog.execute(db, tile["sql"], filters=filters, audit=False, max_rows=500)
    if not out["ok"]:
        return {**tile, "error": " ".join(out["errors"])}
    r = out["result"]
    res = {**tile, "columns": r["columns"], "rows": r["rows"], "tables": out["tables"]}
    numeric = [i for i in range(len(r["columns"])) if any(row[i] is not None for row in r["rows"])
               and all(row[i] is None or isinstance(row[i], (int, float)) and not isinstance(row[i], bool) for row in r["rows"])]
    if tile["kind"] == "number":
        res["value"] = r["rows"][0][numeric[0]] if r["rows"] and numeric else None
        if r["rows"] and len(r["rows"]) > 1:
            res["error"] = "A number tile needs a query that returns one row."
    elif tile["kind"] != "table" and r["rows"]:
        y = next((i for i in numeric if i > 0), None)
        if y is None:
            res["error"] = "A chart needs a label column followed by a number column."
        else:
            res["data"] = [{"x": (str(row[0])[:10] if tile["kind"] == "line" else _label(row[0])), "y": row[y]} for row in r["rows"]]
            res["x_label"], res["y_label"] = r["columns"][0], r["columns"][y]
            starts = [row[0] for row in r["rows"]]
            if res["x_label"].endswith("_from") and len(starts) > 1 and all(isinstance(v, (int, float)) for v in starts):
                width = min(b - a for a, b in zip(starts, starts[1:]))  # bins of explore.views: show the whole range
                for d, v in zip(res["data"], starts):
                    d["x"] = f"{v:g} to {v + width:g}"
                res["x_label"] = res["x_label"].removesuffix("_from")
    return res


def _label(v) -> str:
    return "(missing)" if v is None else f"{v:g}" if isinstance(v, float) else str(v)


def _check(db: Session, tiles: list[Tile]) -> list[dict]:
    if len(tiles) > MAX_TILES:
        raise ValueError(f"A dashboard holds at most {MAX_TILES} tiles.")
    out = []
    for t in tiles:
        res = run_tile(db, t.model_dump())
        if "error" in res:
            raise ValueError(f"Tile '{t.title}': {res['error']}")
        out.append(t.model_dump())
    return out


def create(db: Session, name: str, tiles: list[Tile] | None = None, dataset: str | None = None, focus: str | None = None) -> Dashboard:
    """From given tiles, or built automatically from a dataset, or empty."""
    checked = _check(db, tiles or [])
    if not tiles and dataset:
        checked = explore.automatic(db, dataset, focus)[4]
    row = Dashboard(name=name.strip()[:200] or "Dashboard", tiles=checked)
    db.add(row)
    db.commit()
    return row


def add_tile(db: Session, dashboard_id: int, tile: Tile) -> Dashboard:
    row = get(db, dashboard_id)
    if len(row.tiles) >= MAX_TILES:
        raise ValueError(f"A dashboard holds at most {MAX_TILES} tiles.")
    row.tiles = [*row.tiles, *_check(db, [tile])]
    db.commit()
    return row


def filter_options(db: Session, tables: set[str]) -> list[dict]:
    """Columns worth filtering on: few values, or a date. A column in several tables filters all of them."""
    out: dict[str, dict] = {}
    for name, ds in catalog.tables(db).items():
        if name.lower() not in tables:
            continue
        for c in catalog.columns(ds):
            if c["semantic_type"] == "datetime" and c.get("min"):
                f = out.setdefault(c["name"], {"column": c["name"], "type": "date", "min": c["min"], "max": c["max"]})
                if f["type"] == "date":
                    f["min"], f["max"] = min(f["min"], c["min"]), max(f["max"], c["max"])
            elif c["semantic_type"] in {"categorical", "boolean"} and 2 <= c["unique"] <= 10:
                # top_values are JSON, where a DuckDB BOOLEAN prints as lower case
                values = [str(v["value"]).lower() if isinstance(v["value"], bool) else str(v["value"]) for v in c["top_values"]]
                f = out.setdefault(c["name"], {"column": c["name"], "type": "values", "values": []})
                if f["type"] == "values":
                    f["values"] += [v for v in values if v not in f["values"]]
    return sorted(out.values(), key=lambda f: f["type"] != "date")[:8]


def render(db: Session, row: Dashboard, filters: dict[str, list[str]] | None = None) -> dict:
    tiles = [run_tile(db, t, filters) for t in row.tiles]
    used = {t for x in tiles for t in x.get("tables", [])}
    return {"id": row.id, "name": row.name, "tiles": tiles, "filters": filter_options(db, used)}
