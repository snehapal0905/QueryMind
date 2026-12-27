"""What is worth looking at in a dataset, decided by rules: the basis of automatic dashboards and reports."""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.database.models import Dataset
from app.ml import change, statistics
from app.services import catalog

TARGET = re.compile(r"churn|surviv|fraud|default|convert|cancel|attrition|target|returned|active", re.I)


def focus_measure(table: str, columns: list[dict], wanted: str | None = None) -> change.Measure:
    """The number the dataset is most likely about."""
    if wanted:
        return change.pick_measure(wanted, table, columns)
    options = change.measures(table, columns)
    # "total_charges" next to a churn flag is a detail of the customer, not the point of the table.
    rates = [m for k, m in options.items() if k.endswith("_rate") and m.average]
    timed = any(c["semantic_type"] == "datetime" for c in columns)
    target = next((m for m in rates if TARGET.search(m.name)), None)
    if target and not timed:
        return target
    if "revenue" in options:
        return options["revenue"]
    return target or next((m for k, m in options.items() if k.startswith("average ")), None) or next(iter(rates), options["rows"])


def sql_of(m: change.Measure) -> str:
    if m.distinct:
        return f"COUNT(DISTINCT {m.distinct})"
    return "COUNT(*)" if m.expr == "1" else f"{'AVG' if m.average else 'SUM'}({m.expr})"


def is_rate(m: change.Measure) -> bool:
    return m.average and m.name.endswith("_rate")


def alias(m: change.Measure) -> str:
    return m.name.replace(" ", "_")


def grain(columns: list[dict]) -> tuple[str, str] | None:
    """(date column, month/week/day) that gives a readable number of points."""
    c = next((c for c in columns if c["semantic_type"] == "datetime" and c.get("min")), None)
    if c is None:
        return None
    days = (pd.Timestamp(c["max"]) - pd.Timestamp(c["min"])).days
    return (c["name"], "year" if days > 365 * 8 else "month" if days > 150 else "week" if days > 45 else "day") if days >= 3 else None


def _step(lo: float, hi: float) -> float:
    """A round bin width giving about six bins."""
    raw = (hi - lo) / 6
    base = 10 ** math.floor(math.log10(raw))
    return next(base * f for f in (1, 2, 2.5, 5, 10) if base * f >= raw)


def related(df: pd.DataFrame, columns: list[dict], m: change.Measure) -> list[dict]:
    """Columns ranked by how strongly the measure differs between their values.

    Many columns are tried, so p-values are adjusted (Benjamini-Hochberg) before anything is called a difference."""
    used = set(re.findall(r"\w+", m.expr)) | {m.distinct}
    v = df["__v"]
    if m.distinct or v.nunique() < 2:
        return []
    found = []
    for c in columns:
        if c["name"] in used or c["semantic_type"] not in {"categorical", "boolean", "numeric"}:
            continue
        g = change._groups(df[c["name"]])
        if g is None:
            continue
        codes, labels = g
        if v.nunique() == 2 and v.groupby(codes).nunique().max() == 1:
            continue  # the measure under another name
        d = pd.DataFrame({"value": v.to_numpy(), "group": np.array(labels, dtype=object)[codes]})
        if v.nunique() == 2:
            d["value"] = d["value"].map(str)
        try:
            r = statistics.compare_groups(d, "value", "group")
        except ValueError:
            continue
        found.append({"column": c["name"], "type": c["semantic_type"], "p": r["p_value"], "effect": r["effect_size"] or 0,
                      "effect_label": r["effect_label"], "effect_name": r["effect_name"]})
    adjusted, low = {}, 1.0
    for rank, f in sorted(enumerate(sorted(found, key=lambda f: f["p"]), 1), reverse=True):
        low = min(low, f["p"] * len(found) / rank)
        adjusted[f["column"]] = low
    for f in found:
        f["p_adjusted"] = adjusted[f["column"]]
        f["clear"] = f["p_adjusted"] < 0.05 and f["effect_label"] != "negligible"
    # Effect sizes of different tests are not on one scale, so the label comes first.
    order = {"large": 0, "medium": 1, "small": 2, "negligible": 3}
    return sorted(found, key=lambda f: (not f["clear"], order[f["effect_label"]], -abs(f["effect"])))


def duplicates(df: pd.DataFrame, columns: list[dict], m: change.Measure, path, table: str) -> list[str]:
    """Columns that are the yes/no measure under another name ("alive" for "survived"). A model must not see them."""
    if not is_rate(m):
        return []
    v = change.load(path, table, m)["__v"]
    own = set(re.findall(r"\w+", m.expr))
    return [c["name"] for c in columns if c["name"] not in own and c["semantic_type"] in {"boolean", "categorical"}
            and v.groupby(df[c["name"]].astype(str).to_numpy()).nunique().max() == 1]


def views(table: str, ds: Dataset, m: change.Measure, ranked: list[dict]) -> list[dict]:
    """Tiles (title, kind, sql) for this dataset."""
    columns = catalog.columns(ds)
    options = change.measures(table, columns)
    tiles, seen = [], set()

    def number(x: change.Measure) -> None:
        if sql_of(x) not in seen and len(seen) < 4:
            seen.add(sql_of(x))
            tiles.append({"title": x.label.capitalize(), "kind": "number", "percent": is_rate(x),
                          "sql": f"SELECT {sql_of(x)} AS {alias(x)} FROM {table}"})
    number(m)
    for x in options.values():
        named = is_rate(x) and not re.search(r"= '(yes|true|1|y)'", x.expr)  # "sex rate" says nothing
        if not x.name.startswith(("total ", "average ")) and not named:
            number(x)
    for x in options.values():
        if x.name.startswith("average "):
            number(x)
    if g := grain(columns):
        column, unit = g
        tiles.append({"title": f"{m.label.capitalize()} by {unit}", "kind": "line", "percent": is_rate(m),
                      "sql": f"SELECT CAST(DATE_TRUNC('{unit}', {column}) AS DATE) AS {unit}, {sql_of(m)} AS {alias(m)} FROM {table} "
                             f"WHERE {column} IS NOT NULL GROUP BY 1 ORDER BY 1"})
    by_name = {c["name"]: c for c in columns}
    count = "" if m.expr == "1" else ", COUNT(*) AS n_rows"  # an average of 3 rows should be recognisable as one
    order = [f["column"] for f in ranked if f["effect_label"] != "negligible"] or [f["column"] for f in ranked]
    order += [c["name"] for c in columns if c["semantic_type"] in {"categorical", "boolean"} and c["name"] not in order
              and c["name"] not in re.findall(r"\w+", m.expr)]
    for name in order[:6]:
        c = by_name[name]
        title = f"{m.label.capitalize()} by {name.replace('_', ' ')}"
        if c["semantic_type"] == "numeric" and c["unique"] > 8:
            if c["max"] == c["min"]:
                continue
            w = _step(c["min"], c["max"])
            tiles.append({"title": title, "kind": "bar", "percent": is_rate(m),
                          "sql": f"SELECT FLOOR({name} / {w:g}) * {w:g} AS {name}_from, {sql_of(m)} AS {alias(m)}{count} FROM {table} "
                                 f"WHERE {name} IS NOT NULL GROUP BY 1 ORDER BY 1"})
        else:
            ordered = c["semantic_type"] == "numeric"
            tiles.append({"title": title, "kind": "bar" if ordered else "hbar", "percent": is_rate(m),
                          "sql": f"SELECT {name}, {sql_of(m)} AS {alias(m)}{count} FROM {table} WHERE {name} IS NOT NULL "
                                 f"GROUP BY 1 ORDER BY {'1' if ordered else '2 DESC'} LIMIT 15"})
    return tiles


def automatic(db: Session, ref: str, focus: str | None = None) -> tuple[str, Dataset, change.Measure, list[dict], list[dict]]:
    from pathlib import Path
    table, ds = catalog.resolve(db, ref)
    m = focus_measure(table, catalog.columns(ds), focus)
    df = change.load(Path(ds.file_path), table, m)
    ranked = related(df[df["__v"].notna()].reset_index(drop=True), catalog.columns(ds), m)
    return table, ds, m, ranked, views(table, ds, m, ranked)
