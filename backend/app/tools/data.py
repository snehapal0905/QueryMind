"""Tools that explore and query data."""
from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Annotated, Literal

import duckdb
import pandas as pd
from pydantic import Field

from app.ml import change, statistics
from app.rag import retrieval
from app.rag.chunking import infer_metrics
from app.rag.ingestion import ensure_indexed
from app.services import catalog, dashboards, data_engine, documents
from app.services import datasets as dataset_service
from app.sql import subset
from app.tools.registry import ToolContext, ToolError, tool

DatasetRef = Annotated[str, Field(description="Table name, file name or id of a dataset")]
SHOWN_ROWS = 50


Where = Annotated[str | None, Field(description="SQL condition to keep only some rows, such as region = 'North'")]


def frame(ctx: ToolContext, ref: str, where: str | None = None):
    """The rows keep their original index, also when filtered."""
    name, ds = catalog.resolve(ctx.db, ref)
    df = pd.read_parquet(ds.file_path)
    if not where:
        return name, ds, df
    try:
        condition = subset.checked(where, name, list(df.columns))
        con = data_engine._connect({name: Path(ds.file_path)})
        try:
            rows = con.execute(f'SELECT rowid FROM "{name}" WHERE {condition}').fetchnumpy()["rowid"]
        finally:
            con.close()
    except (ValueError, duckdb.Error) as exc:
        raise ToolError(str(exc).splitlines()[0]) from exc
    if not len(rows):
        raise ToolError(f"No rows match {subset.words(condition)}.")
    return name, ds, df.iloc[sorted(rows)]


def _copy_name(ctx: ToolContext, name: str, ending: str) -> str:
    """retail_plus, then retail_plus2: two copies with one name would be hard to tell apart."""
    base, taken, n = re.sub(rf"_{ending}\d*$", "", name) + f"_{ending}", set(catalog.tables(ctx.db)), 2
    out = base
    while out in taken:
        out, n = f"{base}{n}", n + 1
    return out


def save_frame(ctx: ToolContext, df: pd.DataFrame, name: str):
    """Store a DataFrame as a new dataset (profiled and searchable like an upload)."""
    stem = Path(name).stem or "result"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{stem}.parquet"
        data_engine.to_parquet(df, path)  # copes with columns of mixed types
        ds = dataset_service.ingest_file(ctx.db, path, path.name, index=False)
    table = next(n for n, d in catalog.tables(ctx.db).items() if d.id == ds.id)
    return {"id": ds.id, "table": table, "rows": ds.rows, "columns": ds.columns}


@tool(core=True)
def list_datasets(ctx: ToolContext) -> dict:
    """List every loaded dataset with its table name, size and columns."""
    return {"datasets": [{"id": d.id, "table": n, "file": d.file_name, "rows": d.rows,
                          "columns": [c["name"] for c in catalog.columns(d)][:60]}
                         for n, d in catalog.tables(ctx.db).items()]}


@tool(core=True)
def describe_dataset(ctx: ToolContext, dataset: DatasetRef) -> dict:
    """Column types, ranges, common values, missing data and ready-made metric formulas for one dataset. Call this before writing SQL for a table you have not seen."""
    name, ds = catalog.resolve(ctx.db, dataset)
    cols = []
    for c in catalog.columns(ds):
        item = {"name": c["name"], "type": c["semantic_type"]}
        if c.get("top_values"):
            item["values"] = [v["value"] for v in c["top_values"][:8]]
        elif c.get("min") is not None:
            item["range"] = [c["min"], c["max"]]
        if c["missing_pct"]:
            item["missing_pct"] = c["missing_pct"]
        cols.append(item)
    p = ds.profile
    return {"table": name, "rows": ds.rows, "columns": cols, "duplicate_rows": p.get("duplicate_rows"),
            "metrics": {m["name"]: m["sql"] for m in infer_metrics(name, catalog.columns(ds))},
            "strongest_correlations": p.get("correlations", [])[:5]}


_NOT_ADDITIVE = ("avg", "average", "mean", "median", "min", "max", "rate", "pct", "percent", "share", "ratio", "price", "score")


def _derived(columns: list[str], rows: list[list]) -> dict:
    """Total, shares and change for a simple label + numbers result, computed here so that no model
    has to do the arithmetic. Shares are of the rows returned, which the key name says."""
    if not 2 <= len(rows) <= SHOWN_ROWS or len(columns) != 2:
        return {}
    label, value = [r[0] for r in rows], [r[1] for r in rows]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value) or len(set(map(str, label))) < len(label):
        return {}
    out: dict = {}
    if min(value) >= 0 and sum(value) > 0 and not any(w in columns[1].lower() for w in _NOT_ADDITIVE):
        out["total_of_these_rows"] = round(sum(value), 2)
        out["percent_of_these_rows"] = {str(k): round(100 * v / sum(value), 1) for k, v in zip(label, value)}
    dated = all(re.match(r"(19|20)\d\d(-\d\d|$)", str(k)) for k in label)
    if dated:
        first, last = sorted(zip(map(str, label), value))[:: len(label) - 1]
        if first[1]:
            out["percent_change"] = {"from": first[0][:10], "to": last[0][:10], "value": round(100 * (last[1] / first[1] - 1), 1)}
    return {"derived": out} if out else {}


@tool(core=True)
def run_sql(ctx: ToolContext,
            sql: Annotated[str, Field(description="One read-only DuckDB SELECT. Any loaded tables can be joined.")]) -> dict:
    """Run a read-only DuckDB SQL query over the loaded datasets. Use it for every total, average, share, ranking or trend; do arithmetic in SQL rather than in your head."""
    out = catalog.execute(ctx.db, sql, question="(agent)")
    if not out["ok"]:
        raise ToolError(" ".join(out["errors"]))
    r = out["result"]
    res = {"columns": r["columns"], "rows": r["rows"][:SHOWN_ROWS]}
    if not r["truncated"]:
        res["row_count"] = r["row_count"]
    elif "total_rows" in r:
        res["row_count"] = r["total_rows"]
    if not r["truncated"]:
        res.update(_derived(r["columns"], r["rows"]))
    if r["truncated"]:
        total = f"{r['total_rows']} rows in total" if "total_rows" in r else "more rows than could be read"
        res["note"] = f"The query matches {total}. Only the first {SHOWN_ROWS} are shown; aggregate to use them all."
    elif r["row_count"] > SHOWN_ROWS:
        res["note"] = f"Showing the first {SHOWN_ROWS} of {r['row_count']} rows."
    elif r["row_count"] == 0:
        res["note"] = "No rows matched. Check the filter values with describe_dataset."
    return res


@tool(core=True)
def create_chart(ctx: ToolContext,
                 sql: Annotated[str, Field(description="SELECT returning the x column first, then the y column")],
                 title: str,
                 kind: Literal["bar", "hbar", "line"] = "bar") -> dict:
    """Show the person a chart of a query result. Use line for time, bar for categories, hbar for long labels."""
    out = catalog.execute(ctx.db, sql, question="(chart)")
    if not out["ok"]:
        raise ToolError(" ".join(out["errors"]))
    r = out["result"]
    if len(r["columns"]) < 2 or not r["rows"]:
        raise ToolError("A chart needs at least two columns and one row.")
    y = next((i for i in range(1, len(r["columns"]))
              if all(isinstance(row[i], (int, float)) or row[i] is None for row in r["rows"])), None)
    if y is None:
        raise ToolError("The second column must be numeric.")
    limit = 400 if kind == "line" else 40
    data = [{"x": str(row[0])[:10] if kind == "line" else str(row[0]), "y": row[y]} for row in r["rows"][:limit]]
    ctx.charts.append({"type": kind, "title": title, "x_label": r["columns"][0], "y_label": r["columns"][y], "data": data,
                       "sql": sql})  # lets the person pin it to a dashboard
    return {"shown": True, "points": len(data), "data": [[d["x"], d["y"]] for d in data[:SHOWN_ROWS]]}


@tool()
def plot(ctx: ToolContext, dataset: DatasetRef,
         kind: Annotated[Literal["histogram", "box", "scatter", "correlation"], Field(description="box also lists outliers by the 1.5 x IQR rule")],
         x: Annotated[str | None, Field(description="Number column. Not needed for correlation")] = None,
         y: Annotated[str | None, Field(description="Second number column, for scatter")] = None,
         by: Annotated[str | None, Field(description="Group column, for box")] = None,
         where: Where = None) -> dict:
    """Show the spread of one column, two columns against each other, or all correlations, with the facts in words. For totals and averages use create_chart."""
    from app.services import plots
    _, ds, df = frame(ctx, dataset, where)
    for c in (x, y, by):
        if c and c not in df.columns:
            raise ToolError(f"Unknown column '{c}'. Columns: {', '.join(df.columns)}.")
    if kind == "correlation":
        facts, chart = plots.correlations(df, [c["name"] for c in catalog.columns(ds) if c["semantic_type"] == "numeric"])
    elif not x or kind == "scatter" and not y:
        raise ToolError("Name the column to plot." if kind != "scatter" else "Name two number columns, x and y.")
    elif kind == "scatter":
        facts, chart = plots.scatter(df, x, y)
    else:
        facts, chart = plots.histogram(df, x) if kind == "histogram" else plots.box(df, x, by)
    if where:
        chart["title"] += f", {subset.words(where)}"
    ctx.charts.append(chart)
    return {**facts, **({"only_rows_where": subset.words(where), "rows_used": len(df)} if where else {})}


@tool()
def describe_numbers(ctx: ToolContext, dataset: DatasetRef,
                     column: Annotated[str | None, Field(description="Leave empty for a table of all number columns")] = None,
                     confidence: Annotated[float, Field(gt=0.5, lt=1)] = 0.95,
                     z_score: Annotated[bool, Field(description="Only z-scores: of `value`, or of the extreme values")] = False,
                     value: float | None = None,
                     focus: Annotated[Literal["mode", "range", "iqr", "skewness", "kurtosis", "standard_error", "ci"] | None, Field(description="Measure to say first")] = None,
                     where: Where = None) -> dict:
    """Descriptive statistics: mean, median, mode, spread, skewness, standard error and a confidence interval of the mean."""
    from app.ml import classroom
    _, ds, df = frame(ctx, dataset, where)
    if column is None:
        out = classroom.overview(df, [c["name"] for c in catalog.columns(ds) if c["semantic_type"] == "numeric"])
    elif column not in df.columns:
        raise ToolError(f"Unknown column '{column}'. Columns: {', '.join(df.columns)}.")
    else:
        out = classroom.z_scores(df, column) if z_score and value is None else classroom.describe(df, column, confidence, value, focus)
    return {**out, **({"only_rows_where": subset.words(where)} if where else {})}


@tool()
def statistical_test(ctx: ToolContext, dataset: DatasetRef,
                     test: Literal["t_test", "anova", "chi_square", "normality", "regression", "probability"],
                     column: Annotated[str | None, Field(description="The number to test; for chi_square a category")] = None,
                     by: Annotated[str | None, Field(description="Group column")] = None,
                     mean: Annotated[float | None, Field(description="t_test of one mean against this number")] = None,
                     inputs: Annotated[list[str] | None, Field(description="Input columns for regression")] = None,
                     where: Where = None) -> dict:
    """A named test written out as in a statistics course: null hypothesis, numbers, conclusion. For probability, `where` is the event. When no test is named, use compare_groups."""
    from app.ml import classroom
    _, _, df = frame(ctx, dataset, None if test == "probability" else where)
    for c in (column, by, *(inputs or [])):
        if c and c not in df.columns:
            raise ToolError(f"Unknown column '{c}'. Columns: {', '.join(df.columns)}.")
    if test == "probability":
        if not where:
            raise ToolError("Give the event as `where`.")
        return classroom.probability(len(frame(ctx, dataset, where)[2]), len(df), subset.words(where))
    if not column or test in {"anova", "chi_square"} and not by or test == "regression" and not inputs:
        raise ToolError("This test needs " + {"anova": "column and by", "chi_square": "column and by", "regression": "column and inputs"}.get(test, "column") + ".")
    out = {"t_test": lambda: classroom.t_test(df, column, by, mean), "anova": lambda: classroom.anova(df, column, by),
           "chi_square": lambda: classroom.chi_square(df, column, by), "normality": lambda: classroom.normality(df, column),
           "regression": lambda: classroom.regression(df, column, inputs)}[test]()
    return {**out, **({"only_rows_where": subset.words(where)} if where else {})}


@tool()
def find_relationships(ctx: ToolContext) -> dict:
    """Find which datasets can be joined and on which columns, by comparing the actual values. Use it before joining tables."""
    return {"relationships": catalog.relationships(ctx.db)}


@tool()
def search_knowledge(ctx: ToolContext, dataset: DatasetRef, query: str) -> dict:
    """Search one dataset's columns, metric definitions and past successful queries. Useful when a table has many columns."""
    _, ds = catalog.resolve(ctx.db, dataset)
    ensure_indexed(ds)
    c = retrieval.build_context(ds.id, query)
    return {"matches": [h["text"] for h in c["hits"]], "past_queries": c["examples"]}


@tool()
def search_documents(ctx: ToolContext, query: str, limit: Annotated[int, Field(ge=1, le=15)] = 5) -> dict:
    """Search the text of added documents (PDF, Word, Markdown). Quote the file name and page when you use a result."""
    hits = documents.search(ctx.db, query, limit)
    return {"results": hits} if hits else {"results": [], "note": "No documents matched, or none have been added."}


@tool(core=True)
def compare_groups(ctx: ToolContext, dataset: DatasetRef,
                   value: Annotated[str, Field(description="Column to compare")],
                   group: Annotated[str, Field(description="Column that defines the groups")], where: Where = None) -> dict:
    """Test whether a column really differs between groups (t-test, Kruskal-Wallis or chi-square, with effect size). Use it before calling a difference significant."""
    _, ds, df = frame(ctx, dataset, where)
    for c in (value, group):
        if c not in df.columns:
            raise ToolError(f"Unknown column '{c}'. Columns: {', '.join(df.columns)}.")
    return {**statistics.compare_groups(df, value, group), **({"only_rows_where": subset.words(where)} if where else {})}


@tool()
def test_relationship(ctx: ToolContext, dataset: DatasetRef,
                      a: Annotated[str, Field(description="Column or metric (revenue, churn_rate)")],
                      b: Annotated[str, Field(description="Column or metric")], where: Where = None) -> dict:
    """Are two things related? Correlation for two numbers, otherwise a test of the difference between groups, with effect size. Use it for "does X affect Y"."""
    name, ds, df = frame(ctx, dataset, where)
    only = {"only_rows_where": subset.words(where)} if where else {}
    metrics = change.measures(name, catalog.columns(ds))
    d = pd.DataFrame(index=df.index)
    for x in (a, b):
        if x in df.columns:
            d[x] = df[x]
        elif x in metrics and not metrics[x].distinct:
            d[x] = change.load(Path(ds.file_path), name, metrics[x])["__v"].to_numpy()[df.index]
        else:
            raise ToolError(f"Unknown column or metric '{x}'. Columns: {', '.join(df.columns)}. Metrics: {', '.join(metrics)}.")
    number = {x: pd.api.types.is_numeric_dtype(d[x]) and not pd.api.types.is_bool_dtype(d[x]) and d[x].nunique() > 2 for x in (a, b)}
    if all(number.values()):
        r = statistics.correlate(d, a, b)
        ctx.charts.append({"type": "bar", "title": f"Average {b.replace('_', ' ')} for low to high {a.replace('_', ' ')}", "x_label": a, "y_label": f"average {b}",
                           "data": r["by_level"]})
        return {**r, **only}
    value, group = (a, b) if number[a] else (b, a) if number[b] else (a, b)
    return {**statistics.compare_groups(d, value, group), **only}


@tool()
def find_drivers(ctx: ToolContext, dataset: DatasetRef,
                 measure: Annotated[str, Field(description="Metric such as churn_rate or revenue, or \"average COLUMN\"")]) -> dict:
    """What is a number related to? Tests every column and reports the ones with a clear difference, with the highest and lowest group. Use it for "what drives X" and "how can I reduce X"."""
    from app.services import html_report
    a = html_report.analyse(ctx.db, dataset, measure)
    clear = [f["column"] for f in a["ranked"] if f["clear"]]
    for t in a["tiles"]:
        if t["kind"] in {"bar", "hbar"} and t.get("data") and any(t["title"].endswith(f" by {c.replace('_', ' ')}") for c in clear[:2]):
            ctx.charts.append({"type": t["kind"], **{k: t[k] for k in ("title", "x_label", "y_label", "data", "sql", "percent") if k in t}})
    return {"measure": a["measure"].label, "related_columns": clear, "findings": a["findings"],
            "not_related": [f["column"] for f in a["ranked"] if not f["clear"]],
            "note": "These columns go together with the number. That does not prove they cause it: test a change on a small group before you roll it out."}


@tool(core=True)
def explain_change(ctx: ToolContext, dataset: DatasetRef,
                   measure: Annotated[str, Field(description="Metric name from describe_dataset (revenue, churn_rate), \"average COLUMN\", \"total COLUMN\" or rows")],
                   b: Annotated[str | None, Field(description="The side to explain: a period (2024, 2024-Q2, 2024-05, 2024-05-01..2024-05-14) or a value of split_by. Default: last complete month")] = None,
                   a: Annotated[str | None, Field(description="What to compare it with. Default: the period before b")] = None,
                   split_by: Annotated[str | None, Field(description="Column holding a and b. Default: the date column")] = None) -> dict:
    """Explain why a number went up or down between two periods, or differs between two groups. Splits the difference over every column and reports only those that explain it better than chance. Use it for every "why did X change" question."""
    name, ds = catalog.resolve(ctx.db, dataset)
    res = change.explain(Path(ds.file_path), name, catalog.columns(ds), measure, a, b, split_by)
    if res["explained_by"]:
        f = res["explained_by"][0]
        ctx.charts.append({"type": "hbar", "title": f"Change in {res['measure'].replace('_', ' ')} by {f['column'].replace('_', ' ')}, {res['a']} to {res['b']}",
                           "x_label": f["column"], "y_label": "change", "data": [{"x": p["value"], "y": p["change"]} for p in f["parts"]]})
    return res


@tool(risk="write")
def create_dashboard(ctx: ToolContext, name: str,
                     tiles: Annotated[list[dashboards.Tile] | None, Field(description="Leave empty to build tiles automatically from `dataset`")] = None,
                     dataset: Annotated[str | None, Field(description="Dataset to build an automatic dashboard from")] = None) -> dict:
    """Save a dashboard the person can open and filter in the web app. Tiles store SQL, so they always show current data. Give either tiles or a dataset."""
    if not tiles and not dataset:
        raise ToolError("Give tiles, or a dataset to build them from.")
    row = dashboards.create(ctx.db, name, tiles, dataset)
    return {"dashboard_id": row.id, "name": row.name, "tiles": [t["title"] for t in row.tiles], "open": f"/dashboards/{row.id}"}


@tool(core=True)
def check_data_quality(ctx: ToolContext, dataset: DatasetRef) -> dict:
    """Find problems in a dataset: duplicates, missing values, outliers, numbers stored as text, inconsistent categories."""
    name, ds, df = frame(ctx, dataset)
    return {"table": name, **statistics.quality_report(df, ds.profile)}


@tool(risk="write")
def clean_dataset(ctx: ToolContext, dataset: DatasetRef,
                  steps: Annotated[list[Literal["drop_duplicates", "trim_text", "normalize_case", "parse_numbers",
                                                "fill_missing", "clip_outliers"]], Field(min_length=1)],
                  columns: Annotated[list[str] | None, Field(description="Limit to these columns; default all")] = None) -> dict:
    """Make a cleaned copy of a dataset. The original is never changed. Returns the new table name and a log of every change."""
    name, ds, df = frame(ctx, dataset)
    out, log = statistics.clean(df, list(steps), columns)
    return {"new_dataset": save_frame(ctx, out, _copy_name(ctx, name, "clean")), "made_from": ds.id, "changes": log}


@tool(risk="write")
def prepare_data(ctx: ToolContext, dataset: DatasetRef,
                 keep: Annotated[str | None, Field(description="SQL condition: keep only these rows")] = None,
                 remove: Annotated[str | None, Field(description="SQL condition: remove these rows")] = None,
                 drop_missing: Annotated[list[str] | None, Field(description="Remove rows with a missing value in these columns; [\"*\"] for any")] = None,
                 remove_outliers: Annotated[list[str] | None, Field(description="Remove rows outside 1.5 x IQR in these columns")] = None,
                 drop_columns: list[str] | None = None, keep_columns: list[str] | None = None,
                 rename: Annotated[dict[str, str] | None, Field(description="{old: new}")] = None,
                 fill: Annotated[dict[str, str] | None, Field(description="{column: mean, median, mode or a value} for missing cells")] = None,
                 scale: Annotated[dict[str, Literal["normalize", "standardize", "log"]] | None, Field(description="Adds a scaled column")] = None,
                 one_hot: Annotated[list[str] | None, Field(description="Adds one 0/1 column per value")] = None) -> dict:
    """Make a prepared copy of a dataset: choose rows and columns, rename, fill, scale, encode. The original is never changed."""
    from app.services import prepare
    name, ds, df = frame(ctx, dataset)
    try:
        out, log = prepare.run(df, name, keep, remove, drop_missing, remove_outliers, drop_columns, keep_columns, rename, fill, scale, one_hot)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    made = save_frame(ctx, out, _copy_name(ctx, name, "prepared"))
    # Metrics are worked out from column names, so a rename can change what "revenue" means.
    before = {m["name"]: m["sql"] for m in infer_metrics("t", catalog.columns(ds))}
    after = {m["name"]: m["sql"] for m in infer_metrics("t", catalog.columns(catalog.tables(ctx.db)[made["table"]]))}
    if before.get("revenue") and before["revenue"] != after.get("revenue") and (rename or drop_columns or keep_columns):
        log.append(f"**Take care:** revenue was {before['revenue']} and is now " + (after.get("revenue") or "not known") + ", because it is worked out from the column names")
    return {"new_dataset": made, "made_from": ds.id, "changes": log}


@tool(risk="write")
def add_column(ctx: ToolContext, dataset: DatasetRef,
               name: Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,40}$")],
               expression: Annotated[str, Field(description="DuckDB SQL giving one value per row, such as quantity * unit_price")]) -> dict:
    """Make a copy of a dataset with one calculated column added. The original is never changed."""
    from app.services import new_column
    table, ds, df = frame(ctx, dataset)
    if name.lower() in {str(c).lower() for c in df.columns}:
        raise ToolError(f"There is already a column '{name}'.")
    try:
        out = new_column.add(df, name, expression)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    values = out[name]
    return {"new_dataset": save_frame(ctx, out, _copy_name(ctx, table, "plus")), "made_from": ds.id, "column": name, "expression": expression,
            "empty": int(values.isna().sum()), "examples": [str(v) for v in values.dropna().head(3)]}


@tool(risk="write")
def save_query_as_dataset(ctx: ToolContext, sql: str,
                          name: Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_ ]{0,50}$")]) -> dict:
    """Save a query result as a new dataset, for example a joined or aggregated table to train a model on."""
    out = catalog.execute(ctx.db, sql, question=f"(save as {name})", max_rows=500_000)
    if not out["ok"]:
        raise ToolError(" ".join(out["errors"]))
    r = out["result"]
    if r["truncated"]:
        raise ToolError("The result has more than 500,000 rows. Aggregate or filter it first.")
    df = pd.DataFrame(r["rows"], columns=r["columns"])
    # Values passed through JSON-friendly types, so restore dates.
    for c in df.columns:
        s = df[c].dropna()
        if len(s) and s.map(lambda v: isinstance(v, str) and len(v) >= 10 and v[4:5] == "-" and v[7:8] == "-").all():
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return {"new_dataset": save_frame(ctx, df, name)}
