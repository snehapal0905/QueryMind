"""Tools for files and code. Local mode only.

Reading is limited to QueryMind's workspace and folders the person granted with --folder.
Writing is limited to the workspace, so nothing outside it can be changed or overwritten.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from app.config import settings
from app.services import catalog, data_engine, datasets, documents, html_report, preferences, project_pack, python_runner
from app.services import sources
from app.tools.data import DatasetRef, frame, save_frame
from app.tools.registry import ToolContext, ToolError, tool

_SECRET = re.compile(r"(^\.)|(^id_(rsa|ed25519|ecdsa))|(credential|secret|password)|(\.(pem|key|pfx|p12|kdbx)$)", re.I)


def readable(path: str) -> Path:
    """Resolve a path (following links) and require it to be inside an allowed folder."""
    p = Path(path).expanduser()
    options = [p] if p.is_absolute() else [root / p for root in settings.allowed_folders]
    for option in options:
        real = option.resolve()
        for root in settings.allowed_folders:
            if real.is_relative_to(root):
                if any(_SECRET.search(part) for part in real.relative_to(root).parts):
                    raise ToolError(f"'{path}' looks like a secret or hidden file, so it cannot be read.")
                if real.exists():
                    return real
    raise ToolError(f"'{path}' was not found in the allowed folders: {', '.join(map(str, settings.allowed_folders))}. "
                    "The person can grant another folder with: querymind serve --folder PATH")


@tool(local=True)
def list_files(ctx: ToolContext,
               folder: Annotated[str | None, Field(description="Default: every allowed folder")] = None,
               pattern: Annotated[str, Field(description="Glob such as *.csv")] = "*") -> dict:
    """List files in the folders you may read (not recursive)."""
    if "/" in pattern or "\\" in pattern or ".." in pattern:
        raise ToolError("Use a simple pattern such as *.csv, and `folder` for the location.")
    roots = [readable(folder)] if folder else [r for r in settings.allowed_folders if r.is_dir()]
    items = []
    for root in roots:
        if not root.is_dir():
            raise ToolError(f"'{folder}' is a file, not a folder.")
        for p in sorted(root.glob(pattern)):
            if not _SECRET.search(p.name):
                items.append({"path": str(p), "folder": True} if p.is_dir() else {"path": str(p), "bytes": p.stat().st_size})
    return {"files": items[:200], **({"note": f"{len(items) - 200} more not shown"} if len(items) > 200 else {})}


@tool(local=True)
def read_text_file(ctx: ToolContext, path: str, start_line: Annotated[int, Field(ge=1)] = 1) -> dict:
    """Read a text file (up to 300 lines at a time)."""
    p = readable(path)
    if p.stat().st_size > 20_000_000:
        raise ToolError("File is too large to read as text. Import it as a dataset instead.")
    data = p.read_bytes()
    if b"\0" in data[:4096]:
        raise ToolError("This is a binary file. Use import_file for data or documents.")
    lines = data.decode("utf-8", "replace").splitlines()
    part = lines[start_line - 1:start_line + 299]
    return {"path": str(p), "text": "\n".join(part)[:20_000], "lines": f"{start_line}-{start_line + len(part) - 1} of {len(lines)}"}


@tool(risk="write", local=True)
def import_file(ctx: ToolContext, path: str,
                table: Annotated[str | None, Field(description="One sheet or database table. Default: all of them")] = None) -> dict:
    """Load a file from an allowed folder. CSV, TSV, JSON, Parquet, Excel (every sheet) and SQLite databases (every table) become datasets; PDF, Word, Markdown or text becomes a searchable document."""
    return _import(ctx, readable(path), table)


@tool(risk="execute", local=True)
def import_url(ctx: ToolContext, url: Annotated[str, Field(description="Public http(s) link to a data file or document")],
               table: str | None = None) -> dict:
    """Download one file from a public web link and load it like import_file. The person approves each download."""
    with sources.temporary_folder() as tmp:
        return _import(ctx, sources.download(url, Path(tmp)), table) | {"source": url}


MAX_TABLES = 20


def _import(ctx: ToolContext, p: Path, table: str | None) -> dict:
    names = sources.table_names(p)
    if table and table not in names:
        raise ToolError(f"'{table}' is not in {p.name}. " + (f"It has: {', '.join(names[:50])}." if names else "It holds a single table."))
    if p.suffix.lower() in sources.DATABASES and not names:
        raise ToolError(f"{p.name} has no tables.")
    if len(names) > 1 or p.suffix.lower() in sources.DATABASES:
        chosen = [table] if table else names[:MAX_TABLES]
        loaded, skipped = [], []
        for n in chosen:
            df = sources.read_table(p, n)
            if df.empty or not len(df.columns):
                skipped.append(n)
                continue
            df.columns = data_engine.safe_column_names(df.columns)
            loaded.append(save_frame(ctx, df, re.sub(r"[^A-Za-z0-9_ -]", "_", n)))
        if not loaded:
            raise ToolError(f"Nothing to load: {', '.join(skipped)} has no rows.")
        out: dict = {"datasets": loaded}
        if skipped:
            out["empty_tables_skipped"] = skipped
        if not table and len(names) > MAX_TABLES:
            out["not_loaded"] = names[MAX_TABLES:]
        return out
    if p.suffix.lower() in data_engine.ALLOWED_EXTENSIONS:
        made = datasets.ingest_upload(ctx.db, p, p.name, index=False)
        names = {d.id: n for n, d in catalog.tables(ctx.db).items()}
        loaded = [{"id": d.id, "table": names[d.id], "rows": d.rows, "columns": d.columns} for d in made]
        notes = list(dict.fromkeys(n for d in made for n in d.profile["read_notes"]))
        return {**({"dataset": loaded[0]} if len(loaded) == 1 else {"datasets": loaded}), **({"changed_while_reading": notes} if notes else {})}
    doc = documents.add(ctx.db, p)
    return {"document": {"id": doc.id, "name": doc.name, "chunks": doc.chunks}}


def _new_file(name: str) -> Path:
    """A path in the workspace that does not exist yet."""
    clean = re.sub(r"[^A-Za-z0-9._ -]", "_", Path(name).name).strip(". ") or "file"
    if re.match(r"(?i)^(con|prn|aux|nul|com\d|lpt\d)(\.|$)", clean):
        clean = f"_{clean}"
    folder = settings.workspace_dir
    folder.mkdir(parents=True, exist_ok=True)
    if settings.accounts and sum(p.stat().st_size for p in folder.iterdir() if p.is_file()) > 300_000_000:
        raise ToolError("Your saved files use more than 300 MB. Delete some on the Files page first.")
    path = folder / clean
    n = 2
    while path.exists():
        path = folder / f"{Path(clean).stem}_{n}{Path(clean).suffix}"
        n += 1
    return path


@tool(risk="write", saves=True)
def write_text_file(ctx: ToolContext, name: Annotated[str, Field(description="File name such as report.md")], text: str) -> dict:
    """Save text (a report, notes, code) as a new file in the workspace. Never overwrites: an existing name gets a number."""
    path = _new_file(name)
    path.write_text(text, encoding="utf-8")
    return {"file": path.name, "path": str(path), "characters": len(text)}


@tool(risk="write", saves=True)
def create_report(ctx: ToolContext, dataset: DatasetRef,
                  focus: Annotated[str | None, Field(description="Metric the report is about, such as revenue or churn_rate. Default: chosen automatically")] = None) -> dict:
    """Write a complete first analysis of a dataset (findings, charts, changes, data quality) as one HTML file that opens anywhere and can be shared."""
    name, text = html_report.build(ctx.db, dataset, focus)
    return write_text_file(ctx, name, text)


@tool(risk="write", saves=True)
def create_project(ctx: ToolContext, dataset: DatasetRef,
                   title: str | None = None, author: Annotated[str, Field(description="Name to put on the report and slides")] = "",
                   focus: Annotated[str | None, Field(description="Metric the project is about, such as revenue or churn_rate. Default: chosen automatically")] = None) -> dict:
    """Make a complete project from a dataset as one zip: runnable Jupyter notebook, Word report, PowerPoint slides, viva questions with answers, HTML report and the data. Trains a model when the metric is a yes/no rate. Use it for "make a project", "make a ppt" or "make a notebook"."""
    name, data, about = project_pack.build(ctx.db, dataset, title, author or preferences.get(ctx.db).name, focus)
    path = _new_file(name)
    path.write_bytes(data)
    return {"file": path.name, "path": str(path), **about}


@tool(risk="write", saves=True)
def export_dataset(ctx: ToolContext, dataset: DatasetRef, format: Literal["csv", "xlsx", "parquet"] = "csv") -> dict:
    """Save a dataset as a file in the workspace."""
    name, _, df = frame(ctx, dataset)
    path = _new_file(f"{name}.{format}")
    if format == "csv":
        df.to_csv(path, index=False, encoding="utf-8-sig")  # BOM so Excel reads it as UTF-8
    elif format == "xlsx":
        if len(df) > 1_048_575:
            raise ToolError("Excel files hold at most 1,048,575 rows. Use csv or parquet.")
        df.to_excel(path, index=False)
    else:
        df.to_parquet(path, index=False)
    return {"file": path.name, "path": str(path), "rows": len(df)}


@tool(risk="execute", local=True, core=True)
def run_python(ctx: ToolContext,
               code: Annotated[str, Field(description="Complete script. load('table') returns a DataFrame; print() what you need.")]) -> dict:
    """Run Python for work the other tools cannot do. pandas (pd), numpy (np), scikit-learn and matplotlib are available; load("table_name") returns a dataset. Print results; figures and files you save are kept. The person approves each run."""
    paths = {n: Path(d.file_path) for n, d in catalog.tables(ctx.db).items()}
    res = python_runner.run(code, paths)
    if not res["ok"]:
        raise ToolError(f"The code failed.\n{res['output'][-3000:]}")
    return res


@tool(risk="execute")
def delete_dataset(ctx: ToolContext, dataset: DatasetRef) -> dict:
    """Permanently delete one dataset from QueryMind. The person approves it first."""
    name, ds = catalog.resolve(ctx.db, dataset)
    datasets.delete_dataset(ctx.db, ds)
    return {"deleted": name}
