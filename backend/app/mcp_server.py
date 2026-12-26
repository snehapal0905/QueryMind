"""QueryMind as an MCP server: the same toolbox for Claude Desktop, Claude Code, Cursor, VS Code ...

    querymind mcp                 stdio (what desktop clients start)
    http://localhost:8000/mcp     streamable HTTP, while `querymind serve` is running

run_python and delete_dataset are left out unless started with --allow-execute, because over
MCP the approval step belongs to the client and QueryMind cannot see whether it happened.
"""
from __future__ import annotations

import inspect
import json
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as MCPToolError
from mcp.types import ToolAnnotations

from app import tools
from app.agents.autopilot import data_summary
from app.database import SessionLocal, init_db

INSTRUCTIONS = """QueryMind analyses data on the person's computer. Start with list_datasets; load files with
import_file (list_files shows what is reachable). Look at describe_dataset before writing SQL, and use its metric
formulas. run_sql is DuckDB, read-only, and can join any loaded tables. train_model saves the best model;
predict_with_model and predict_one apply it. Take numbers from tool results rather than estimating them."""


def _wrap(t: tools.Tool):
    def run(**kwargs) -> dict[str, Any]:
        db = SessionLocal()
        try:
            # Through JSON so numpy numbers and dates become plain values.
            return json.loads(json.dumps(tools.call(tools.ToolContext(db), t.name, kwargs), default=str))
        except tools.ToolError as exc:
            raise MCPToolError(str(exc)) from exc
        finally:
            db.close()
    params = list(inspect.signature(t.fn, eval_str=True).parameters.values())[1:]
    run.__name__, run.__doc__ = t.name, t.description
    run.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [p.replace(kind=inspect.Parameter.KEYWORD_ONLY) for p in params], return_annotation=dict[str, Any])
    run.__annotations__ = {p.name: p.annotation for p in params} | {"return": dict[str, Any]}
    return run


def build(allow_execute: bool = False) -> MCPServer:
    init_db()
    server = MCPServer("querymind", title="QueryMind", instructions=INSTRUCTIONS)
    for t in tools.available(allow_execute=allow_execute):
        server.add_tool(_wrap(t), name=t.name, title=t.name.replace("_", " ").capitalize(), description=t.description,
                        annotations=ToolAnnotations(read_only_hint=t.risk == "read", destructive_hint=t.risk == "execute",
                                                    open_world_hint=t.name == "run_python"))

    @server.resource("querymind://datasets", title="Loaded datasets", mime_type="text/plain")
    def datasets() -> str:
        """Every loaded table with its columns, common values and metric formulas."""
        db = SessionLocal()
        try:
            return data_summary(db, compact=True)
        finally:
            db.close()

    @server.prompt(title="Analyse a dataset")
    def analyze(dataset: str, goal: str = "find what matters most") -> str:
        """A thorough first analysis of one dataset."""
        return (f"Analyse the QueryMind dataset '{dataset}'. Goal: {goal}.\n"
                "1. describe_dataset and check_data_quality; mention problems that could change conclusions.\n"
                "2. Pick the 3 to 5 questions that matter most for the goal and answer each with run_sql.\n"
                "3. Test any group difference you plan to report with compare_groups.\n"
                "4. If there is a date column, look at the trend; forecast only if it helps the goal.\n"
                "Finish with the main findings, the evidence for each, and what the data cannot show.")

    @server.prompt(title="Build a prediction model")
    def build_model(dataset: str, target: str) -> str:
        """Train a model responsibly, including a leakage check."""
        return (f"Build a model that predicts '{target}' from the QueryMind dataset '{dataset}'.\n"
                "1. describe_dataset, then list columns that would not be known at prediction time, or that are computed "
                "from the target. Leave those out of `features`.\n"
                "2. train_model. Compare it with the baseline and say plainly whether it is good enough to use.\n"
                "3. Explain the main drivers as associations, not causes.\n"
                "4. Show one example with predict_one.")
    return server
