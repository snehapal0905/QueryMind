"""One definition per tool, used by the agent, the MCP server and the docs.

A tool is a typed Python function. Its name, docstring and annotations become the JSON schema,
arguments are validated by pydantic before it runs, and its `risk` decides who may call it:

    read     looks at data                      runs freely
    write    creates datasets, models, files    runs freely, only inside QueryMind's own storage
    execute  runs code or deletes               the person must approve each call
"""
from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, get_type_hints

from pydantic import BaseModel, ValidationError, create_model
from sqlalchemy.orm import Session

from app.config import settings

Risk = Literal["read", "write", "execute"]
REGISTRY: dict[str, "Tool"] = {}


class ToolError(ValueError):
    """A problem the model (or person) can fix; the message says how."""


@dataclass
class ToolContext:
    db: Session
    charts: list[dict] = field(default_factory=list)  # chart specs for the UI


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    risk: Risk
    fn: Callable[..., dict]
    args: type[BaseModel]
    core: bool   # part of the short list given to small local models
    local: bool  # needs local mode (files on the computer, or code)
    saves: bool  # writes a file for the person: needs local mode or accounts, so that files have an owner

    @property
    def schema(self) -> dict:
        s = self.args.model_json_schema()
        s.pop("title", None)
        for p in s.get("properties", {}).values():
            p.pop("title", None)
            # `str | None` becomes plain optional string: shorter, and small models handle it better.
            options = [o for o in p.get("anyOf", []) if o.get("type") != "null"]
            if len(options) == 1:
                p.pop("anyOf")
                p.update(options[0])
                if p.get("default", 0) is None:
                    p.pop("default")
        return s


def tool(risk: Risk = "read", core: bool = False, local: bool = False, saves: bool = False):
    def register(fn: Callable[..., dict]) -> Callable[..., dict]:
        hints = get_type_hints(fn, include_extras=True)
        fields: dict[str, Any] = {}
        for name, p in list(inspect.signature(fn).parameters.items())[1:]:  # first parameter is the context
            fields[name] = (hints[name], ... if p.default is inspect.Parameter.empty else p.default)
        args = create_model(f"{fn.__name__}_args", __config__={"extra": "forbid"}, **fields)
        REGISTRY[fn.__name__] = Tool(fn.__name__, inspect.getdoc(fn) or "", risk, fn, args, core, local, saves)
        return fn
    return register


def available(core_only: bool = False, allow_execute: bool = True) -> list[Tool]:
    return [t for t in REGISTRY.values()
            if (t.core or not core_only) and (settings.local_mode or not t.local)
            and (settings.local_mode or settings.accounts or not t.saves)
            and (t.risk != "execute" or allow_execute)
            and (t.name != "run_python" or settings.allow_python)]


def call(ctx: ToolContext, name: str, args: dict | None) -> dict:
    """Validate and run. Raises ToolError with a message meant for the caller to act on."""
    t = next((t for t in available() if t.name == name), None)
    if t is None:
        raise ToolError(f"No tool named '{name}'. Available: {', '.join(x.name for x in available())}.")
    try:
        parsed = t.args.model_validate(args or {})
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in exc.errors())
        raise ToolError(f"Invalid arguments for {name}: {problems}") from exc
    try:
        return t.fn(ctx, **{k: getattr(parsed, k) for k in type(parsed).model_fields})
    except ToolError:
        raise
    except (ValueError, KeyError, OSError) as exc:
        ctx.db.rollback()
        raise ToolError(str(exc).strip("'\"") or type(exc).__name__) from exc
