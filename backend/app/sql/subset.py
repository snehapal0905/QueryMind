"""Filters named in a question that is not answered with SQL: "outliers in charges for fiber customers"."""
from __future__ import annotations

import re

import sqlglot
from sqlglot import exp

from app.sql.conditions import date_conditions, flag_condition, numeric_conditions, value_conditions
from app.sql.phrasing import adapt
from app.sql.validator import validate_sql

_YES = {"yes", "true", "1", "y"}


def only_rows(question: str, table: str, profile: dict, skip: set[str] = frozenset()) -> tuple[str | None, list[str]]:
    """(a WHERE condition or None, notes on what could not be applied). `skip`: columns the question is about."""
    cols = profile["column_profiles"]
    q = adapt(question, profile).lower()
    numeric = [c["name"] for c in cols if c["semantic_type"] == "numeric"]
    q, where, having, notes = numeric_conditions(q, numeric)
    q, dates, _, more = date_conditions(q, table, [c["name"] for c in cols if c["semantic_type"] == "datetime"])
    where += dates
    split = {c["name"] for c in cols if re.search(rf"\b(?:by|per|across) (?:\w+ and )?{re.escape(c['name'].lower().replace('_', ' '))}\b", q.replace("_", " "))}
    where += value_conditions(q, cols, set(skip) | split, question)
    for c in cols:
        values = {str(v["value"]).lower() for v in c.get("top_values") or []}
        if c["semantic_type"] == "boolean" and c["name"] not in skip and c["name"] not in split and (yes := values & _YES) \
                and not any(w.startswith(f"{c['name']} ") for w in where):
            stem = r"\W+".join(re.escape(w) for w in c["name"].lower().split("_"))
            if found := flag_condition(q, c["name"], yes.pop(), rf"{stem}(?:e?d|s)?"):
                where.append(found)
    if having:
        notes.append("A condition on group totals was not applied here.")
    return " AND ".join(f"({w})" if len(where) > 1 else w for w in where) or None, notes + more


def checked(where: str, table: str, columns: list[str]) -> str:
    """The condition, parsed again. Raises ValueError unless it is one plain condition on this table's own columns."""
    sql = f'SELECT * FROM "{table}" WHERE ({where})'
    result = validate_sql(sql, {table: columns})
    if not result.ok:
        raise ValueError("The filter is not valid: " + " ".join(result.errors))
    tree = sqlglot.parse_one(sql, read="duckdb")
    extra = [k for k, v in tree.args.items() if v and k not in {"expressions", "from_", "where", "kind", "hint"}] if isinstance(tree, exp.Select) else ["union"]
    if extra or any(t.name != table for t in tree.find_all(exp.Table)):
        raise ValueError("The filter must be one condition, such as region = 'North'.")
    return tree.args["where"].this.sql(dialect="duckdb")


def words(where: str | None) -> str:
    """ "region is North", for the person."""
    if not where:
        return ""
    text = re.sub(r"LOWER\(CAST\((\w+) AS VARCHAR\)\)", r"\1", where)
    text = re.sub(r"DATE '([^']*)'|'([^']*)'", lambda m: m[1] or m[2], text)
    text = re.sub(r"\b(\w+) (NOT )?IN \(([^)]*)\)", lambda m: f"{m[1].replace('_', ' ')} is {'not ' if m[2] else ''}{m[3].replace(', ', ' or ')}", text)
    return re.sub(r"\b(\w+) (=|<>)", lambda m: f"{m[1].replace('_', ' ')} {'is' if m[2] == '=' else 'is not'}", text)
