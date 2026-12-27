"""Growth, running totals and moving averages for the built-in rules.

The plain question ("revenue by month") is written first by the ordinary rules, then wrapped. Anything that is not fully
understood returns None, and the ordinary rules answer with their usual warning.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Callable

import sqlglot
from sqlglot import exp

_NUM = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "twelve": 12}
_UNIT = r"(day|week|month|quarter|year)"
_GRAIN = re.compile(r"\b(?:by|per|each|every|for each)\s+(day|week|month|quarter|year)\b|\b(daily|weekly|monthly|quarterly|yearly|annual)\b", re.I)
_ADVERB = {"daily": "day", "weekly": "week", "monthly": "month", "quarterly": "quarter", "yearly": "year", "annual": "year"}
_SAME_LAST_YEAR = re.compile(r"\b(?:year[- ](?:over|on)[- ]year|yoy|y-o-y)\b", re.I)
_STEP = re.compile(r"\b(day|week|month|quarter)[- ](?:over|on)[- ]\1\b|\b(mom|m-o-m|qoq|wow)\b", re.I)
_CHANGE = re.compile(r"\b(?:growth(?: rate| percent\w*)?|(?:percent\w*|%) (?:change|growth|increase)|grow(?:n|s|ing)?|grew)\b", re.I)
_MOVED = re.compile(r"\b(?:increased?|rose|risen|gone up|go up|went up)\b", re.I)
_FELL = re.compile(r"\b(?:(?:biggest|largest|highest|most|worst) (?:drop|decline|fall|decrease)|(?:dropped|declined|fell|decreased) (?:the )?most)\b", re.I)
_RUNNING = re.compile(r"\b(?:cumulative|running(?: total)?|year[- ]to[- ]date|ytd)\b(?: (?:sum|total))?(?: of)?", re.I)
_MOVING = re.compile(rf"\b(?:(\d+|{'|'.join(_NUM)})[- ]{_UNIT}s?[- ])?(?:moving|rolling) average\b(?: of)?", re.I)
_WHICH = re.compile(r"\b(?:which|what) (?!is\b|was\b|are\b|were\b)(\w+(?: (?!had\b|has\b|have\b|saw\b|did\b|show|got\b|is\b|was\b|gr[eo]w|fell\b|increased\b|dropped\b|declined\b|rose\b)\w+)?)"
                    r"(?: (?:had|has|have|saw|did|shows?|showed|got|is|was))?\b(?: the\b)?", re.I)
_LEAST = re.compile(r"\b(?:lowest|least|slowest|smallest|worst)\b", re.I)
_MOST = re.compile(r"\b(?:the )?(?:highest|most|fastest|biggest|largest|best|strongest)\b", re.I)
_YEAR = re.compile(r"\b(?:in|during|for)\s+((?:19|20)\d\d)\b", re.I)
_EDGES = re.compile(r"^(?:how much|by how much|show(?: me)?|what (?:is|was|are|were)|did|does|has|the|our|my|in|of|do|give me|percent\w*|%|rate|\s)+\b", re.I)


def _plain(q: str) -> str:
    """The question with the trend words gone."""
    q = re.sub(r"\s+", " ", q).strip(" ?.,")
    q = _EDGES.sub("", q)
    q = re.sub(r"\b(?:did|does|has|have|the|our)\b|\b(?:in|of|by|for)\s*$", " ", q)
    q = re.sub(r"\b(?:in|of|by|for)\s+(?=(?:in|of|by|for)\b)", " ", q)
    return re.sub(r"\s+", " ", q).strip(" ?.,")


def _measured(sql: str) -> tuple[exp.Select, str, str] | None:
    """A simple query with one label and one value: (query without its order and limit, label, value)."""
    tree = sqlglot.parse_one(sql, read="duckdb")
    if not (isinstance(tree, exp.Select) and len(tree.expressions) == 2 and tree.args.get("group") and isinstance(tree.args["from_"].this, exp.Table)):
        return None
    tree.set("order", None)
    tree.set("limit", None)
    return tree, tree.expressions[0].alias_or_name, tree.expressions[1].alias_or_name


def _ends(day: str, grain: str) -> tuple[date, date]:
    """First day of the period `day` is in, and first day of the next one."""
    d = date.fromisoformat(day[:10])
    if grain == "day":
        return d, d + timedelta(1)
    if grain == "week":
        start = d - timedelta(d.weekday())
        return start, start + timedelta(7)
    size = {"month": 1, "quarter": 3, "year": 12}[grain]
    first = (d.month - 1) // size * size
    after = d.year * 12 + first + size
    return date(d.year, first + 1, 1), date(after // 12, after % 12 + 1, 1)


def _partial(profile: dict, column: str, grain: str, year: int | None) -> list[str]:
    """Growth into or out of a period the data covers only in part is misleading."""
    col = next((c for c in profile["column_profiles"] if c["name"] == column), {})
    if not (col.get("min") and col.get("max")) or grain == "day":
        return []
    out = []
    start, end = _ends(col["max"], grain)
    if (end - date.fromisoformat(col["max"][:10])).days - 1 > 0.07 * (end - start).days and year in (None, start.year):
        out.append(f"The data ends on {col['max'][:10]}, so the last {grain} is not complete and its change is not a fair comparison.")
    start, end = _ends(col["min"], grain)
    if (date.fromisoformat(col["min"][:10]) - start).days > 0.07 * (end - start).days and year in (None, start.year, end.year):
        out.append(f"The data starts on {col['min'][:10]}, so the first {grain} is not complete and the change after it is not a fair comparison.")
    return out


def _pretty(sql: str) -> str:
    return sqlglot.parse_one(sql, read="duckdb").sql(dialect="duckdb", pretty=True)


def trend_sql(q: str, profile: dict, rules: Callable[[str], dict]) -> dict | None:
    """`rules` turns a plain question into SQL. None when this is not a trend question or a part of it is unclear."""
    dates = [c["name"] for c in profile["column_profiles"] if c["semantic_type"] == "datetime"]
    if not dates:
        return None
    q = " " + re.sub(r"\s+", " ", q.lower()).strip(" ?.!") + " "
    which = _WHICH.search(q)
    moving, running = _MOVING.search(q), _RUNNING.search(q)
    fell = _FELL.search(q)
    change = _CHANGE.search(q) or _STEP.search(q) or _SAME_LAST_YEAR.search(q) or fell or (
        _MOVED.search(q) if re.search(r"\bhow much\b", q) or which or _GRAIN.search(q) else None)
    if sum(map(bool, (moving, running, change))) != 1:
        return None

    # ---- the time step
    named = _GRAIN.search(q)
    grain = (named[1] or _ADVERB[named[2].lower()]) if named else None
    yearly = bool(_SAME_LAST_YEAR.search(q))
    if step := _STEP.search(q):
        grain = grain or step[1] or {"m": "month", "q": "quarter", "w": "week"}[step[2][0]]
    if moving and moving[2]:
        if grain not in (None, moving[2]):
            return None
        grain = moving[2]
    year = int(m[1]) if (m := _YEAR.search(q)) else None
    group = None
    if which and change:
        if which[1] in _ADVERB.values():
            grain = which[1]
        else:
            group = which[1]
    bare = q[:which.start()] + " " + q[which.end():] if which and change else q
    for pattern in (_MOVING, _RUNNING, _FELL, _CHANGE, _STEP, _SAME_LAST_YEAR, _GRAIN, *((_MOVED, _MOST, _LEAST) if change else ())):
        bare = pattern.sub(" ", bare)

    def ask(text: str) -> tuple | None:
        out = rules(text)
        if out["notes"]:
            return None
        found = _measured(out["sql"])
        # a bare row count means the measure was not found
        return (*found, out) if found and (found[2] != "row_count" or re.search(r"\b(rows?|records?|entries)\b", text)) else None

    # ---- growth of groups between two years
    by = re.search(r"\b(?:by|per|for each) (\w+(?: \w+)?)", bare)
    if change and not grain and (group or by):
        if year is None:
            return None
        plain = _plain(_YEAR.sub(" ", bare))
        text = f"{plain or 'revenue'} by {group}" if group else plain
        now, before = ask(f"{text} in {year}"), ask(f"{text} in {year - 1}")
        if not (now and before and now[1:3] == before[1:3]):
            return None
        a, label, value, out = now
        falling = fell or (which and _LEAST.search(q))
        sql = f"""SELECT n.{label}, p.{value} AS {value}_{year - 1}, n.{value} AS {value}_{year},
            ROUND(100.0 * (n.{value} - p.{value}) / NULLIF(p.{value}, 0), 1) AS growth_pct
            FROM ({a.sql(dialect='duckdb')}) AS n LEFT JOIN ({before[0].sql(dialect='duckdb')}) AS p ON p.{label} = n.{label}
            ORDER BY growth_pct {'ASC' if falling else 'DESC'} NULLS LAST LIMIT 50"""
        return {"sql": _pretty(sql), "generator": "rule-based", "notes": _partial(profile, dates[0], "year", year),
                "explanation": f"Compares {value.replace('_', ' ')} in {year} with {year - 1} for each {label.replace('_', ' ')}."}

    # ---- one row per period
    if change and not grain and (yearly or year or re.search(r"\bhow much\b", q)):
        grain = "year"
    grain = grain or "month"
    plain = _plain(_YEAR.sub(" ", bare))
    if not plain and change:
        plain = "revenue"
    got = ask(f"{plain} by {grain}")
    if not got:
        return None
    base, label, value, out = got
    if label != grain:
        return None
    column = next((c.name for c in base.expressions[0].find_all(exp.Column)), dates[0])
    inside = f"c.{grain} >= DATE '{year}-01-01' AND c.{grain} < DATE '{year + 1}-01-01'" if year else "TRUE"
    inner, name = base.sql(dialect="duckdb"), value.replace("_", " ")
    if change:
        offset = "1 YEAR" if yearly else {"quarter": "3 MONTH"}.get(grain, f"1 {grain.upper()}")
        falling = fell or (which and _LEAST.search(q))
        order = f"growth_pct {'ASC' if falling else 'DESC'} NULLS LAST" if which and not group else f"c.{grain}"
        sql = f"""SELECT c.{grain}, c.{value}, ROUND(100.0 * (c.{value} - p.{value}) / NULLIF(p.{value}, 0), 1) AS growth_pct
            FROM ({inner}) AS c LEFT JOIN ({inner}) AS p ON p.{grain} = c.{grain} - INTERVAL {offset}
            WHERE {inside} ORDER BY {order}"""
        text = f"Compares {name} in each {grain} with the same {grain} a year earlier." if yearly and grain != "year" else f"Compares {name} in each {grain} with the {grain} before."
        notes = _partial(profile, column, grain, year)
    elif running:
        if not re.search(r"\b(?:SUM|COUNT)\(", base.expressions[1].sql(dialect="duckdb")) or "customer" in value or "unique" in value:
            return None  # averages and distinct people cannot be added up
        restart = f"PARTITION BY date_trunc('year', c.{grain}) " if re.search(r"year[- ]to[- ]date|ytd", q) else ""
        sql = f"""SELECT c.{grain}, c.{value}, ROUND(SUM(c.{value}) OVER ({restart}ORDER BY c.{grain}), 2) AS running_total
            FROM ({inner}) AS c WHERE {inside} ORDER BY c.{grain}"""
        text, notes = f"Adds up {name} {grain} by {grain}{', starting again each year' if restart else ''}.", []
    else:
        n = int(moving[1]) if moving[1] and moving[1].isdigit() else _NUM.get(moving[1] or "", 3)
        if not 2 <= n <= 366:
            return None
        span = f"{(n - 1) * 3} MONTH" if grain == "quarter" else f"{n - 1} {grain.upper()}"
        over = f"OVER (ORDER BY c.{grain} RANGE BETWEEN INTERVAL {span} PRECEDING AND CURRENT ROW)"
        sql = f"""SELECT * FROM (SELECT c.{grain}, c.{value}, CASE WHEN COUNT(*) {over} = {n} THEN ROUND(AVG(c.{value}) {over}, 2) END AS moving_avg
            FROM ({inner}) AS c) AS c WHERE {inside} ORDER BY c.{grain}"""
        text = f"For each {grain}, averages {name} over that {grain} and the {n - 1} before it."
        notes = [] if moving[1] else [f"You did not say how many {grain}s to average, so I used {n}."]
    sql += " LIMIT 1000"
    return {"sql": _pretty(sql), "generator": "rule-based", "notes": notes, "explanation": text}
