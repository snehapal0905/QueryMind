"""Turn "forecast revenue for the north region next month" into the series to continue.

The forecasting words are taken out and the ordinary rules read the rest, so measures, filters and groups work as in any
other question. Anything the rules are unsure of is refused: a forecast of the wrong thing looks just as convincing.
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pandas as pd
import sqlglot
from sqlglot import exp

from app.services import data_engine

FREQ = {"month": "MS", "week": "W-MON", "day": "D", "quarter": "QS"}
MOST = {"month": 24, "week": 26, "day": 60, "quarter": 8}
_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "couple of": 2, "few": 3}
_UNIT = r"(day|week|month|quarter|year)(s?)"
_NEXT = re.compile(rf"\b(?:(?:for|in|over|during|of) )?(?:the )?(?:next|coming|upcoming|following) (?:(\d+|{'|'.join(_NUM)}) )?{_UNIT}\b|\b(\d+|{'|'.join(_NUM)}) {_UNIT} (?:ahead|from now|into the future)\b")
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_MONTH = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_WHEN = re.compile(rf"\b(?:for|in|during|until|till|by|of) (?:(?:the )?(?:end of|year) )?(?:{_MONTH}(?: (20\d\d))?|(q[1-4]) (20\d\d)|(20\d\d))\b")
_GRAIN = re.compile(r"\b(?:by|per|each|every) (day|week|month|quarter)\b|\b(daily|weekly|monthly|quarterly)\b")
_ADVERB = {"daily": "day", "weekly": "week", "monthly": "month", "quarterly": "quarter"}
_FILLER = re.compile(
    r"\b(?:can|could|please|you|me|us|we|i|give|show|tell|make|create|build|run|do|want|need|would|like|to|a|an|the|our|my|is|are|be|will|shall|going|go up|go down|rise|fall|grow|increase|decrease|drop|get|have|see|sell|expect(?:ed)?|"
    r"forecast(?:s|ed|ing)?|predict(?:s|ed|ion|ions|ing)?|project(?:ed|ion|ions)|estimated?|future|upcoming|what(?:'s)?|how (?:much|many)|likely|look|trend|value of|model|using|data|over time|time series)\b")


def _number(text: str | None) -> int | None:
    return None if text is None else int(text) if text.isdigit() else _NUM[text]


def plan(question: str, table: str, profile: dict) -> dict | None:
    """What to add up, over which rows, in which steps and how far. None without a date column."""
    from app.sql.generator import rule_based_sql
    cols = profile["column_profiles"]
    dates = [c for c in cols if c["semantic_type"] == "datetime"]
    if not dates:
        return None
    q = " " + re.sub(r"\s+", " ", question.lower().replace("?", " ")).strip(" .!") + " "
    col = next((c for c in dates if re.search(rf"\bby {re.escape(c['name'].lower().replace('_', ' '))}\b", q)), dates[0])
    grain, horizon, until, named, one_month = "month", 3, None, False, False
    if m := _NEXT.search(q):
        count, unit, plural = m.groups()[:3] if m[2] else m.groups()[3:]
        n = _number(count) or (3 if plural else 1)
        grain, horizon, named = ("month", 12 * n, True) if unit == "year" else (unit, n, True)
        q = q[:m.start()] + " " + q[m.end():]
    if m := _GRAIN.search(q):
        by = m[1] or _ADVERB[m[2]]
        if named and by != grain:  # "next year by quarter", "next month by week"
            days = {"day": 1, "week": 7, "month": 30.4, "quarter": 91.3}
            horizon = max(1, round(horizon * days[grain] / days[by]))
        grain, named = by, True
        q = q[:m.start()] + " " + q[m.end():]
    last = date.fromisoformat(str(col["max"])[:10])
    if m := _WHEN.search(q):
        if m[1]:
            month = _MONTHS.index(m[1][:3]) + 1
            year = int(m[2]) if m[2] else last.year + (month <= last.month)
        else:
            month, year = (3 * int(m[3][1]), int(m[4])) if m[3] else (12, int(m[5]))
        after = date(year + month // 12, month % 12 + 1, 1)
        if after > last and (year, month) > (last.year, last.month):  # a later period is the goal; an earlier one stays a filter
            until, one_month, q = after, bool(m[1]), q[:m.start()] + " " + q[m.end():]
    if horizon > MOST[grain] or until and (until - last).days > 366 * 2 + 31:
        raise ValueError(f"That is too far ahead: I forecast at most {MOST[grain]} {grain}s, because the error grows with every step.")

    if re.search(r"\bcolumn\b", q) is None:
        q = re.sub(r"\bdemand\b", "units sold", q) if not any("demand" in c["name"].lower() for c in cols) else q
    many = re.search(r"\bhow many (\w+)", q)
    text = re.sub(r"\s+", " ", _FILLER.sub(" ", q)).strip(" ,.")
    text = re.sub(r"(?: (?:for|in|of|by|over|on|at|during))+$|^(?:(?:for|in|of|by|over|on|at) )+", "", text).strip()
    if many and not text.startswith("number of"):
        text = "number of " + text
    plain = text or "revenue"
    out = rule_based_sql(plain, table, profile)
    if out["notes"] and text and not text.startswith("number of"):
        again = rule_based_sql("number of " + text, table, profile)
        out = again if not again["notes"] else out
    if out["notes"] and not text:
        out = rule_based_sql("how many rows", table, profile)
    if out["notes"]:
        raise ValueError(f"I could not work out what to forecast from \"{plain}\". {out['notes'][0].replace(', so the answer leaves that out and may not be what you asked', '')} "
                         "Try for example \"forecast revenue for the next 3 months\", with a column or value from your data.")
    tree = sqlglot.parse_one(out["sql"], read="duckdb")
    simple = isinstance(tree, exp.Select) and isinstance(tree.args["from_"].this, exp.Table) and not tree.args.get("having") and not tree.args.get("joins") \
        and not list(tree.find_all(exp.Window)) and len(tree.expressions) <= 2
    limit = tree.args.get("limit") if simple else None
    if not simple or not any(e.find(exp.AggFunc) for e in tree.expressions) or limit is not None and int(limit.expression.this) < 50:
        raise ValueError(f"I can forecast one measure, with filters and one group, but not \"{plain}\".")
    value = tree.expressions[-1]
    group = tree.expressions[0] if len(tree.expressions) == 2 else None
    label = group.alias_or_name if group is not None else None
    if group is not None and not re.search(r"\b(?:by|per|each|across|for every)\b", text):
        group = label = None  # "for the north region": a filter, not a split
    inner = value.unalias()
    distinct = [c.name for d in inner.find_all(exp.Distinct) for c in d.find_all(exp.Column)]
    # The same customer can come back next month: such counts must not be added over time.
    summable = all(c["unique"] >= 0.99 * profile["rows"] for c in cols if c["name"] in distinct)
    additive = not inner.find(exp.Avg, exp.Div, exp.Median, exp.Min, exp.Max, exp.Quantile, exp.Stddev)
    return {"date_col": col["name"], "grain": grain, "horizon": horizon, "until": until, "one_month": one_month, "grain_named": named, "value_name": value.alias_or_name.replace("_", " "),
            "value_sql": inner.sql(dialect="duckdb"), "where": w.this.sql(dialect="duckdb") if (w := tree.args.get("where")) else None,
            "group": group.unalias().sql(dialect="duckdb") if group is not None else None, "group_name": label, "additive": additive, "summable": additive and summable}


def filters_text(where: str | None) -> str:
    """The filters in words. Only what differs from "every row with a value"."""
    if not where:
        return ""
    parts = [p.sql(dialect="duckdb") for p in sqlglot.parse_one(where, read="duckdb").flatten() if not isinstance(p, exp.Not)] \
        if isinstance(sqlglot.parse_one(where, read="duckdb"), exp.And) else [where]
    words = lambda p: re.sub(r"^\w+", lambda m: m[0].replace("_", " "), re.sub(r"[\"']", "", p)).replace(" = ", " is ")  # noqa: E731
    return " and ".join(words(p) for p in parts if "IS NULL" not in p and "IS NOT NULL" not in p)


def load(path: Path, table: str, p: dict, grain: str) -> tuple[pd.Series, dict[str, pd.Series], list[str]]:
    """(the whole series, one series per group, notes). Regular steps, without unfinished periods at the ends."""
    ident = '"' + p["date_col"].replace('"', '""') + '"'
    step = f"CAST(DATE_TRUNC('{grain}', {ident}) AS DATE)"
    where = f"{ident} IS NOT NULL" + (f" AND ({p['where']})" if p["where"] else "")
    con = data_engine._connect({table: path})
    try:
        all_days = pd.to_datetime(con.execute(f'SELECT DISTINCT CAST({ident} AS DATE) AS d FROM "{table}" WHERE {ident} IS NOT NULL ORDER BY d').df()["d"])
        whole = con.execute(f'SELECT {step} AS p, {p["value_sql"]} AS v FROM "{table}" WHERE {where} GROUP BY 1 ORDER BY 1').df()
        parts = con.execute(f'SELECT {step} AS p, {p["group"]} AS g, {p["value_sql"]} AS v FROM "{table}" WHERE {where} GROUP BY 1, 2 ORDER BY 1').df() if p["group"] else None
    finally:
        con.close()
    if whole.empty:
        raise ValueError("No rows in your data match this question.")
    notes, freq = [], FREQ[grain]
    index = pd.date_range(*(pd.Timestamp(d) for d in _edges(all_days, grain)), freq=freq)
    have = all_days.dt.to_period({"month": "M", "week": "W-SUN", "day": "D", "quarter": "Q"}[grain]).dt.start_time
    if have.nunique() < 0.6 * len(index):
        raise ValueError(f"Your data is not recorded every {grain}: only {have.nunique()} of {len(index)} {grain}s have rows. Ask for a longer step, such as months.")
    if grain != "day" and len(index) > 3:
        # A period is unfinished when its last (or first) day is further from the edge than in the other periods.
        ends = have + pd.tseries.frequencies.to_offset({"month": "MS", "week": "7D", "quarter": "QS"}[grain])
        late, early = (ends - all_days).dt.days.groupby(have).min(), (all_days - have).dt.days.groupby(have).min()
        if late.iloc[-1] > late.iloc[1:-1].max() + 1:
            index = index[:-1]
            notes.append(f"Your data ends on {all_days.iloc[-1]:%d %B %Y}, so its last {grain} is not complete and is left out. The forecast starts with that {grain}.")
        if early.iloc[0] > early.iloc[1:-1].max() + 1:
            index = index[1:]

    def regular(d: pd.DataFrame) -> pd.Series:
        s = pd.Series(d["v"].to_numpy(dtype=float), index=pd.to_datetime(d["p"])).reindex(index)
        return s.fillna(0.0) if p["additive"] else s.interpolate(limit_direction="both")
    whole_s = regular(whole)
    if not p["additive"] and (gaps := len(index) - whole["p"].isin(index).sum()):
        notes.append(f"{gaps} {grain}s have no rows; their value was filled in from the {grain}s around them.")
    groups = {}
    if parts is not None:
        parts = parts.dropna(subset=["g"])
        size = parts.groupby("g")["v"].agg("sum" if p["additive"] else "count").sort_values(ascending=False)
        groups = {str(g): regular(parts[parts["g"] == g]) for g in size.index[:5]}
        if len(size) > 5:
            notes.append(f"Shown for the 5 largest of {len(size)} groups.")
    return whole_s, groups, notes


def _edges(days: pd.Series, grain: str) -> tuple[date, date]:
    from app.sql.trends import _ends
    return tuple(_ends(str(d.date()), grain)[0] for d in (days.iloc[0], days.iloc[-1]))


def period_name(day: str, grain: str) -> str:
    d = pd.Timestamp(day)
    return {"month": f"{d:%B %Y}", "quarter": f"Q{d.quarter} {d.year}", "week": f"the week of {d.day} {d:%B %Y}", "day": f"{d.day} {d:%B %Y}"}[grain]
