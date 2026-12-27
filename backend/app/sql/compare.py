"""Two sides next to each other, customers who stopped or never bought something, and how much the top few bring in.

The ordinary rules write the plain question first ("revenue by region"); its measure is then computed once per side.
Anything not fully understood returns None, and the ordinary rules answer with their usual warning.
"""
from __future__ import annotations

import re
from typing import Callable

import sqlglot
from sqlglot import exp

from app.sql.conditions import _MONTHS, _PERIOD, _period_bounds, date_conditions, value_conditions
from app.sql.phrasing import not_understood

_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "ten": 10, "twenty": 20}
_GAP = re.compile(r"\b(?:differences?|gap)\b", re.I)
_CHANGE = re.compile(r"\bchanges? (?=in\b|of\b)", re.I)
_SIDE_BY_SIDE = re.compile(r"\b(?:compar\w+|versus|vs)\b", re.I)
_JOIN = r"\s*(?:,|and|versus|vs\.?|to|with|than|or|against)\s+"
_LEAD = r"(?:\b(?:between|in|for|from|of|on|during)\s+)?(?:\bthe\s+)?"
_NOISE = re.compile(r"\b(?:differences?|gap|changes?|compar(?:e|ed|ing|ison)|versus|vs|show|me|give|what|is|was|are|the|find|calculate|please|side by side|between)\b\.?|[?!,]", re.I)


def _two_sides(q: str, profile: dict) -> tuple[list[tuple[str, str]], tuple[int, int], bool] | None:
    """-> (the two sides as (name, condition), where they stand in the question, whether they are periods)."""
    dates = [c["name"] for c in profile["column_profiles"] if c["semantic_type"] == "datetime"]
    periods = [m for m in _PERIOD.finditer(q) if not m[1]] if dates else []
    if len(periods) == 2 and re.fullmatch(_JOIN + _LEAD, q[periods[0].end():periods[1].start()] + " ", re.I):
        sides = []
        for m in periods:
            a, b = _period_bounds(m[2], int(m[3]))
            sides.append((a, f"{m[2][:3] + '_' if m[2] else ''}{m[3]}", f"{dates[0]} >= DATE '{a}' AND {dates[0]} < DATE '{b}'"))
        sides.sort()  # the change is always from the earlier one to the later one
        return [(name, cond) for _, name, cond in sides], (periods[0].start(), periods[1].end()), True
    for c in profile["column_profiles"]:
        if c["semantic_type"] not in {"categorical", "boolean"}:
            continue
        spots = sorted((m.start(), m.end(), str(v["value"])) for v in c.get("top_values") or []
                       if len(str(v["value"])) > 2 and (m := re.search(rf"(?<!\w){re.escape(str(v['value']).lower())}(?!\w)", q)))
        if len(spots) != 2:
            continue
        noun = re.escape(c["name"].lower().split("_")[-1])
        if not re.fullmatch(rf"(?:\s+{noun}s?)?{_JOIN}{_LEAD}", q[spots[0][1]:spots[1][0]] + " ", re.I):
            continue
        end = spots[1][1] + len(re.match(rf"(?:\s+{noun}s?\b)?", q[spots[1][1]:])[0])
        return [(re.sub(r"\W+", "_", v).strip("_"), f"{c['name']} = '{v.replace(chr(39), chr(39) * 2)}'") for _, _, v in spots], (spots[0][0], end), False
    return None


def _measured(out: dict) -> tuple[exp.Select, exp.Expression, str] | None:
    """A plain query with at most one label and one value -> (tree without order and limit, the value without rounding, its name)."""
    tree = sqlglot.parse_one(out["sql"], read="duckdb")
    if out["notes"] or not isinstance(tree, exp.Select) or len(tree.expressions) != 1 + bool(tree.args.get("group")) \
            or not isinstance(tree.args["from_"].this, exp.Table) or tree.args.get("having") or tree.args.get("qualify"):
        return None
    last = tree.expressions[-1]
    value = last.this.this if isinstance(last.this, exp.Round) else last.this
    if last.alias_or_name == "row_count" and "row" not in out["sql"].lower().split("row_count")[0] and not list(value.find_all(exp.AggFunc)):
        return None
    tree.set("order", None)
    tree.set("limit", None)
    return tree, value.copy(), last.alias_or_name


_GREW = re.compile(r"\b(?:which|what)\s+(?P<who>\w+(?: \w+)?)(?:'s)?(?:\s+(?P<what>revenue|sales|orders|units))?\s+(?:has\s+|have\s+)?(?:grew|grown|increased|improved|rose|gained|fell|fallen|dropped|declined|decreased|lost|changed)\b"
                   r"(?:\s+(?:in|its)?\s*(?:revenue|sales))?(?:\s+(?:by\s+)?(?:the\s+)?(?:most|fastest|least|best|worst|more))?", re.I)


def side_by_side_sql(q: str, profile: dict, rules: Callable[[str], dict], sales: bool = False) -> dict | None:
    q = re.sub(r"\s+", " ", q.lower()).strip(" ?.!")
    if (m := _GREW.search(q)) and (m["what"] or sales) and len([p for p in _PERIOD.finditer(q) if not p[1]]) == 2:  # "which region grew the most from 2023 to 2024"
        q = f"compare {m['what'] or 'revenue'} by {m['who']} {q[m.end():]}"
    gap = _GAP.search(q) or _CHANGE.search(q)
    if not (gap or _SIDE_BY_SIDE.search(q)) or not (found := _two_sides(q, profile)):
        return None
    sides, (start, end), periods = found
    before = re.sub(rf"{_LEAD}$", "", q[:start] + "")
    rest = re.sub(r"\s+", " ", _NOISE.sub(" ", f"{before} {q[end:]}")).strip()
    rest = re.sub(r"^(?:(?:in|of|for)\s+)+|\s+(?:in|of|for|on)$", "", re.sub(r"\b(?:in|of|for)\s+(?=(?:in|of|for|by)\b)", "", rest))
    if sales and (not rest or re.match(r"(?:by|per|for each)\b", rest)):  # "compare electronics and furniture" is about sales
        if not rest and not gap:
            return rules(f"{q} revenue")
        rest = f"revenue {rest}".strip()
    if not rest:
        return None
    if re.match(r"(?:orders|customers)\b", rest):
        rest = f"number of {rest}"
    base = rules(rest)
    parts = _measured(base)
    if not parts:
        return None
    tree, value, alias = parts
    grouped = bool(tree.args.get("group"))
    if alias == "row_count" and not re.search(r"\b(?:rows|records|count)\b", rest) or not grouped and not gap:
        return None  # "compare 2023 and 2024 revenue" is a plain breakdown

    def only(condition: str) -> str:
        side = exp.Paren(this=value.copy())
        for agg in list(side.find_all(exp.AggFunc)):
            agg.replace(exp.Filter(this=agg.copy(), expression=exp.Where(this=sqlglot.parse_one(condition, read="duckdb"))))
        return side.this.sql(dialect="duckdb")
    a, b = (only(cond) for _, cond in sides)
    digits = 4 if alias.endswith("_rate") else 2
    first, second = (b, a) if periods else (a, b)
    last = "change" if periods else "difference"
    label = tree.expressions[0] if grouped else None
    tree.set("expressions", ([label] if grouped else []) + [sqlglot.parse_one(x, read="duckdb") for x in (
        f"ROUND({a}, {digits}) AS {alias}_{sides[0][0]}", f"ROUND({b}, {digits}) AS {alias}_{sides[1][0]}", f"ROUND({first} - {second}, {digits}) AS {last}")])
    if periods:
        tree.where(" OR ".join(f"({c})" for _, c in sides), dialect="duckdb", copy=False)  # groups with nothing on either side are left out
    else:
        column = sides[0][1].split(" = ")[0]
        tree.where(f"{column} IN ({', '.join(c.split(' = ', 1)[1] for _, c in sides)})", dialect="duckdb", copy=False)
    sql = tree.sql(dialect="duckdb", pretty=True)
    if grouped:
        sql += "\nORDER BY 1\nLIMIT 1000" if isinstance(label.this, (exp.TimestampTrunc, exp.DateTrunc)) else f"\nORDER BY {last} DESC NULLS LAST\nLIMIT 1000"
    names = [n.replace("_", " ") for n, _ in sides]
    return {"sql": sql, "generator": "rule-based", "notes": [],
            "explanation": f"{base['explanation'].rstrip('.')}, once for {names[0]} and once for {names[1]}. "
                           + (f"The change is {names[1]} minus {names[0]}." if periods else f"The difference is {names[0]} minus {names[1]}.")}


_ABSENT = re.compile(r"\b(customers?|buyers?|clients?|people)\b(?P<mid>.*?)\b(?:(?:who|that)\s+)?(?:(?:have|has|had|did|do)\s+(?:not|never)|(?:have|has|had|did|do)n'?t|never)\s+(?:yet\s+|ever\s+)?"
                     r"(?:ordered|order|bought|buy|purchased?|shopped|shop|placed?|made|make|come back|returned)\b(?P<rest>.*)$", re.I)
_ABSENT_ORDERS = re.compile(r"\b(customers?|buyers?|clients?|people)\b(?P<mid>.*?)\b(?:with no|with zero|without(?: an?| any)?)\s+(?:orders?|purchases?)\b(?P<rest>.*)$", re.I)
_REST_WORDS = re.compile(r"\b(?:any|an|a|the|orders?|purchases?|anything|again|from|with|us|in|on|at|for|during|yet|product|products|who|that|or|and|have|has|are|is|category|region)\b|[?!.,]", re.I)


def absent_sql(q: str, profile: dict, roles: dict, metrics: dict, table: str) -> dict | None:
    """"Customers who have not ordered in the last 6 months", "customers who never bought toys": a fact about all rows of a customer."""
    customer = next((c for c in profile["column_profiles"] if c["name"] == roles.get("customer")), None)
    q = re.sub(r"\s+", " ", q.lower().replace("\u2019", "'")).strip(" ?.!")
    m = _ABSENT.search(q) or _ABSENT_ORDERS.search(q)
    if not m or not customer or customer.get("unique", 0) >= profile["rows"]:
        return None
    dates = [c["name"] for c in profile["column_profiles"] if c["semantic_type"] == "datetime"]
    lead = q[:m.start()]
    if re.search(r"\b(?:top|best|worst|most|least|average|avg|revenue|spend|spent|value|by|per)\b", lead + m["mid"]):
        return None

    def read(text: str) -> tuple[list[str], list[str]] | None:
        left, when, _, notes = date_conditions(text, table, dates)
        what = value_conditions(left, profile["column_profiles"], set())
        for c in profile["column_profiles"]:
            for v in c.get("top_values") or []:
                left = re.sub(rf"(?<!\w){re.escape(str(v['value']).lower())}s?(?!\w)", " ", left)
        return None if _REST_WORDS.sub(" ", left).strip() else (what + when, notes)
    kept, missing = read(m["mid"]), read(m["rest"])
    if kept is None or missing is None or not missing[0] or not_understood(lead, profile):
        return None
    event = " AND ".join(missing[0])
    who = customer["name"]
    where = " AND ".join([*kept[0], f"{who} IS NOT NULL"])
    having = f"COUNT(*) FILTER (WHERE {event}) = 0"
    notes = missing[1] + kept[1]
    words = f"no row where {event}" + (f", looking only at rows where {' and '.join(kept[0])}" if kept[0] else "")
    if re.search(r"\b(?:percent\w*|share|proportion|fraction)\b|%", lead):
        sql = (f"SELECT ROUND(100.0 * COUNT(*) FILTER (WHERE matching = 0) / COUNT(*), 1) AS percent_of_customers\nFROM (\nSELECT {who}, COUNT(*) FILTER (WHERE {event}) AS matching\n"
               f"FROM {table}\nWHERE {where}\nGROUP BY {who}\n) AS g")
        return {"sql": sql, "generator": "rule-based", "notes": notes, "explanation": f"Computes the percentage of customers with {words}."}
    if re.search(r"\b(?:how many|number of|count)\b", lead):
        sql = f"SELECT COUNT(*) AS customers\nFROM (\nSELECT {who}\nFROM {table}\nWHERE {where}\nGROUP BY {who}\nHAVING {having}\n) AS g"
        return {"sql": sql, "generator": "rule-based", "notes": notes, "explanation": f"Counts customers with {words}."}
    worth, name = (metrics["revenue"], "revenue") if "revenue" in metrics else ("COUNT(*)", "rows")
    last = f"MAX({dates[0]}) AS last_order, " if dates else ""
    sql = f"SELECT {who}, {last}ROUND({worth}, 2) AS {name}\nFROM {table}\nWHERE {where}\nGROUP BY {who}\nHAVING {having}\nORDER BY {name} DESC\nLIMIT 1000"
    return {"sql": sql, "generator": "rule-based", "notes": notes, "explanation": f"Lists customers with {words}, the most valuable first."}


_TOP_SHARE = re.compile(rf"^(?:what |which |show (?:me )?|find )?(?:is |the )*(?:percent\w*|share|proportion|fraction|how much|%) (?:of )?(?P<what>.+?) (?:(?:do|does|did|come|comes|came|is|are|was|were|made|brought in|from|by|for|to)\s+)+"
                        rf"(?:the |our |my )*top (?P<n>\d+|{'|'.join(_NUM)})(?P<pct> ?%| percent)?(?: of)?(?: (?:the|our|my|all))* (?P<who>[a-z_]+(?: [a-z_]+)?)(?P<rest>(?: (?:in|for|make|bring|account|contribute|give)\b.*)?)$", re.I)


def top_share_sql(q: str, rules: Callable[[str], dict]) -> dict | None:
    """"What percentage of revenue comes from the top 10 customers": one number, not a list of ten."""
    q = re.sub(r"\s+", " ", q.lower()).strip(" ?.!")
    q = re.sub(r"\b(?:the|our|my|total) (?=revenue|sales|orders|units)", "", q)
    m = _TOP_SHARE.match(q)
    if not m or m[0].startswith("how much") and " of " not in m[0][:12] and " of our " not in m[0]:
        return None
    n = int(m["n"]) if m["n"].isdigit() else _NUM[m["n"]]
    rest = re.sub(r"\b(?:make up|make|bring in|bring|account for|contribute|give)\b", "", m["rest"]).strip()
    what = f"number of {m['what']}" if m["what"] in {"orders", "customers"} else m["what"]
    parts = _measured(base := rules(f"{what} by {m['who']} {rest}".strip()))
    if not parts or not parts[0].args.get("group"):
        return None
    tree, value, alias = parts
    if alias == "row_count" or not re.match(r"(?:SUM|COUNT)\(", value.sql(dialect="duckdb")):
        return None  # averages do not add up to a total
    label = tree.expressions[0].alias_or_name
    keep = f"place <= CEIL({n / 100:g} * groups)" if m["pct"] else f"place <= {n}"
    name = f"{alias}_top_{n}" + ("_percent" if m["pct"] else "")
    tree.set("expressions", [tree.expressions[0], *(sqlglot.parse_one(x, read="duckdb") for x in (
        f"{value.sql(dialect='duckdb')} AS part", f"ROW_NUMBER() OVER (ORDER BY {value.sql(dialect='duckdb')} DESC) AS place", "COUNT(*) OVER () AS groups"))])
    sql = (f"SELECT ROUND(SUM(part) FILTER (WHERE {keep}), 2) AS {name}, ROUND(100.0 * SUM(part) FILTER (WHERE {keep}) / SUM(part), 1) AS percent_of_total\n"
           f"FROM (\n{tree.sql(dialect='duckdb', pretty=True)}\n) AS ranked")
    return {"sql": sql, "generator": "rule-based", "notes": [],
            "explanation": f"{base['explanation'].rstrip('.')}, then adds up the top {n}{'%' if m['pct'] else ''} and divides by the total over all {label.replace('_', ' ')} values."}


_ORDINALS = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3}
_PART = re.compile(rf"\b(?:the\s+)?(?:(?P<nth>{'|'.join(_ORDINALS)}|last)\s+(?:(?P<n>\d+|{'|'.join(_NUM)})\s+)?(?P<unit>day|week|month|quarter|half)s?\s+(?:of|in)\s+(?:the\s+)?(?:year\s+|month of\s+)?|h(?P<h>[12])\s+(?:of\s+)?)"
                   rf"(?:(?P<part>q[1-4]|(?:{'|'.join(_MONTHS)})[a-z]*)\s+(?:of\s+)?)?(?P<year>(?:19|20)\d\d)\b", re.I)


def part_of_period(q: str, dates: list[str]) -> tuple[str, list[str], str]:
    """"The first week of march 2024", "last 3 months of 2024", "h1 2024" -> (question left to parse, conditions, note)."""
    if not dates or not (m := _PART.search(q)):
        return q, [], ""
    import pandas as pd
    start, stop = (pd.Timestamp(x) for x in _period_bounds(m["part"], int(m["year"])))
    unit, nth = ("half", int(m["h"]) - 1) if m["h"] else (m["unit"], _ORDINALS.get(m["nth"], -1))
    many = int(m["n"]) if m["n"] and m["n"].isdigit() else _NUM.get(m["n"] or "one", 1)
    if m["n"] and nth > 0:
        return q, [], ""
    if unit == "half":
        if m["part"] and m["part"].startswith("q") or nth not in (0, 1, -1):
            return q, [], ""
        middle = start + pd.DateOffset(days=15) if m["part"] else start + pd.DateOffset(months=6)
        a, b = (start, middle) if nth == 0 else (middle, stop)
    else:
        step = {"day": pd.DateOffset(days=many), "week": pd.DateOffset(weeks=many), "month": pd.DateOffset(months=many), "quarter": pd.DateOffset(months=3 * many)}[unit]
        a, b = (stop - step, stop) if nth == -1 else (start + step * nth if nth else start, start + step * (nth + 1))
    if a < start or b > stop:
        return q, [], f"\"{m[0].strip()}\" does not fit in that period, so it was not applied as you said."
    q = q[:m.start()] + " " * (m.end() - m.start()) + q[m.end():]
    return q, [f"({dates[0]} >= DATE '{a.date()}' AND {dates[0]} < DATE '{b.date()}')"], ""


WEEKEND_OR_NOT = re.compile(r"\b(?:on\s+)?(?:the\s+)?(?:weekends?\s*(?:and|versus|vs\.?|than|or|to|with|against)\s+(?:on\s+)?(?:the\s+)?weekdays?|weekdays?\s*(?:and|versus|vs\.?|than|or|to|with|against)\s+(?:on\s+)?(?:the\s+)?weekends?)\b")
