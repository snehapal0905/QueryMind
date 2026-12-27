"""The best few inside each group, spread, percentiles and correlation, for the built-in rules."""
from __future__ import annotations

import re
from typing import Callable

import sqlglot
from sqlglot import exp

_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "ten": 10}
_LOW = r"bottom|worst|lowest|least|weakest"
_N = rf"(?:(\d+|{'|'.join(_NUM)}) )?"
_OUTER = r"(?:in|for|of|within|per|by|from) (?:each|every)|per"
# "top 3 categories in each region by revenue"
_TOP_EACH = re.compile(rf"\b(top|best|highest|{_LOW}) {_N}(?:selling )?(\w+(?: \w+)?) (?:{_OUTER}) (\w+(?: \w+)?)(?= by | in | for |$)", re.I)
# "which category has the highest revenue in each region"
_WHICH_EACH = re.compile(rf"\bwhich (\w+(?: \w+)?) (?:has|had|have|makes?|made|gets?|got|sells?|sold|brings?|earns?|is) (?:the )?(highest|most|best|top|{_LOW})\b ?(.*?) ?"
                         rf"\b(?:{_OUTER}) (\w+(?: \w+)?)(?= in | for |$)", re.I)
_EACH_FIRST = re.compile(r"^\s*(?:in|for) (each|every) (\w+(?: \w+)?),? (.+)$", re.I)
_SPREAD = re.compile(r"\b(standard deviation|std\.? ?dev(?:iation)?|stdev|variance)\b(?: of| in)?|\b(\d{1,2}(?:\.\d+)?)(?:st|nd|rd|th)? percentile\b(?: of| in)?", re.I)
_CORRELATION = re.compile(r"\bcorrelat\w*\b", re.I)


def asks_top_each(q: str) -> re.Match | None:
    return _WHICH_EACH.search(q) or _TOP_EACH.search(q)


def top_each_sql(q: str, metrics: set[str], rules: Callable[[str], dict]) -> dict | None:
    q = re.sub(r"\s+", " ", q).strip(" ?.!")
    if m := _EACH_FIRST.match(q):
        q = f"{m[3]} in each {m[2]}"
    if m := _WHICH_EACH.search(q):
        low, inner, outer, size = bool(re.fullmatch(_LOW, m[2], re.I)), m[1], m[4], 1
        rest = f"{m[3]} {q[m.end():]}".strip()
        if re.search(r"\bsells?|sold\b", m[0], re.I) and not m[3]:
            rest = "units sold " + rest
    elif m := _TOP_EACH.search(q):
        low, n, inner, outer = bool(re.fullmatch(_LOW, m[1], re.I)), m[2], m[3], m[4]
        said = ""
        if first := re.match(r"(revenue|sales|orders|customers|units) (?=\w)", inner, re.I):  # "highest revenue category in each region"
            said, inner = first[1], inner[first.end():]
        rest = re.sub(r"\s+", " ", re.sub(r"\bby\b", " ", f"{said} {q[:m.start()]} {q[m.end():]}")).strip()
        rest = re.sub(r"^(?:show(?: me)?|what (?:is|are)|which (?:is|are)|list|give me|find|the|\s)+\b", "", rest, flags=re.I)
        size = int(n) if n and n.isdigit() else _NUM.get((n or "one").lower(), 1)
    else:
        return None
    if re.match(r"(?:$|in |for )", rest):  # no measure was named
        if "revenue" not in metrics:
            return None
        rest = f"revenue {rest}"
    where = re.search(r"\b(?:in|for) .+$", rest)
    measure = rest[:where.start()].strip() if where else rest
    if re.fullmatch(r"orders|customers", measure):
        measure = f"number of {measure}"
    out = rules(f"{measure} by {outer} and {inner} {where[0] if where else ''}".strip())
    tree = sqlglot.parse_one(out["sql"], read="duckdb")
    if out["notes"] or not isinstance(tree, exp.Select) or len(tree.expressions) != 3 or not tree.args.get("group"):
        return None
    names = [e.alias_or_name for e in tree.expressions]
    if names[2] == "row_count" or not 1 <= size <= 50:
        return None
    stem = outer.lower().split()[-1][:4]
    outer_col = next((x for x in names[:2] if stem in x.lower()), None)
    if outer_col is None or inner[:3].lower() not in names[0 if names[1] == outer_col else 1].lower() and not re.search(r"name$", names[0 if names[1] == outer_col else 1].lower()):
        return None
    inner_col = names[1] if names[0] == outer_col else names[0]
    tree.set("order", None)
    tree.set("limit", None)
    way = "ASC" if low else "DESC"
    sql = (f"SELECT {outer_col}, {inner_col}, {names[2]} FROM ({tree.sql(dialect='duckdb')}) AS g "
           f"QUALIFY RANK() OVER (PARTITION BY {outer_col} ORDER BY {names[2]} {way}) <= {size} ORDER BY {outer_col}, {names[2]} {way} LIMIT 1000")
    inner_name, outer_name = inner_col.replace("_", " "), outer_col.replace("_", " ")
    return {"sql": sqlglot.parse_one(sql, read="duckdb").sql(dialect="duckdb", pretty=True), "generator": "rule-based", "notes": [],
            "explanation": f"For each {outer_name}, keeps the {'lowest' if low else 'highest'} {size if size > 1 else ''} {'values of ' if size > 1 else ''}{inner_name} by {names[2].replace('_', ' ')} "
                           "(equal values share a place).".replace("  ", " ")}


def spread_sql(q: str, numeric: list[str], rules: Callable[[str], dict]) -> dict | None:
    """Standard deviation, variance, percentile: the average of the same column is written first, then the function is changed."""
    if _CORRELATION.search(q):
        words = q.lower().replace("_", " ")
        named = sorted((c for c in numeric if re.search(rf"\b{re.escape(c.lower().replace('_', ' '))}\b", words)), key=lambda c: words.find(c.lower().replace("_", " ")))
        left = _CORRELATION.sub(" ", words)
        for c in named:
            left = left.replace(c.lower().replace("_", " "), " ")
        if len(named) != 2 or re.sub(r"\b(?:what|is|the|a|are|there|between|and|of|with|show|me|find|how|to|related|does)\b|[?.,]", " ", left).strip():
            return None
        a, b = named
        base = rules(f"average {a}")
        table = sqlglot.parse_one(base["sql"], read="duckdb").args["from_"].this.name
        return {"sql": f"SELECT ROUND(CORR({a}, {b}), 3) AS correlation\nFROM {table}", "generator": "rule-based", "notes": [],
                "explanation": f"Computes the correlation of {a} and {b}: 1 or -1 is a perfect straight-line relation, 0 is none."}
    m = _SPREAD.search(q)
    if not m:
        return None
    out = rules(q[:m.start()] + " average " + q[m.end():])
    tree = sqlglot.parse_one(out["sql"], read="duckdb")
    averages = list(tree.find_all(exp.Avg))
    if out["notes"] or len(averages) != 1 or not isinstance(tree, exp.Select) or not tree.expressions[-1].alias.startswith("avg_"):
        return None
    column = averages[0].this.sql(dialect="duckdb")
    if m[2]:
        share = float(m[2]) / 100
        new, name = f"QUANTILE_CONT({column}, {share:g})", f"p{m[2].replace('.', '_')}_"
    else:
        spread = "variance" if m[1].lower() == "variance" else "stddev"
        new, name = f"{spread.upper()}({column})", f"{spread}_"
    averages[0].replace(sqlglot.parse_one(new, read="duckdb"))
    old = tree.expressions[-1].alias
    alias = name + old[4:]
    sql = re.sub(rf"\b{re.escape(old)}\b", alias, tree.sql(dialect="duckdb", pretty=True))
    return {**out, "sql": sql, "explanation": out["explanation"].replace(old.replace("_", " "), alias.replace("_", " "))}
