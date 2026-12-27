"""Question shapes that need more than one measure, one filter and one grouping, and a last check of the finished SQL.

`doubts` compares what was asked with what the SQL does. A question that says "average", "biggest" or "not"
and gets SQL without any of that is answered with a note, never silently.
"""
from __future__ import annotations

import re

from app.sql.conditions import DAY_ONLY, ISO, _COMPARE, _OPS, _PERIOD, _period_bounds, blank

_SUPERLATIVE = r"highest|lowest|best|worst|most|least|biggest|largest|smallest|cheapest|fewest|longest|shortest"
_PLACES = {"second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5}
_ORDINAL = re.compile(rf"\b({'|'.join(_PLACES)})[\s-]+(?=(?:{_SUPERLATIVE})\b)")
_BOUGHT = re.compile(r"\b(ordered|bought|purchased|shopped|placed|made|spent|spend|with|having|have|has)\b(?:\s+\w+){0,2}?\s*$")
SINGLE_ORDER = re.compile(r"\b(biggest|largest|highest|most expensive|costliest|smallest|lowest|cheapest)\s+(?:single\s+|individual\s+|ever\s+)?"
                          r"(?:order|transaction|purchase|sale|bill)\b(?!\s*(?:value|size)?\s*(?:by|per)\b)")
PER_ORDER = re.compile(r"\b(?:items?|units?|products?|quantity|things)\s+(?:per|in (?:an|each|every|one)|for each)\s+(?:order|transaction|purchase|bill)\b")
MORE_BY = re.compile(r"\bhow (?:much|many)\b.{0,40}?\b(more|less|fewer|higher|lower|bigger|smaller)\b.*\bthan\b(?!\s*[$€£₹]?\s*\d)")
WEEKDAY = re.compile(r"\bdays? of (?:the )?week\b|\b(?:which|by|per|each) weekday\b")


_THE_ONE = re.compile(rf"\b(?:in|for|from|of|within|at|by|on) the (\w+(?: \w+)?) (?:with|that has|that had|having|which has) the "
                      rf"((?:(?:{'|'.join(_PLACES)})[\s-]+)?(?:{_SUPERLATIVE})\b.*?)(?=,|\?|\.?$|\s+(?:which|what|who|how|show|give|list|are|is|was|were|do|does|did|paid|used)\b)", re.I)
_OUR_BEST = re.compile(r"\b(in|for|from|within|at) (?:our|my|the) (best|top|worst|biggest|largest)(?:[\s-](?:selling|performing|earning))? (\w+)\b(?! (?:with|that|by)\b)", re.I)


def split_steps(question: str, sales: bool) -> tuple[str, str] | None:
    """"In the region with the highest revenue, which category sells most" -> ("which region has the highest revenue",
    "which category sells most"). None for an ordinary question."""
    if sales:  # "in our best region" means the one with the most revenue
        best = _OUR_BEST.search(question)
        if best and best[3].lower() not in {"one", "price", "value", "month", "day", "week", "year", "quarter"}:
            first = f"which {best[3]} has the {'lowest' if best[2].lower() == 'worst' else 'highest'} revenue"
            return first, re.sub(r"\s+", " ", question[:best.start()] + " " + question[best.end():]).strip(" ,?.")
    m = _THE_ONE.search(question)
    if not m:
        return None
    rest = (question[:m.start()] + " " + question[m.end():]).strip(" ,?.")
    return (f"which {m[1]} has the {m[2].strip()}", re.sub(r"\s+", " ", rest)) if len(rest.split()) >= 2 else None


def ordinal(q: str) -> tuple[str, int]:
    """"second highest" -> place 2, with the word blanked."""
    m = _ORDINAL.search(q)
    return (blank(q, *m.span(1)), _PLACES[m[1]]) if m else (q, 0)


def per_customer(q: str, roles: dict, metrics: dict, cols: list[dict], rows: int) -> tuple[str, str]:
    """"Customers who ordered more than 10 times" is a condition on each customer's total, not on a row.
    -> (question left to parse, HAVING condition or "")."""
    customer = next((c for c in cols if c["name"] == roles.get("customer")), None)
    if not customer or customer.get("unique", rows) >= rows or not re.search(r"\b(customers?|buyers?|clients?|people|who)\b", q):
        return q, ""
    for m in _COMPARE.finditer(q):
        verb = _BOUGHT.search(q[:m.start()])
        if not verb or m.group(3):
            continue
        unit = re.match(r"\s*(times|orders?|purchases?|transactions?|items?|units?)\b", q[m.end():])
        if verb[1] in {"spent", "spend"} and not unit:
            total = metrics.get("revenue")
        elif unit and unit[1].startswith(("item", "unit")):
            total = metrics.get("units_sold")
        elif unit:
            total = metrics.get("order_count") or "COUNT(*)"
        else:
            total = None
        if total:
            op = next(o for p, o in _OPS if re.fullmatch(p, m.group(1)))
            return blank(q, verb.start(), m.end() + (unit.end() if unit else 0)), f"{total} {op} {m.group(2).replace(',', '')}"
    return q, ""


_ORDER_WORTH = re.compile(r"\b(?:orders?|transactions?|purchases?|bills?)\s+(?:(?:that (?:are|were)|worth|valued(?: at)?|costing|of|with (?:a |an )?(?:value|amount|total)(?: of)?)\s+)*$")


def order_worth(q: str, roles: dict, metrics: dict, cols: list[dict], rows: int) -> tuple[str, str]:
    """"Orders above 5000" is about the value of each order. -> (question left to parse, WHERE condition or "")."""
    order = next((c for c in cols if c["name"] == roles.get("order")), None)
    if not order or order.get("unique", 0) < rows or not metrics.get("revenue", "").startswith("SUM("):
        return q, ""  # an order of several rows has no value of its own here
    for m in _COMPARE.finditer(q):
        before = _ORDER_WORTH.search(q[:m.start()])
        if before and not m.group(3) and not re.search(r"\b(?:with|having|have|has|had|got|get|whose)\s+$", q[:before.start()]) \
                and not re.match(r"\s*(?:times|items?|units?|orders?)\b", q[m.end():]):
            op = next(o for p, o in _OPS if re.fullmatch(p, m.group(1)))
            return blank(q, *m.span()), f"{metrics['revenue'][4:-1]} {op} {m.group(2).replace(',', '')}"
    return q, ""


def group_size(q: str) -> tuple[str, list[str]]:
    """"Regions with more than 900 orders": a condition on each group's count. -> (question left to parse, HAVING conditions)."""
    for m in _COMPARE.finditer(q):
        if not m.group(3) and re.match(r"\s*(?:orders|transactions|purchases|customers)\b", q[m.end():]) \
                and re.search(r"\b(?:with|having|have|has|had|got|get)\s+$", q[:m.start()]):
            op = next(o for p, o in _OPS if re.fullmatch(p, m.group(1)))
            return f"{q[:m.start()]}number of {q[m.end():].lstrip()}", [f"{{measure}} {op} {m.group(2).replace(',', '')}"]
    return q, []


def _numeric_named(words: str, numeric: list[str]) -> str | None:
    """The one numeric column that "math" or "years of experience" can mean."""
    said = {w for w in re.findall(r"[a-z]+", words) if w not in {"of", "the", "their", "in"}}
    full = [c for c in numeric if set(c.lower().split("_")) == said]
    some = full or [c for c in numeric if said and said <= set(c.lower().split("_"))]
    return some[0] if len(some) == 1 else None


def column_against_column(q: str, numeric: list[str]) -> tuple[str, str]:
    """"Scored more in math than in science" compares two columns of a row. -> (question left to parse, WHERE condition or "")."""
    for m in re.finditer(r"\b(more|higher|better|less|lower|worse|fewer)\b(?: \w+)??(?: in| on)? ((?:\w+ ?){1,3}?) than (?:they (?:did|do) )?(?:in |on |their )?((?:\w+ ?){1,3}?)(?= by | in |[?.,]|\s*$)", q):
        a, b = _numeric_named(m[2], numeric), _numeric_named(m[3], numeric)
        if a and b and a != b:
            return blank(q, *m.span()), f"{a} {'>' if m[1] in {'more', 'higher', 'better'} else '<'} {b}"
    return q, ""


def numeric_grouping(q: str, numeric: list[dict], dims: list[str]) -> tuple[str, str, str]:
    """"Students by semester", "salary by years of experience". -> (question left to parse, column to split by, column too fine to split by)."""
    if re.search(r"\b(?:top|bottom|highest|lowest|best|worst|rank\w*|most|least|sort\w*|order(?:ed)?)\b", q):
        return q, "", ""  # "top students by math score" ranks
    names = [c["name"] for c in numeric]
    for m in re.finditer(r"\b(?:by|per|for each|each|and)\s+((?:[a-z]+\s?){1,3})", q):
        words = m[1].split()
        if any(words[0].rstrip("s") in (d.lower().split("_")[0].rstrip("s"), d.lower().split("_")[-1].rstrip("s")) for d in dims):
            continue  # "by product category" is a category, whatever numbers are about products
        for n in range(len(words), 0, -1):
            col = _numeric_named(" ".join(words[:n]), names)
            if not col or words[:n] in (["day"], ["week"], ["month"], ["quarter"], ["year"]):
                continue
            if m[0].startswith("and") and not re.search(r"\bby\b", q[:m.start()]):
                break
            end = m.start(1) + len(re.match(r"\s*".join(map(re.escape, words[:n])), m[1])[0])
            if next(c for c in numeric if c["name"] == col).get("unique", 999) <= 100:
                return blank(q, m.start(), end), col, ""
            return blank(q, m.start(), end), "", col
    return q, "", ""


def weekend(q: str, dates: list[str]) -> tuple[str, list[str]]:
    if not dates or not (m := re.search(r"\b(?:on )?(?:the )?(weekends?|weekdays)\b", q)):
        return q, []
    return blank(q, *m.span()), [f"dayofweek({dates[0]}) {'IN' if m[1].startswith('weekend') else 'NOT IN'} (0, 6)"]


def two_periods(q: str, dates: list[str]) -> list[tuple[str, str]]:
    """The two periods of "more in 2024 than in 2023", in the order they were said, as (name, condition)."""
    out = []
    for m in _PERIOD.finditer(q) if dates else ():
        if not m[1]:
            a, b = _period_bounds(m[2], int(m[3]))
            out.append((f"{m[2][:3] + '_' if m[2] else 'in_'}{m[3]}", f"{dates[0]} >= DATE '{a}' AND {dates[0]} < DATE '{b}'"))
    return out if len(out) == 2 else []


def two_values(q: str, pair: str | None) -> list[tuple[str, str]]:
    if not pair:
        return []
    col, values = pair.split(" IN (", 1)
    found = sorted((q.find(v.lower()), v) for v in re.findall(r"'((?:[^']|'')*)'", values))
    return [(re.sub(r"\W+", "_", v).strip("_"), f"{col} = '{v}'") for _, v in found] if len(found) == 2 else []


def outside(q: str, date_col: dict | None) -> str:
    """A period the data does not cover gives an empty or partial answer. Say why."""
    if not date_col or not date_col.get("min"):
        return ""
    first, last = str(date_col["min"])[:10], str(date_col["max"])[:10]
    missing = [m[0].strip() for m in _PERIOD.finditer(q) if not m[1]
               and (str(_period_bounds(m[2], int(m[3]))[0]) > last or str(_period_bounds(m[2], int(m[3]))[1]) <= first)]
    missing += [m[2] for m in ISO.finditer(q) if m[1] not in {"since", "from", "after", "before", "until", "till"} and not first <= m[2] <= last]
    return f"This data covers {first} to {last}, so it has nothing for {' or '.join(missing)}." if missing else ""


def doubts(q: str, sql: str, vocab: set[str]) -> list[str]:
    """What the question asked for and the finished SQL does not do."""
    done = re.sub(r"IS NOT NULL", "", sql)
    out = []
    if re.search(r"\b(not|never|without|except|excluding|no)\b|n't\b|\b(?:dont|doesnt|didnt|havent|hasnt|isnt|arent)\b", q) \
            and not re.search(r"<>|\bNOT\b|= 0\b|= 'no\b|< ", done, re.I):
        out.append("Your question excludes something (\"not\", \"no\" or \"without\"), but I could not turn that into a filter. This answer does not exclude anything.")
    if re.search(r"\b(average|avg|mean)\b", q) and not re.search(r"AVG\(|/ COUNT", sql):
        out.append("You asked for an average, but this is not one.")
    if re.search(r"\bmedian\b", q) and not re.search(r"MEDIAN\(|QUANTILE", sql):
        out.append("You asked for a median, but this is not one.")
    if re.search(r"\bdifferences?\b", q) and not re.search(r"\bdifference\b|AS change\b|growth", sql):
        out.append("You asked for a difference, but I could not work out both sides, so this is not one.")
    if re.search(rf"(?<!at )\b(?:{_SUPERLATIVE})\b", q) and not re.search(r"GROUP BY|MAX\(|MIN\(|OFFSET", sql):
        out.append("I could not work out what to rank, so this is one overall figure, not the highest or lowest.")
    if re.search(r"\b(revenue|sales|income|turnover|earnings?)\b", q) and not re.search(r"\b(?:SUM|AVG|MAX|MIN|MEDIAN)\(", sql):
        out.append("I found no price or amount to work out revenue from, so this counts rows instead.")
    if re.search(r"\b(?:percent\w*|share|proportion|fraction) of\b|% of\b", q) and not re.search(r"percent|_rate\b|_pct\b", sql):
        out.append("You asked for a percentage, but I could not work out what it is a part of, so this is not one.")
    if MORE_BY.search(q) and "difference" not in sql and not re.search(r"WHERE.* \w+ [<>] [a-z]", sql):
        out.append("I could not work out the difference you asked for.")
    for m in re.finditer(r"\b(new|repeat|returning|loyal|first[- ]time) (?:customers?|buyers?|clients?|users?|orders?)\b", q):
        if m[1] not in vocab:
            out.append(f"This data does not say which ones are \"{m[1]}\", so the answer covers all of them.")
    if m := DAY_ONLY.search(q):
        out.append(f"\"{m[0]}\" was not applied as a single day. Give a real date with its year, such as 5 march 2024.")
    if (m := re.search(r"\b(\w+ (?:days?|weeks?|months?|years?) ago|today|yesterday|tomorrow)\b", q)) and "INTERVAL" not in sql:
        out.append(f"\"{m[1]}\" was not applied.")
    return out
