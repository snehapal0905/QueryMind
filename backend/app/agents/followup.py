"""Short follow-ups in the built-in mode: "what about 2024", "by month", "only Electronics", "top 3", "average instead".

`merge` changes only the part of the previous question that was mentioned and returns a complete question, which is
then answered like any other and shown to the person. A message that stands on its own returns None.
"""
from __future__ import annotations

import re

from app.sql.generator import TIME_GRAINS
from app.sql.phrasing import not_understood

_LEAD = re.compile(r"^(?:ok(?:ay)?|and|now|but|also|then|so|aur|ab|sirf|only|just|what about|how about|what if|the same|same thing|same|make it|"
                   r"show it|show|split it|split|break it down|break down|filter|give me|it)\b[\s,]*", re.I)
_OWN = re.compile(r"^(?:how (?:many|much|long|do|does|to)|which|who|whose|what (?:is|are|was|were|does|do|drives?|percent\w*|share)|why (?:did|is|are|do|does)|"
                  r"is|are|do|does|did|can|could|compare|predict|forecast|train|make|create|clean|export|check|list|find)\b", re.I)
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
_TIME = re.compile(rf"\b(?:(?:on|for|since|after|before|until|from)\s+)?(?:\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH},?\s+(?:19|20)\d\d|(?:19|20)\d\d-\d\d-\d\d)\b|"
                   rf"\b(?:(?:in|for|during|since|after|before|until|from|between)\s+)?(?:(?:q[1-4]|{_MONTH})\s+(?:of\s+)?)?(?:19|20)\d\d\b"
                   rf"(?:\s+(?:and|to)\s+(?:(?:q[1-4]|{_MONTH})\s+)?(?:19|20)\d\d\b)?"
                   r"|\b(?:in\s+|over\s+|for\s+)?(?:the\s+)?(?:last|past|previous)\s+(?:\d+\s+)?(?:days?|weeks?|months?|quarters?|years?)\b", re.I)
_TOP = re.compile(r"\b(?:the\s+)?(top|bottom)\s+(\d+|three|five|ten)\b", re.I)
_AGG = re.compile(r"\b(?:the\s+)?(average|avg|mean|median|total|sum|maximum|max|minimum|min)\b", re.I)
_NOT = re.compile(r"\b(?:excluding|exclude|except|without|not|other than|minus|leave out|remove)\b", re.I)
_IT_MOVED = re.compile(r"\b(?:it|that|this) (grow|grew|increased?|change|changed)\b", re.I)
# Another grouping would change what these mean, not only how the result is split.
_COMPLEX = re.compile(r"\b(?:top|bottom|best|worst|than|each|grew|grow|growth|cumulative|running|moving|correlat\w*|percentile)\b|\bwith the (?:\w+ )?\w+(?:est|st)\b", re.I)
_AHEAD = re.compile(r"\b(?:(?:for|in|over)\s+)?(?:the\s+)?next\s+(?:\w+\s+)?(?:days?|weeks?|months?|quarters?|years?)\b", re.I)
_FORECAST = re.compile(r"\b(?:forecast|predict)\b", re.I)
_FILLER = re.compile(r"\b(?:for|in|the|of|only|just|on|with|please|and|as|a|an|me|mein|ka|ki|ke|se|wal[aei]|instead|too|also|then|now|from|to|show|split|"
                     r"those|these|that|this|it|value|values|people|customers?|orders? from)\b|[?.,!]", re.I)
_MEASURES = {"revenue": r"(?:revenue|sales|turnover|income)", "number of orders": r"(?:number of |how many )?(?:orders|transactions)",
             "number of customers": r"(?:number of |how many )?(?:unique )?customers", "units sold": r"(?:units(?: sold)?|quantity)"}


def _spoken(name: str) -> str:
    return re.escape(name.lower()).replace("_", r"[\s_]")


def _groups(profile: dict) -> tuple[str, dict[str, str]]:
    """Pattern of everything a result can be split by, and column endings ("category") with their full name."""
    dims = [c["name"].lower() for c in profile["column_profiles"] if c["semantic_type"] in {"categorical", "boolean"}]
    ends: dict[str, str] = {}
    for d in dims:
        ends.setdefault(d.split("_")[-1], d.replace("_", " "))
    names = sorted({_spoken(d) for d in dims} | {re.escape(e) for e in ends} | {"day", "week", "month", "quarter", "year"}, key=len, reverse=True)
    return rf"(?:{'|'.join(names)})s?", ends


def merge(previous: str, text: str, profile: dict) -> str | None:
    rest, marked = text.lower().strip(" ?.!"), False
    if not rest:
        return None
    if _IT_MOVED.search(rest) and (found := re.search("|".join(_MEASURES.values()), previous, re.I)):
        return _IT_MOVED.sub(lambda m: f"{found[0]} {m[1]}", rest)  # "how much did it grow in 2024"
    if _OWN.match(rest):
        return None
    while m := _LEAD.match(rest):
        rest, marked = rest[m.end():], True
        if _OWN.match(rest):
            return None
    if len(rest.split()) > 7:
        return None
    marked = marked or rest.endswith(" instead")
    base = " " + re.sub(r"\s+", " ", previous.strip(" ?.!")) + " "
    if rest in {"why", "why is that", "why so", "but why", "kyu", "kyun", "kyon"}:
        names = [_spoken(c["name"]) for c in profile["column_profiles"] if c["semantic_type"] in {"numeric", "boolean"}]
        found = re.search(rf"\b(?:{'|'.join([*sorted(names, key=len, reverse=True), _MEASURES['revenue']])})\b", base, re.I)
        return f"what drives {found[0]}" if found else None

    group, _ = _groups(profile)
    numeric = [c["name"] for c in profile["column_profiles"] if c["semantic_type"] == "numeric"]
    measures = {**{_spoken(n): n.lower().replace("_", " ") for n in numeric}, **{p: k for k, p in _MEASURES.items()}}
    changes: list = []

    def take(pattern: re.Pattern | str) -> re.Match | None:
        nonlocal rest
        m = re.search(getattr(pattern, "pattern", pattern), rest, re.I)
        if m:
            rest = rest[:m.start()] + " " + rest[m.end():]
        return m

    # ---- what the follow-up says
    if _FORECAST.search(base) and (m := take(_AHEAD)):
        changes.append(("ahead", m[0].strip()))
    if m := take(_TIME):
        changes.append(("time", m[0].strip()))
    if m := take(_TOP):
        changes.append(("top", f"{m[1]} {m[2]}"))
    if m := take(rf"\b(?:by|per|for each|each|grouped by|split by)\s+({group}(?:\s+and\s+{group})?)\b") or take(rf"\b({group})[\s-]wise\b") \
            or take(r"\b(daily|weekly|monthly|quarterly|yearly)\b"):
        changes.append(("group", TIME_GRAINS.get(m[1], m[1])))
    negative = take(_NOT)
    for c in profile["column_profiles"]:
        if c["semantic_type"] not in {"categorical", "boolean"}:
            continue
        for v in (str(v["value"]) for v in c.get("top_values") or []):
            # "the north region": the column's own word belongs to the value
            if len(v) > 2 and v.lower() not in {"yes", "true", "false"} and take(rf"(?<!\w){re.escape(v.lower())}(?!\w)(?:\s+(?:{'|'.join(map(re.escape, c['name'].lower().split('_')))})s?\b)?"):
                changes.append(("value", (c, v)))
    if m := take(_AGG):
        changes.append(("agg", {"avg": "average", "mean": "average", "sum": "total", "max": "maximum", "min": "minimum"}.get(m[1], m[1])))
    for pattern, name in measures.items():
        if marked and take(rf"\b{pattern}\b"):
            changes.append(("measure", name))
            break
    left = re.sub(r"\s+", " ", _FILLER.sub(" ", rest)).strip()
    if left and len(not_understood(left, profile)) < len(left.split()):
        return None  # "and churn rate by contract" asks for something of its own
    if left and not (marked and len(left.split()) <= 3) or not changes and not (marked and left):
        return None

    # ---- put it into the previous question
    if any(k == "group" for k, _ in changes):
        base = re.sub(r"^ ?(?:show (?:me )?)?(?:the )?(?:top|bottom|best|worst) \w+ \w+(?: \w+)? by ", " ", base, flags=re.I)  # "top 5 customers by revenue" by month
        if _COMPLEX.search(base):
            return None
    if any(k in {"group", "top", "measure"} for k, _ in changes):  # "which region has the highest revenue" -> "revenue by region"
        base = re.sub(rf"\bwhich ({group}) (?:has|had|have|makes?|made|sells?|got|gets) (?:the )?(?:highest|lowest|most|least|best|biggest) (.+?)(?= in | for |\s*$)",
                      r"\2 by \1", base, flags=re.I)
    for kind, new in changes:
        if kind == "ahead":
            base = _AHEAD.sub(" ", base) + (" " if re.match(r"for|in|over", new) else " for the " if new.startswith("next") else " for ") + new
        elif kind == "time":
            base = _TIME.sub(" ", base) + (" " if re.match(r"(?:in|for|during|since|after|before|until|from|between|over|the|last|past|previous)\b", new) else " in ") + new
        elif kind == "group":
            base = re.sub(rf"\b(?:by|per|for each|each)\s+{group}(?:\s+and\s+{group})?\b", " ", base, flags=re.I)
            base = re.sub(r"\b(?:daily|weekly|monthly|quarterly|yearly)\b", " ", base, flags=re.I) + f" by {new}"
            for c in profile["column_profiles"]:  # "for North", then "by region": all regions again
                if c["semantic_type"] in {"categorical", "boolean"} and re.fullmatch(rf"(?:{_spoken(c['name'])}|{re.escape(c['name'].lower().split('_')[-1])})s?", new, re.I):
                    for old in (str(x["value"]) for x in c.get("top_values") or [] if len(str(x["value"])) > 2):
                        base = re.sub(rf"\b(?:(?:for|in|from|with|only|and|or)\s+)+(?:the\s+)?{re.escape(old)}(?!\w)(?:\s+{re.escape(c['name'].lower().split('_')[-1])}\b)?", " ", base, flags=re.I)
        elif kind == "top":
            base = f"{new} " + _TOP.sub(" ", base).strip()
        elif kind == "agg":
            if re.search(r"\bhow many\b|\bnumber of\b", base, re.I):
                return None
            base = f"{new} " + _AGG.sub(" ", base).strip()
        elif kind == "measure":
            old = next((m for p in sorted(measures, key=len, reverse=True) if (m := re.search(rf"\b{p}\b", base, re.I))), None)
            if old is None:
                return None
            base = base[:old.start()] + new + base[old.end():]
    chosen: dict[str, list[str]] = {}
    for c, v in (new for kind, new in changes if kind == "value"):
        for old in (str(x["value"]) for x in c.get("top_values") or []):  # Electronics replaces Clothing, not adds to it
            base = re.sub(rf"\b(?:(?:for|in|from|with|only|excluding|and|or)\s+)*(?<!\w){re.escape(old)}(?!\w)", " ", base, flags=re.I)
        chosen.setdefault(c["name"], []).append(v)
    for values in chosen.values():
        base += f" {'excluding' if negative else 'for'} {' and '.join(values)}"
    if left:
        base += f" for {left}"  # not known: the answer will say so, in the right context
    return re.sub(r"\s+", " ", base).strip()


def suggest(question: str, table: str, profile: dict, limit: int = 3, rules=None) -> list[str]:
    """Short next questions. Each has been tried: the rules understand it and it changes the answer."""
    from app.sql.generator import rule_based_sql
    rules = rules or (lambda text: rule_based_sql(text, table, profile))
    q = question.lower()
    dims = [c for c in profile["column_profiles"] if c["semantic_type"] == "categorical" and 2 <= c.get("unique", 0) <= 12]
    free = [c for c in dims if not re.search(rf"\b{_spoken(c['name'])}\b|\b{re.escape(c['name'].lower().split('_')[-1])}\b", q)
            and not any(str(v["value"]).lower() in q for v in c.get("top_values") or [])]
    when = next((c for c in profile["column_profiles"] if c["semantic_type"] == "datetime" and c.get("min") and c.get("max")), None)
    grain = re.search(r"\b(?:day|week|month|quarter|year|daily|weekly|monthly|quarterly|yearly)\b", q)
    ideas = [f"By {c['name'].lower().replace('_', ' ')}" for c in free[:1]]
    if when and not grain and when["min"][:7] != when["max"][:7]:
        ideas.append("By month")
    if when and grain and re.search(_MEASURES["revenue"], q) and "growth" not in q:
        ideas.append("Month over month revenue growth")
    if when and not _TIME.search(q) and when["min"][:4] != when["max"][:4]:
        ideas.append(f"Only {when['max'][:4]}")
    ideas += [f"Only {c['top_values'][0]['value']}" for c in free[1:2] if c.get("top_values")]
    ideas += [f"By {c['name'].lower().replace('_', ' ')}" for c in free[1:3]]
    try:
        seen, out = {(rules(question) or {}).get("sql")}, []
        for idea in ideas:
            full = merge(question, idea, profile) or (idea if " " in idea and "growth" in idea else None)
            tried = rules(full) if full else None
            if tried and not tried["notes"] and tried["sql"] not in seen:
                seen.add(tried["sql"])
                out.append(idea)
            if len(out) == limit:
                break
        return out
    except Exception:  # a suggestion is never worth losing the answer for
        return []
