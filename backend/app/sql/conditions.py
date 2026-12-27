"""Find the filters in a plain-English question (rule-based generator, no LLM).

Each finder returns SQL conditions and blanks the words it used, so "tenure over 12
months" becomes a filter on tenure and is not also read as "measure tenure per month".
Blanking keeps the text length, so word positions stay valid. Anything recognised but
not usable becomes a note that is shown next to the answer, never silently dropped.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

_OPS = [(r"at least|no less than|>=", ">="), (r"at most|no more than|up to|<=", "<="),
        (r"over|above|more than|greater than|higher than|exceed(?:s|ing)?|>", ">"),
        (r"under|below|less than|fewer than|lower than|<", "<")]
_COMPARE = re.compile("(" + "|".join(p for p, _ in _OPS) + r")\s*[$€£₹]?\s*(\d[\d,]*(?:\.\d+)?)"
                      r"(?:\s*(days?|weeks?|months?|quarters?|years?)\b)?")
_BETWEEN = re.compile(r"\bbetween\s+[$€£₹]?\s*(\d+(?:\.\d+)?)\s+(?:and|to)\s+[$€£₹]?\s*(\d+(?:\.\d+)?)\b")
_NONE = re.compile(r"\b(?:never|no|zero|without(?: any)?|did ?n[o']t|have ?n[o']t|has ?n[o']t)\b")
_TENURE = re.compile(r"\b(?:been )?(?:with us|a customer|customers? for|subscribed)\b")
_PAY = re.compile(r"\b(?:pay|pays|paying|paid|spend|spends|spending|spent|charged|costs?|costing)\W+(?:\w+\W+)?$")
_MONEY = re.compile(r"(^|_)(charges?|price|amount|spend|cost|fee|bill|payment|fare)(_|$)")
_MEASURE_WORD = re.compile(r"\b(revenue|sales|orders?|customers?|rate|units)\W+(?:\w+\W+)?$")
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_PERIOD = re.compile(r"\b(?:(since|after|before|until)\s+)?(?:(q[1-4]|(?:" + "|".join(_MONTHS) + r")[a-z]*)\s+(?:of\s+)?)?"
                     r"((?:19|20)\d\d)\b(?!-)")
_RELATIVE = re.compile(r"\b(?:last|past|previous)\s+(?:(\d+)\s+)?(day|week|month|quarter|year)(s?)\b")


_MONTH = "(" + "|".join(_MONTHS) + r")[a-z]*"
_D = r"(\d{1,2})(?:st|nd|rd|th)?"
_YEAR = r"((?:19|20)\d\d)"
ISO = re.compile(r"\b(?:(since|after|before|until|till|on|from)\s+)?((?:19|20)\d\d-\d\d-\d\d)\b")
DAY_ONLY = re.compile(rf"\b(?:{_D}\s+(?:of\s+)?{_MONTH}|(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+{_D})\b(?!\s*%)", re.I)


def iso_dates(text: str, years: set[int] = frozenset()) -> str:
    """"5th of march, 2024", "March 5 2024" and "05/03/2024" (day first) become 2024-03-05. With data from one year, the year may be left out."""
    def iso(year, month, day, said):
        month = month if isinstance(month, int) else _MONTHS.index(month[:3].lower()) + 1
        try:
            return date(int(year), month, int(day)).isoformat()
        except ValueError:
            return said  # 31 february
    if not re.search(r"\d", text):
        return text
    out = re.sub(rf"\b{_D}(\s*-\s*|\s+(?:and|to|till|until)\s+){_D}\s+(?:of\s+)?({_MONTH}),?\s+{_YEAR}\b",  # "5 to 12 march 2024"
                 lambda m: f"{m[1]} {m[4]} {m[6]} {'to' if '-' in m[2] else m[2].strip()} {m[3]} {m[4]} {m[6]}", text, flags=re.I)
    out = re.sub(rf"\b{_D}\s+(?:of\s+)?({_MONTH})(\s+(?:and|to|till|until)\s+{_D}\s+(?:of\s+)?{_MONTH},?\s+{_YEAR}\b)", lambda m: f"{m[1]} {m[2]} {m[7]}{m[4]}", out, flags=re.I)
    if len(years) == 1:
        out = re.sub(rf"\b(?:on|since|after|before|until|between|from|and|to)\s+{DAY_ONLY.pattern}(?!,?\s+(?:19|20)\d\d)", lambda m: f"{m[0]} {next(iter(years))}", out, flags=re.I)
    out = re.sub(rf"\b{_D}\s+(?:of\s+)?{_MONTH},?\s+{_YEAR}\b", lambda m: iso(m[3], m[2], m[1], m[0]), out, flags=re.I)
    out = re.sub(rf"\b{_MONTH}\s+{_D},?\s+{_YEAR}\b", lambda m: iso(m[3], m[1], m[2], m[0]), out, flags=re.I)

    def slashed(m):
        a, b = int(m[1]), int(m[2])
        return iso(m[3], a, b, m[0]) if b > 12 else iso(m[3], b, a, m[0])
    return re.sub(rf"\b(\d{{1,2}})[/.-](\d{{1,2}})[/.-]{_YEAR}\b", slashed, out)


def blank(q: str, start: int, end: int) -> str:
    return q[:start] + " " * (end - start) + q[end:]


def stem(w: str) -> str:
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    return w[:-1] if w.endswith("s") and not w.endswith("ss") else w


def _nearest_column(q: str, start: int, end: int, numeric: list[str]) -> tuple[str, list[tuple[int, int]]] | None:
    """The numeric column named closest to a comparison: up to 4 words before it, else 3 words after."""
    # "more than 3 support tickets": a full column name right after the number beats words before it.
    for col in sorted(numeric, key=len, reverse=True):
        name = r"\W+".join(rf"{re.escape(stem(w))}(?:s|es)?" for w in col.lower().split("_"))
        if m := re.match(rf"\W+{name}\b", q[end:]):
            return col, [(end, end + m.end())]
    before = list(re.finditer(r"[a-z0-9]+", q[:start]))[-4:]
    after = [m for m in re.finditer(r"[a-z0-9]+", q) if m.start() >= end][:3]
    # "monthly charges for tenure above 12": what follows "for" is the condition, what stands before it is the measure.
    cut = max((i for i, m in enumerate(before) if m.group() in {"for", "with", "where", "whose", "when", "if", "having"}), default=None)
    clause = before[cut + 1:] if cut is not None else before
    for window, nearest_last in ((clause, True), (before, True), (after, False)):
        best = None
        for order, col in enumerate(numeric):
            words = {stem(w) for w in col.lower().split("_") if len(w) > 2}
            hits = [m for m in window if stem(m.group()) in words  # also "weigh" for weight
                    or (len(m.group()) >= 5 and any(w.startswith(stem(m.group())) for w in words))]
            if not hits:
                continue
            distance = start - hits[-1].end() if nearest_last else hits[0].start() - end
            rank = (-len(hits), distance, order)
            if best is None or rank < best[0]:
                best = (rank, col, [m.span() for m in hits])
        if best:
            return best[1], best[2]
    return None


def numeric_conditions(q: str, numeric: list[str]) -> tuple[str, list[str], list[str], list[str]]:
    """-> (question left to parse, WHERE conditions, HAVING templates with {measure}, notes)."""
    where, having, notes = [], [], []
    for m in list(_BETWEEN.finditer(q)):
        found = None if re.fullmatch(r"(19|20)\d\d", m.group(1)) else _nearest_column(q, m.start(), m.end(), numeric)
        if found:
            where.append(f"{found[0]} BETWEEN {m.group(1)} AND {m.group(2)}")
            for span in [*found[1], m.span()]:
                q = blank(q, *span)
    for m in list(_NONE.finditer(q)):  # "never opened a support ticket" -> support_tickets = 0
        after = q[m.end():m.end() + 45]
        for col in numeric:
            words = [stem(w) for w in col.lower().split("_")]
            hit = re.match(r"\W+(?:\w+\W+){0,3}?(" + r"\W+".join(map(re.escape, words)) + r")(?:s|es)?\b", after)
            if hit:
                where.append(f"{col} = 0")
                q = blank(q, m.start(), m.end() + hit.end())
                break
    for col in numeric:  # "cars with 8 cylinders" -> cylinders = 8
        said = r"\W+".join(re.escape(stem(w)) for w in col.lower().split("_"))
        for m in list(re.finditer(rf"\b(?:with|have|has|had|having|exactly)\s+(?:exactly\s+)?(\d+(?:\.\d+)?)\s+{said}(?:s|es)?\b", q)):
            where.append(f"{col} = {m.group(1)}")
            q = blank(q, *m.span())
    for m in list(_COMPARE.finditer(q)):
        op = next(o for p, o in _OPS if re.fullmatch(p, m.group(1)))
        number = m.group(2).replace(",", "").rstrip(".")
        found = None
        if said := _PAY.search(q[:m.start()]):  # "pay less than 50 a month" -> monthly_charges
            per = re.match(r"\s*(?:a|per|each|every)\s+(day|week|month|year)\b", q[m.end():])
            money = [c for c in numeric if _MONEY.search(c.lower())]
            money = [c for c in money if per and per.group(1) in c.lower()] or money
            if money:
                found = money[0], [said.span()] + ([(m.end() + per.start(), m.end() + per.end())] if per else [])
        found = found or _nearest_column(q, m.start(), m.end(), numeric)
        if not found and m.group(3) and (said := _TENURE.search(q)):
            # "with us more than 24 months": the one column that counts time in that unit
            timed = [c for c in numeric if stem(m.group(3)) in {stem(w) for w in c.lower().split("_")}]
            found = (timed[0], [said.span()]) if len(timed) == 1 else None
        if found:
            col, spans = found
            where.append(f"{col} {op} {number}")
            for span in spans:
                q = blank(q, *span)
        elif _MEASURE_WORD.search(q[:m.start()]) and not m.group(3):
            having.append(f"{{measure}} {op} {number}")
        else:
            notes.append(f"The condition \"{m.group(0).strip()}\" was not applied: no matching numeric column was found.")
        q = blank(q, *m.span())
    return q, where, having, notes


def _period_bounds(part: str | None, year: int) -> tuple[date, date]:
    if part and re.fullmatch(r"q[1-4]", part):
        first, length = 3 * int(part[1]) - 2, 3
    elif part:
        first, length = _MONTHS.index(part[:3]) + 1, 1
    else:
        first, length = 1, 12
    last = first + length
    return date(year, first, 1), date(year + (last > 12), (last - 1) % 12 + 1, 1)


_PART_NAME = r"\bq[1-4]\b|\b(?:january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)\b"
_BARE_MONTH = re.compile(rf"\b(?:in|during|for|of|every|each|from|between|compare)\s+(?:the\s+month\s+of\s+)?(?:{_PART_NAME})(?!\s*\d)(?:\s*(?:,|and|to|till|until|versus|vs|or|-)\s*(?:in\s+)?(?:{_PART_NAME})(?!\s*\d))*")


def _real(day: str) -> bool:
    try:
        return bool(date.fromisoformat(day))
    except ValueError:
        return False


def date_conditions(q: str, table: str, dates: list[str]) -> tuple[str, list[str], bool, list[str]]:
    """-> (question left to parse, WHERE conditions, whether two or more periods are to be compared, notes)."""
    periods = list(_PERIOD.finditer(q))
    relative = _RELATIVE.search(q)
    if not dates:
        named = [m.group(0).strip() for m in periods] + ([relative.group(0)] if relative else [])
        return q, [], False, [f"\"{n}\" was not applied: this dataset has no date column." for n in named]
    col, where, plain = dates[0], [], []
    single = list(ISO.finditer(q))
    if single:
        found = [(m[1], date.fromisoformat(m[2])) for m in single if _real(m[2])]
        joined = len(found) == 2 and len(single) == 2 and ((single[0][1] == "from" or re.search(r"\bbetween\s+$", q[:single[0].start()])) or re.fullmatch(r"\s*(?:to|till|until|through|-)\s*", q[single[0].end():single[1].start()])
                                                           or single[1][1] in {"until", "till"} and not q[single[0].end():single[1].start()].strip())
        one = timedelta(1)
        if joined:
            a, b = sorted(d for _, d in found)
            where.append(f"({col} >= DATE '{a}' AND {col} < DATE '{b + one}')")
        else:
            edge = {"since": ">= DATE '{0}'", "from": ">= DATE '{0}'", "after": ">= DATE '{1}'", "before": "< DATE '{0}'", "until": "< DATE '{1}'", "till": "< DATE '{1}'"}
            where += [f"{col} {edge[w].format(d, d + one)}" for w, d in found if w in edge]
            on = [f"({col} >= DATE '{d}' AND {col} < DATE '{d + one}')" for d in sorted({d for w, d in found if w not in edge})]
            where += [on[0] if len(on) == 1 else f"({' OR '.join(on)})"] if on else []
        for m in single:
            q = blank(q, *m.span())
        if not joined and sum(w not in {"since", "from", "after", "before", "until", "till"} for w, _ in found) > 1:
            return q, where, True, []
        periods = list(_PERIOD.finditer(q))
    # "from march 2024 to may 2024", "between 2022 and 2024", "jan 2024 to mar 2024"; not "orders from West in 2023 and 2024"
    is_range = len(periods) > 1 and bool(re.search(r"\b(?:between|from)\s+(?:the\s+)?$", q[:periods[0].start()])
                                         or re.fullmatch(r"\s*(?:to|till|until|through|-)\s*", q[periods[0].end():periods[1].start()]))
    split = not is_range or bool(re.search(r"\b(?:chang\w*|compar\w*|differ\w*|grow\w*|grew|trend|versus|vs|increas\w*|decreas\w*|drop\w*|fell|rose)\b", q))
    for m in periods:
        start, end = _period_bounds(m.group(2), int(m.group(3)))
        word = m.group(1)
        if word == "since":
            where.append(f"{col} >= DATE '{start}'")
        elif word == "after":
            where.append(f"{col} >= DATE '{end}'")
        elif word == "before":
            where.append(f"{col} < DATE '{start}'")
        elif word == "until":
            where.append(f"{col} < DATE '{end}'")
        else:
            plain.append((start, end))
        q = blank(q, *m.span())
    if plain:
        spans = [(min(p[0] for p in plain), max(p[1] for p in plain))] if is_range else sorted(set(plain))
        parts = [f"({col} >= DATE '{a}' AND {col} < DATE '{b}')" for a, b in spans]
        where.append(parts[0] if len(parts) == 1 else f"({' OR '.join(parts)})")
    notes, two_months = [], False
    if m := _BARE_MONTH.search(q):  # "in march", with no year: march of every year
        words = re.findall(_PART_NAME, m[0])
        numbers = [int(w[1]) if w[0] == "q" else _MONTHS.index(w[:3]) + 1 for w in words]
        unit = "QUARTER" if words[0][0] == "q" else "MONTH"
        if len({w[0] == "q" for w in words}) == 1:
            if len(numbers) == 2 and re.search(r"\b(?:to|till|until)\b|-|\bbetween\b", m[0]):
                a, b = numbers
                where.append(f"{unit}({col}) BETWEEN {a} AND {b}" if a <= b else f"({unit}({col}) >= {a} OR {unit}({col}) <= {b})")
            else:
                where.append(f"{unit}({col}) = {numbers[0]}" if len(numbers) == 1 else f"{unit}({col}) IN ({', '.join(map(str, sorted(numbers)))})")
                two_months = len(numbers) > 1 and bool(re.search(r"\b(?:compar\w*|versus|vs|than|differ\w*)\b", q))
            q = blank(q, *m.span())
    if relative:
        n, unit = int(relative.group(1) or 1), relative.group(2)
        where.append(f"{col} > (SELECT MAX({col}) FROM {table}) - INTERVAL {n} {unit.upper()}")
        notes.append(f"\"{relative.group(0)}\" is counted back from the latest date in the data, not from today.")
        q = blank(q, *relative.span())
    return q, where, len(plain) > 1 and split or two_months, notes


def flag_condition(q: str, column: str, positive: str, words: str) -> str | None:
    """"customers who churned", "churned customers", "how many have churned" keep only those rows.
    `words` is a pattern for the flag. "Churn rate" and "by churn" are left alone."""
    if re.search(rf"\b(?:by|per|each|and|or|versus|vs)\s+(?:{words})", q) or re.search(rf"(?:{words})\W+(?:rate|percent|share)", q):
        return None
    who = r"\b(?:who|that|which|have|has|had|did|do|are|were|is|was)\s+"
    no = re.search(rf"\b(?:not|never|n't|didnt|havent|non)\W+(?:\w+\W+)?(?:{words})", q)
    yes = re.search(rf"{who}(?:already\s+)?(?:{words})", q) or re.search(rf"(?:{words})\s+(?:customers?|users?|people|clients?|orders?)\b", q) \
        or re.search(rf"\bhow many\b.*\b(?:{words})", q)
    if no or yes:
        return f"LOWER(CAST({column} AS VARCHAR)) {'<>' if no else '='} '{positive.lower()}'"
    return None


_SHORT_WORDS = {"it", "is", "in", "on", "at", "to", "of", "or", "no", "so", "us", "me", "my", "we", "he", "as", "an", "am", "be", "by", "do", "go", "if", "up", "ok"}


def value_conditions(q: str, cols: list[dict], skip: set[str], typed: str = "") -> list[str]:
    """Category values named in the question; several values of one column are combined. `typed` is the question as it was
    written: "managers in IT" names a department, "is it" does not."""
    out = []
    for c in cols:
        if c["name"] in skip or c["semantic_type"] not in {"categorical", "boolean"}:
            continue
        keep, drop = [], []
        for v in c.get("top_values", []):
            val = str(v["value"])
            if len(val) > 2:  # "failed" also names the value Fail
                m = re.search(rf"\b{re.escape(val.lower())}(?:s|ed)?(?!\w)", q)
            else:  # "section B": a short value counts only right after its column's name
                m = re.search(rf"\b{re.escape(c['name'].lower().split('_')[-1])}\s+{re.escape(val.lower())}(?!\w)", q)
                if not m and len(val) == 2 and val.isalpha() and val.isupper() and (
                        val.lower() not in _SHORT_WORDS or not typed.isupper() and re.search(rf"\b{val}\b", typed)):
                    m = re.search(rf"\b{val.lower()}\b", q)
            if m:
                negated = re.search(r"\b(not|except|excluding|without|other than)\s+(the\s+|for\s+|in\s+)?$", q[:m.start()])
                (drop if negated else keep).append("'" + val.replace("'", "''") + "'")
        for values, one, many in ((keep, "=", "IN"), (drop, "<>", "NOT IN")):
            if values:
                out.append(f"{c['name']} {one} {values[0]}" if len(values) == 1
                           else f"{c['name']} {many} ({', '.join(values)})")
    return out
