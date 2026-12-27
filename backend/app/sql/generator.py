"""Natural language -> DuckDB SQL.

Two generators share one interface:
- `llm_sql`        : prompt grounded in retrieved schema chunks, metric definitions and
                     past examples (RAG). Used when an LLM key is configured.
- `rule_based_sql` : deterministic parser over the dataset profile + metric layer.
                     Handles the common analytics shapes (aggregate by dimension, time
                     trends, top-N, filters) with no LLM at all, and doubles as the
                     repair fallback when LLM SQL fails validation.
"""
from __future__ import annotations

import re
from datetime import date

import sqlglot
from sqlglot import exp

from app.llm import client as llm
from app.rag.chunking import column_roles, infer_metrics
from app.rag.embeddings import tokenize
from app.sql.conditions import ISO, _PERIOD, date_conditions, flag_condition, numeric_conditions, value_conditions
from app.sql.conditions import stem as _stem
from app.sql import special
from app.sql.compare import WEEKEND_OR_NOT, absent_sql, part_of_period, side_by_side_sql, top_share_sql
from app.sql.grouped import asks_top_each, spread_sql, top_each_sql
from app.sql.trends import trend_sql
from app.sql.phrasing import adapt, fix_spelling, not_understood, spelling_note, vocabulary

SQL_SYSTEM = """You are QueryMind's SQL agent. Write ONE read-only DuckDB SQL query.
Rules:
- Use ONLY the table and columns listed. Never invent columns.
- Prefer the provided metric definitions for business terms (revenue, AOV, rates).
- Use date_trunc('month', col) for monthly trends; order time series by time ascending.
- Round money/ratios with ROUND(x, 2). Add LIMIT 50 unless the question needs fewer rows.
- No DDL/DML, no file functions.
Return JSON: {"sql": "...", "explanation": "one sentence"}"""

TIME_GRAINS = {"daily": "day", "day": "day", "weekly": "week", "week": "week", "monthly": "month",
               "month": "month", "months": "month", "quarterly": "quarter", "quarter": "quarter",
               "yearly": "year", "year": "year", "annual": "year", "trend": "month", "over time": "month"}
WORD_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10}


def _schema_text(table: str, profile: dict) -> str:
    lines = [f"TABLE {table}("]
    for c in profile["column_profiles"]:
        extra = ""
        if c.get("top_values"):
            extra = " values: " + ", ".join(str(v["value"]) for v in c["top_values"][:6])
        elif c["semantic_type"] in {"numeric", "datetime"}:
            extra = f" range: {c.get('min')} .. {c.get('max')}"
        lines.append(f"  {c['name']} {c['dtype']} -- {c['semantic_type']}{extra}")
    return "\n".join(lines) + "\n)"


def llm_sql(question: str, table: str, profile: dict, context: dict,
            previous_sql: str | None = None, errors: list[str] | None = None) -> dict:
    parts = [f"QUESTION: {question}", "", "SCHEMA:", _schema_text(table, profile)]
    if context.get("metrics"):
        parts += ["", "METRIC DEFINITIONS:"] + [f"- {m['name']} = {m['sql']}" for m in context["metrics"]]
    if context.get("hits"):
        parts += ["", "RETRIEVED CONTEXT:"] + [f"- {h['text']}" for h in context["hits"][:6]]
    if context.get("examples"):
        parts += ["", "SIMILAR PAST QUESTIONS:"] + [f"Q: {e['question']}\nSQL: {e['sql']}" for e in context["examples"]]
    if previous_sql:
        parts += ["", "YOUR PREVIOUS SQL FAILED:", previous_sql, "ERRORS:", *errors, "Fix it."]
    out = llm.complete_json(SQL_SYSTEM, "\n".join(parts))
    return {"sql": out.get("sql", ""), "explanation": out.get("explanation", ""), "generator": llm.model_name()}


# --------------------------------------------------------------------------- rule-based

# Everyday words for common flag columns ("likely to leave" -> churn).
_LEAVE = r"\b(leav(e|es|ing)|quit(s|ting)?|cancel\w*|attrition)\b"
SYNONYMS = {"churn": _LEAVE, "churned": _LEAVE, "attrition": _LEAVE + r"|\b(churned|left)\b"}


def _synonym(q: str, col: str) -> re.Match | None:
    pattern = SYNONYMS.get(col.lower())
    return re.search(pattern, q) if pattern else None


UNITS = {"months", "month", "days", "years", "hours", "minutes", "usd", "eur", "inr", "pct", "kg", "cm", "km"}
# Adding these up means nothing, so without a word like "total" the average is meant.
_NOT_ADDITIVE = re.compile(r"(^|_)(unit_)?(price|rate|score|rating|age|discount|pct|percent|temperature|tenure|height|weight|speed|salary|wages?|marks?|attendance|gpa)(_|$)")
_NOT_HANDLED = re.compile(r"\b(correlat\w*|percentile|standard deviation|variance|cumulative|running total|moving average|"
                          r"growth|month over month|year over year|if we|would|why|difference between)\b")


def _named(q: str, name: str) -> re.Match | None:
    """A column's full name in the question. Short names must be whole words; longer ones may have an ending."""
    ending = r"s?(?![a-z0-9])" if len(name) <= 4 else ""
    return re.search(rf"(?<![a-z0-9]){re.escape(name)}{ending}", q)


def _mentions(q: str, toks: set[str], col: str) -> bool:
    words = col.lower().split("_")
    name = col.lower().replace("_", " ")
    if _named(q, name) or _synonym(q, col):  # whole words: "age" is not in "average"
        return True
    stems = {_stem(w) for w in toks}
    # A unit in the name is often left out: "tenure" means tenure_months.
    meaningful = [w for w in words if w not in {"id", "of", "the", "is"} | UNITS and len(w) > 2]
    return bool(meaningful) and all(_stem(w) in stems for w in meaningful)


def _position(q: str, col: str) -> int:
    """Where the question first mentions a column, so dimensions keep the question's order."""
    name = col.lower().replace("_", " ")
    if exact := _named(q, name):
        return exact.start()
    hits = [m.start() for w in col.lower().split("_") if len(w) > 2
            for m in [re.search(rf"\b{re.escape(_stem(w))}", q)] if m]
    syn = _synonym(q, col)
    return min(hits + ([syn.start()] if syn else []), default=len(q))


FLAG_VALUES ={"yes", "no", "true", "false", "1", "0", "y", "n"}


def _entity_column(q: str, cols: list[dict]) -> tuple[str, str] | None:
    """Column for the thing being ranked ("top 10 customers", "which products"): name, then ID, then category."""
    usable = [c["name"] for c in cols if c["semantic_type"] in {"identifier", "text", "categorical"}]
    if re.match(r"\W*who(?:se)?\b", q) and re.search(r"highest|lowest|most|least|best|worst|biggest|top", q):
        # "Who got the highest marks": one row per person
        people = [c for c in usable if re.search(r"(^|_)name$", c.lower())] or [c for c in usable if re.search(r"(customer|client|user|student|employee)_?id$", c.lower())]
        if people:
            return people[0], _stem(re.sub(r"_?(name|id)$", "", people[0].lower())) or "name"
    m = re.search(rf"\b(?:(?:top|bottom|best|worst|which)\s+(?:(?:\d+|{'|'.join(WORD_NUM)})\s+)?|by |per |each )([a-z]+)", q)
    if not m or len(m.group(1)) < 3:
        return None
    noun = _stem(m.group(1))
    for wanted in (f"{noun}_name", noun, f"{noun}_id"):
        if match := next((c for c in usable if c.lower() == wanted), None):
            return match, noun
    match = next((c["name"] for c in cols if c["semantic_type"] == "categorical"
                  and noun in {_stem(w) for w in c["name"].lower().split("_")}), None)
    return (match, noun) if match else None


_GENERIC = {"total", "average", "monthly", "yearly", "daily", "weekly", "number", "count", "value", "customer", "order", "unit", "year", "day", "week", "quarter"} | UNITS


def _partly_named(q: str, numeric: list[str]) -> list[str]:
    """"Average price" means unit_price when it is the only numeric column with that word."""
    owners: dict[str, list[str]] = {}
    for col in numeric:
        for w in {_stem(w) for w in col.lower().split("_") if len(w) >= 4} - _GENERIC:
            owners.setdefault(w, []).append(col)
    found = [owners[w][0] for w in (_stem(t) for t in re.findall(r"[a-z]+", q)) if len(owners.get(w, [])) == 1]
    return list(dict.fromkeys(found))


def _example(numeric: list[str], dims: list[str]) -> str:
    measure = f"average {numeric[0]}" if numeric else "how many rows"
    return (measure + (f" by {dims[0]}" if dims else "")).replace("_", " ")


NESTED = re.compile(r"\b(in|for|from|of|within|at|by) the \w+(?: \w+)? (?:with|that has|having) the "
                    r"(highest|lowest|most|least|best|worst|largest|smallest|biggest)\b")
SHARE = re.compile(r"\b(percent\w*|share|proportion|fraction)\s+of\b|%\s+of\b")


def _share_sql(table: str, measure: str, alias: str, group_dims: list[str], value_where: list[str],
               other_where: list[str], dims: list[str]) -> str | None:
    """"What percentage of revenue comes from West?" needs the total over every region, so the
    region filter is applied after the shares are computed, not before. The total is computed on
    its own, because distinct counts of the parts do not add up to the distinct count of the whole."""
    if len(value_where) > 1:
        return None  # "Groceries in West": unclear what the total is
    asked = value_where
    if asked:
        dim = next((d for d in dims if asked[0].startswith(f"{d} ")), None)
    else:
        dim = group_dims[0] if group_dims else None
    if dim is None:
        return None
    where = other_where + [f"{dim} IS NOT NULL"]
    raw = measure[len("ROUND("):-len(", 2)")] if measure.startswith("ROUND(") else measure
    conditions = " AND ".join(where)
    inner = (f"SELECT {dim}, {measure} AS {alias}, ROUND(100.0 * ({raw}) / (SELECT {raw} FROM {table} WHERE {conditions}), 1) "
             f"AS percent_of_total\nFROM {table}\nWHERE {conditions}\nGROUP BY {dim}")
    if asked:
        return f"SELECT * FROM (\n{inner}\n) AS shares\nWHERE {asked[0]}"
    return f"{inner}\nORDER BY percent_of_total DESC\nLIMIT 50"


def _part_of(q: str, value_where: list[str], cols: list[dict]) -> str | None:
    """Which condition is the part being measured: in "percentage of orders in West paid by UPI", the one that comes with the verb."""
    if len(value_where) == 1:
        return value_where[0]
    after_verb = []
    for w in value_where:
        value = re.search(r"'([^']+)'", w)[1].lower()
        before = q[:q.find(value)] if value in q else ""
        if re.search(r"\b(?:are|is|were|was|comes?|came|paid|bought|made|belongs?)\b(?:(?!\b(?:in|for|within|among)\b).)*$", before):
            after_verb.append(w)
    return after_verb[0] if len(after_verb) == 1 else None


def rule_based_sql(question: str, table: str, profile: dict) -> dict:
    plain, simple = adapt(question, profile), lambda q: rule_based_sql(q, table, profile)
    if found := side_by_side_sql(plain, profile, simple, "revenue" in {m["name"] for m in infer_metrics(table, profile["column_profiles"])}) or top_share_sql(plain, simple):
        return found
    cols = profile["column_profiles"]
    if found := absent_sql(plain, profile, column_roles(cols), {m["name"]: m["sql"] for m in infer_metrics(table, cols)}, table):
        return found
    if trend := trend_sql(adapt(question, profile), profile, lambda q: rule_based_sql(q, table, profile)):
        return trend
    said, again = adapt(question, profile), lambda q: rule_based_sql(q, table, profile)
    if spread := spread_sql(said, [c["name"] for c in profile["column_profiles"] if c["semantic_type"] == "numeric"], again):
        return spread
    if best := top_each_sql(said, {m["name"] for m in infer_metrics(table, profile["column_profiles"])}, again):
        return best
    if two := _two_step_sql(question, table, profile):
        return two
    out = _rules_sql(question, table, profile)
    if asks_top_each(said):
        out["notes"].append("You asked for the best in each group, but I could not work out both groups, so this is only a simple ranking.")
    if not NESTED.search(question.lower()) and special.split_steps(
            adapt(question, profile), "revenue" in {m["name"] for m in infer_metrics(table, profile["column_profiles"])}):
        out["notes"].append("This question has two steps, and I could only do one of them, so this may not answer it.")
    more = special.doubts(adapt(question, profile).lower(), out["sql"], vocabulary(profile))
    out["notes"] += [n for n in more if not ("not one" in n and any("not an average" in x for x in out["notes"]))]
    return out


def _two_step_sql(question: str, table: str, profile: dict) -> dict | None:
    """Find the group first, then answer the rest inside it. None when either step is not fully understood."""
    metrics = {m["name"] for m in infer_metrics(table, profile["column_profiles"])}
    steps = special.split_steps(adapt(question, profile), "revenue" in metrics)
    if not steps:
        return None
    first, second = (rule_based_sql(s, table, profile) for s in steps)
    a, b = (sqlglot.parse_one(x["sql"], read="duckdb") for x in (first, second))
    dims = {c["name"] for c in profile["column_profiles"] if c["semantic_type"] in {"categorical", "boolean", "identifier", "text"}}
    group = a.args.get("group")
    if not (isinstance(a, exp.Select) and isinstance(b, exp.Select) and group and len(group.expressions) == 1 and group.expressions[0].name in dims
            and b.args.get("from_")) or [n for n in first["notes"] + second["notes"] if not (n.startswith("I read ") or n.endswith("left out of the total."))]:
        return None
    dim = group.expressions[0].name
    if any(c.name == dim for c in b.find_all(exp.Column)):
        return None
    chosen = exp.select(dim).from_(a.limit(1).subquery("first_step"))
    simple = isinstance(b.args["from_"].this, exp.Table)
    for select in list(b.find_all(exp.Select)):  # a share reads the table twice: once for the part, once for the total
        if isinstance(select.args["from_"].this, exp.Table):
            select.where(exp.column(dim).eq(chosen.copy().subquery()), copy=False)
    # Name the group that was found, after the column being ranked.
    if not simple:
        b.append("expressions", exp.alias_(chosen.copy().subquery(), dim))
    elif inner := b.args.get("group"):
        b.set("expressions", [*b.expressions[:-1], exp.column(dim), b.expressions[-1]])
        inner.append("expressions", exp.column(dim))
    else:
        b.set("expressions", [exp.func("MAX", exp.column(dim)).as_(dim), *b.expressions])
    return {"sql": b.sql(dialect="duckdb", pretty=True), "generator": "rule-based", "notes": first["notes"] + second["notes"],
            "explanation": f"First finds {steps[0]}. Then, only inside that {dim.replace('_', ' ')}: {second['explanation'][:1].lower()}{second['explanation'][1:]}"}


def _rules_sql(question: str, table: str, profile: dict) -> dict:
    question, spelling = fix_spelling(question, vocabulary(profile))
    q = asked = adapt(question, profile).lower()
    cols = profile["column_profiles"]
    metrics = {m["name"]: m["sql"] for m in infer_metrics(table, cols)}
    numeric = [c["name"] for c in cols if c["semantic_type"] == "numeric"]
    dims = [c["name"] for c in cols if c["semantic_type"] in {"categorical", "boolean"}]
    dates = [c["name"] for c in cols if c["semantic_type"] == "datetime"]

    # ---- conditions first, so their words are not read again as measures or groupings
    if not_handled := _NOT_HANDLED.search(q):
        unsupported = f"The built-in rules do not cover \"{not_handled.group(0)}\", so this may answer only part of the question."
    else:
        unsupported = ""
    limit_match = re.search(r"\b(?:top|bottom|best|worst|which)\s+(\d+|" + "|".join(WORD_NUM) + r")\b", q)
    roles = column_roles(cols)
    q, place = special.ordinal(q)
    q, each_customer = special.per_customer(q, roles, metrics, cols, profile["rows"])
    q, worth = special.order_worth(q, roles, metrics, cols, profile["rows"])
    q, size = special.group_size(q) if not each_customer else (q, [])
    q, num_where, having, notes = numeric_conditions(q, numeric)
    having = having + size
    num_where += [worth] if worth else []
    if gap := special.outside(q, next((c for c in cols if c["name"] in dates[:1]), None)):
        notes.append(gap)
    q, part_where, part_note = part_of_period(q, dates)
    notes += [part_note] if part_note else []
    versus = special.two_periods(q, dates) if special.MORE_BY.search(asked) else []
    by_weekday = bool(dates and special.WEEKDAY.search(q))
    if by_weekday:
        q = special.WEEKDAY.sub(" ", q)
    day_type = bool(dates) and WEEKEND_OR_NOT.search(q)
    if day_type:
        q = WEEKEND_OR_NOT.sub(" ", q)
    q, weekend_where = special.weekend(q, dates)
    num_where += weekend_where
    q, date_where, many_periods, date_notes = date_conditions(q, table, dates)
    date_where = part_where + date_where
    notes += date_notes + ([unsupported] if unsupported else [])
    if spelling:
        notes.append(spelling_note(spelling))
    if unknown := [w for w in not_understood(q, profile) if w not in unsupported]:
        notes.append("I did not find " + ", ".join(f"\"{w}\"" for w in unknown[:4]) + " in this data, so the answer leaves that out "
                     "and may not be what you asked.")
    if NESTED.search(q):
        notes.append("This question has two steps (find the top group, then look inside it). Only a simple breakdown "
                     "is shown, so it may not answer the question.")
    toks = set(tokenize(q))
    q, two_columns = special.column_against_column(q, numeric)
    if two_columns:
        num_where.append(two_columns)
        toks = set(tokenize(q))
    q, split_by, too_fine = special.numeric_grouping(q, [c for c in cols if c["semantic_type"] == "numeric"],
                                                    [c["name"] for c in cols if c["semantic_type"] in {"categorical", "boolean", "text", "identifier"}])
    if too_fine:
        notes.append(f"{too_fine.replace('_', ' ').capitalize()} has too many different values to split by, so this is not split.")
    if split_by or too_fine:
        toks = set(tokenize(q))

    known_values = "".join(f"|{re.escape(v)}" for v in {str(v["value"]).lower() for c in cols for v in c.get("top_values") or []} if v)

    # ---- measure
    measure, alias = "COUNT(*)", "row_count"
    mentioned_num = sorted((c for c in numeric if _mentions(q, toks, c)), key=lambda c: _position(q, c))
    counting = re.search(r"\bhow many\b|\bnumber of\b|\bcount\b", q)
    if not mentioned_num and not counting:
        mentioned_num = _partly_named(q, numeric)
    quantity = roles.get("quantity")
    single_order = "order" in roles and "revenue" in metrics and special.SINGLE_ORDER.search(q)
    per_order = bool(quantity and "order" in roles and special.PER_ORDER.search(q) and re.search(r"\b(average|avg|mean|typical|how many)\b", q))
    names_group = any(_mentions(q, toks, d) for d in dims) or _entity_column(q, cols) is not None \
        or bool(dates) and any(re.search(rf"\b{k}\b", q) for k in TIME_GRAINS)
    boolean_cols = [c["name"] for c in cols if c["semantic_type"] == "boolean"
                    and {str(v["value"]).lower() for v in c.get("top_values", [])} <= FLAG_VALUES]
    flags = [b for b in boolean_cols if _mentions(q, toks, b)  # "survival rate" -> survived
             or ("_" not in b and len(b) >= 6 and re.search(rf"\b{re.escape(b.lower()[:6])}\w*\s+rate\b", q))]
    flag_where, two_sides = [], None
    for b in list(flags):
        stem_word = r"\W+".join(re.escape(_stem(w)) for w in b.lower().split("_"))
        words = rf"{stem_word}(?:e?d|s)?" + (f"|{SYNONYMS[b.lower()]}|left" if b.lower() in SYNONYMS else "")
        positive = re.search(r"= '([^']*)'", metrics[f"{b}_rate"]).group(1)
        both = two_sides = re.search(r"\b(?:than|versus|vs)\b.*\b(?:who|that) (?:have not|has not|did not|didn't|do not|don't|stay|remain)", q)  # "than people who stayed"
        if not both and (condition := flag_condition(q, b, positive, words)):
            flag_where.append(condition)
            flags.remove(b)
    asks_share = bool(re.search(r"\b(percent\w*|share|proportion|fraction)\s+of\b|%\s+of\b", q))
    rate_word = re.search(r"\b(rate|percent|share|proportion|likely)", q)
    if rate_word and len(flags) > 1:
        # "Churn rate for senior citizens": the rate belongs to the flag named just before it.
        before = [b for b in flags if _position(q, b) < rate_word.start()]
        flags = sorted(before, key=lambda b: -_position(q, b)) + [b for b in flags if b not in before]
    rate_col = flags[0] if flags else None
    if single_order:
        low = re.search(r"smallest|lowest|cheapest", single_order[0])
        measure, alias = ("MIN" if low else "MAX") + metrics["revenue"][3:], "smallest_order" if low else "largest_order"
        if next(c.get("unique", 0) for c in cols if c["name"] == roles["order"]) < profile["rows"]:
            notes.append("An order can have several rows here. This is the value of one row, not of a whole order.")
    elif {"order", "customer"} <= set(roles) and re.search(r"\b(?:average|avg|mean|typical)\b.*\b(?:orders|purchases|transactions) (?:per|for each|by each) (?:customer|buyer|client)\b", q):
        measure, alias = f"COUNT(DISTINCT {roles['order']}) * 1.0 / COUNT(DISTINCT {roles['customer']})", "avg_orders_per_customer"
        q = re.sub(r"\b(?:per|for each|by each) (?:customer|buyer|client)\b", " ", q)
    elif per_order:
        measure, alias = f"SUM({quantity}) * 1.0 / COUNT(DISTINCT {roles['order']})", f"avg_{quantity}_per_order"
    elif re.search(r"(average|avg|mean|typical) (order|transaction|basket) (value|size|amount|worth)|\baov\b", q) and "average_order_value" in metrics:
        measure, alias = metrics["average_order_value"], "avg_order_value"
    elif "revenue" in metrics and re.search(r"\bmedian (?:order|transaction|basket|sale|purchase)s?(?: (?:value|size|amount|worth))?\b", q) \
            and next((c.get("unique", 0) for c in cols if c["name"] == roles.get("order")), 0) >= profile["rows"]:
        measure, alias = "MEDIAN" + metrics["revenue"][3:], "median_order_value"
    elif re.search(r"revenue|sales|money|income|earn|turnover|\bspend|\bhow much\b.*\b(sell|sold|make|made)\b", q) and "revenue" in metrics:
        measure, alias = metrics["revenue"], "revenue"
        if re.search(r"\bmedian\b", q):
            measure, alias = "MEDIAN" + metrics["revenue"][3:], "median_revenue"
        elif re.search(r"\b(average|avg|mean)\b", q):
            if any(re.search(rf"\b{k}\b", q) for k in TIME_GRAINS):
                notes.append("This shows total revenue for each period, not an average.")
            else:
                measure, alias = "AVG" + metrics["revenue"][3:], "avg_revenue"
    elif rate_col and re.search(r"rate|percent|share|proportion|likely|%", q):
        measure, alias = metrics[f"{rate_col}_rate"], f"{rate_col}_rate"
    elif mentioned_num:
        col = mentioned_num[0]
        if re.search(r"average|avg|mean|typical", q):
            measure, alias = f"AVG({col})", f"avg_{col}"
        elif re.search(r"\bmedian\b", q):
            measure, alias = f"MEDIAN({col})", f"median_{col}"
        elif re.search(r"\b(max|maximum|largest|biggest|highest|most expensive)\b", q) and not names_group:
            measure, alias = f"MAX({col})", f"max_{col}"
        elif re.search(r"\b(lowest|cheapest)\b", q) and not names_group:
            measure, alias = f"MIN({col})", f"min_{col}"
        elif re.search(r"\bmin\b|minimum|smallest", q):
            measure, alias = f"MIN({col})", f"min_{col}"
        elif (_NOT_ADDITIVE.search(col.lower()) or two_sides) and not re.search(r"\b(total|sum)\b", q):
            measure, alias = f"AVG({col})", f"avg_{col}"
        else:
            measure, alias = f"SUM({col})", f"total_{col}"
    elif quantity and re.search(r"\bunits\b|\bitems? sold\b", q):
        measure, alias = f"SUM({quantity})", "units_sold"
    elif "order_count" in metrics and re.search(r"\b(?:how many|number of|count of|total)\s+(?:\w+\s+){0,2}?(?:orders|transactions|purchases)\b", q):
        measure, alias = metrics["order_count"], "orders"  # "number of orders placed by customers" counts orders
    elif re.search(r"customers?|buyers?|clients?", q) and re.search(r"how many|number|count|unique|(?:percent\w*|share|proportion|fraction|%) of (?:(?:the|our|all) )*(?:customers|buyers|clients)", q) \
            and "customer_count" in metrics:
        measure, alias = metrics["customer_count"], "customers"
    elif "customer_count" in metrics and re.match(rf"\W*(?:(?:show|me|the|our|all|total|daily|weekly|monthly|yearly{known_values})\s+)*(?:customers|buyers|clients)\s+(?:by|per|in|for|from|each|during|with)\b", asked):
        measure, alias = metrics["customer_count"], "customers"  # "customers by region"
    elif re.search(r"orders?|transactions?|purchases?", q) and "order_count" in metrics:
        measure, alias = metrics["order_count"], "orders"
    elif rate_col:
        measure, alias = metrics[f"{rate_col}_rate"], f"{rate_col}_rate"
    elif quantity and "order" in roles and re.search(r"\b(?:sells?|sold|selling)\b", q):
        measure, alias = f"SUM({quantity})", "units_sold"  # "which category sells the most"
    elif "revenue" in metrics and "order" in roles and names_group and re.search(r"\b(best|worst|highest|lowest)\b", q):
        measure, alias = metrics["revenue"], "revenue"  # "our best month" is about sales, not about the number of rows
    if re.search(r"\brate\b", q) and not alias.endswith("_rate") and "rate" not in alias:
        notes.append("I could not tell which rate you mean, so this is not a rate. Try naming a yes/no column.")
    small = alias.endswith("_rate") or any(  # two decimals would hide the differences between shares
        c["name"] in alias and c.get("max") is not None and abs(c["max"]) <= 1 for c in cols if c["semantic_type"] == "numeric")
    raw_measure = measure
    measure = f"ROUND({measure}, {4 if small else 2})" if alias != "row_count" else measure

    # ---- grouping: time grain or categorical dimension
    timeless = q
    for v in (str(v["value"]).lower() for c in cols for v in c.get("top_values") or []):
        if " " in v:  # the contract "Two year" does not ask for years
            timeless = timeless.replace(v, " ")
    grain = next((g for k, g in TIME_GRAINS.items() if re.search(rf"\b{k}\b", timeless)), None)
    # The flag whose rate is measured is not also a dimension; any other mentioned flag is
    # ("Average tenure by churn" groups by churn).
    rate_measured = rate_col is not None and alias == f"{rate_col}_rate"
    filtered = {w.split("CAST(")[1].split(" ")[0] for w in flag_where if "CAST(" in w and not re.search(r"\b(?:than|versus|vs|compared?)\b", q)}  # "how many left" keeps only those rows
    group_dims = sorted((d for d in dims if _mentions(q, toks, d) and not (rate_measured and d == rate_col) and d not in filtered),
                        key=lambda d: _position(q, d))
    # "by region and category": a column known by its last word, product_category
    for m in re.finditer(r"\b(by|per|each|and)\s+([a-z]+)", q):
        same = [d for d in dims if _stem(d.lower().split("_")[-1]) == _stem(m[2])]
        if len(same) == 1 and same[0] not in group_dims and not (rate_measured and same[0] == rate_col) \
                and (m[1] != "and" or re.search(r"\b(?:by|per|each)\b", q[:m.start()])):
            group_dims = sorted([*group_dims, same[0]], key=lambda d: q.rfind(_stem(d.lower().split("_")[-1])))
    if not split_by and len(group_dims) == 1 and (m := re.search(r"\band ([a-z]+)\b", q)) and re.search(r"\b(?:by|per|each)\b", q[:m.start()]) \
            and (thing := _entity_column(f"by {m[1]}", cols)) and thing[0] not in group_dims:
        group_dims.append(thing[0])  # "by department and student"
    group_dims += [split_by] if split_by else []
    if grain and not dates and not any({grain, f"{grain}ly", f"{grain}s"} & set(c["name"].lower().split("_")) for c in cols):
        notes.append(f"This data has no date column, so nothing could be split by {grain}.")
    if by_weekday or versus or single_order or per_order and not re.search(r"\b(?:by|each|every)\b", q):
        grain = None if not re.search(r"\bby\b", q) else grain
    if split_by:
        grain = grain if re.search(r"\b(?:by|per|each|every)\s+(?:day|week|month|quarter|year)\b|\b(?:daily|weekly|monthly|yearly)\b", q) else None
    if not grain and not many_periods and dates and (bare := next((w for w in date_where if re.search(r"\b(?:MONTH|QUARTER)\(", w)), "")) and not any("DATE '" in w for w in date_where):
        span = next(c for c in cols if c["name"] == dates[0])
        if span.get("min") and str(span["min"])[:4] != str(span["max"])[:4]:
            notes.append(f"You named no year, so this adds up that {'quarter' if 'QUARTER' in bare else 'time of year'} in every year of the data ({str(span['min'])[:4]} to {str(span['max'])[:4]}).")
    if many_periods and not grain and not versus and ISO.search(asked):
        grain = "day"  # "on 5 march 2024 and 7 march 2024"
    if many_periods and not grain and not versus:
        parts = [m[2] for m in _PERIOD.finditer(asked)]  # "compare 2023 and 2024", "q1 2024 vs q2 2024", "march and april 2024"
        grain = "year" if None in parts else "quarter" if parts and all(re.fullmatch(r"q[1-4]", p) for p in parts) else "month"
    if not group_dims and not (grain and dates) and not (by_weekday or day_type or versus or single_order or per_order or each_customer):
        entity = _entity_column(q, cols)
        if entity and entity[0] != rate_col:
            group_dims = [entity[0]]
            if entity[1] not in {_stem(w) for w in entity[0].lower().split("_")}:  # "category" is plainly product_category
                notes.append(f"There is no separate \"{entity[1]}\" column, so results are grouped by "
                             f"{entity[0].replace('_', ' ')}.")
    select, group_by, order = [], [], f"{alias} DESC"
    ranking = bool(re.search(r"which|highest|most|best|peak|top|lowest|least|worst", q))
    if grain and dates:
        select.append(f"date_trunc('{grain}', {dates[0]}) AS {grain}")
        group_by.append("1")
        order = f"{alias} DESC" if ranking else f"{grain} ASC"
    if by_weekday:
        select.append(f"dayname({dates[0]}) AS weekday")
        group_by.append("1")
    if day_type:
        select.append(f"CASE WHEN dayofweek({dates[0]}) IN (0, 6) THEN 'Weekend' ELSE 'Weekday' END AS day_type")
        group_by.append(str(len(select)))
    for d in group_dims[:2]:
        select.append(d)
        group_by.append(d)
    if split_by and group_dims == [split_by]:
        order = f"{split_by} ASC"
    if re.search(r"lowest|least|bottom|worst|smallest|fewest", q):
        order = f"{alias} ASC"
    select.append(f"{measure} AS {alias}")

    value_where = value_conditions(q, cols, {rate_col} if rate_measured else set(), question)
    if re.search(r"\b(than|versus|vs|compared?|difference)\b|\bor\b.*\b(more|less|most|least|higher|lower|better|worse)\b|\b(more|less|higher|lower|better|worse)\b.*\bor\b", q) and not group_dims:
        pair = next((w for w in value_where if " IN (" in w and " NOT " not in w), None)
        if pair:  # "higher on Fiber than on DSL": show both sides
            group_dims = [pair.split(" ")[0]]
            select.insert(0, group_dims[0])
            group_by.append(group_dims[0])
        if pair and special.MORE_BY.search(asked) and len(sides := special.two_values(q, pair)) == 2:
            versus = sides
            value_where.remove(pair)
    if versus and not alias.endswith("_rate") and raw_measure.count("(") and re.match(r"(SUM|AVG|COUNT|MIN|MAX)\(", raw_measure):
        a, b = (f"{raw_measure} FILTER (WHERE {cond})" for _, cond in versus)
        where = value_where + flag_where + num_where + ([] if "DATE" in versus[0][1] else date_where)
        split = [d for d in group_dims[:2] if not any(cond.startswith(f"{d} ") for _, cond in versus)]
        where += [f"{d} IS NOT NULL" for d in split]
        labels = "".join(f"{d}, " for d in split)
        return {"sql": f"SELECT {labels}ROUND({a}, 2) AS {alias}_{versus[0][0]}, ROUND({b}, 2) AS {alias}_{versus[1][0]}, "
                       f"ROUND({a} - {b}, 2) AS difference\nFROM {table}" + (f"\nWHERE {' AND '.join(where)}" if where else "")
                       + (f"\nGROUP BY {', '.join(split)}\nORDER BY difference DESC\nLIMIT 1000" if split else ""),
                "explanation": f"Computes {alias.replace('_', ' ')}{' by ' + ' and '.join(split) if split else ''} for both, and the first minus the second.", "generator": "rule-based", "notes": notes}
    if each_customer:
        where = value_where + flag_where + num_where + date_where
        inner = f"SELECT {roles['customer']}\nFROM {table}" + (f"\nWHERE {' AND '.join(where)}" if where else "") \
            + f"\nGROUP BY {roles['customer']}\nHAVING {each_customer}"
        if counting:
            sql = f"SELECT COUNT(*) AS customers FROM (\n{inner}\n) AS matching"
        else:
            sql = inner.replace(f"SELECT {roles['customer']}\n", f"SELECT {roles['customer']}, ROUND({each_customer.rsplit(' ', 2)[0]}, 2) AS total\n", 1) \
                + "\nORDER BY total DESC\nLIMIT 50"
        return {"sql": sql, "explanation": f"{'Counts' if counting else 'Lists'} customers where {each_customer}"
                                           + (f" and {' and '.join(where)}" if where else "") + ".", "generator": "rule-based", "notes": notes}
    share_of = flag_where + num_where
    if asks_share and share_of and not value_where and not group_by and alias in {"row_count", "customers", "orders"}:
        # "What percentage of customers never opened a ticket": the condition is what is measured
        condition = " AND ".join(share_of)
        sql = (f"SELECT ROUND(100.0 * COUNT(*) FILTER (WHERE {condition}) / COUNT(*), 1) AS percent_of_rows\nFROM {table}"
               + (f"\nWHERE {' AND '.join(date_where)}" if date_where else ""))
        return {"sql": sql, "explanation": f"Computes the percentage of rows where {condition}.", "generator": "rule-based", "notes": notes}
    where = value_where + flag_where + num_where + date_where + [f"{d} IS NOT NULL" for d in group_dims[:2]]
    m = limit_match
    limit = (int(m.group(1)) if m.group(1).isdigit() else WORD_NUM[m.group(1)]) if m else 50
    if alias == "row_count" and re.search(r"\bhow much\b|\b(average|avg|mean|median|percent\w*)\b", q) and not SHARE.search(q):
        notes.append("I could not tell which column to calculate, so this only counts rows.")
    elif alias == "row_count" and not group_by and len(where) == 0 \
            and not re.search(r"how many|number|count|rows|records|total|size", q):
        notes.append("I could not match this question to the columns in your data, so this is only the row count. "
                     "Try naming a column, for example \"" + _example(numeric, dims) + "\".")

    if alias == "row_count" and group_by and "order" in roles and (m := re.match(r"\W*(?:show (?:me )?)?(?:the )?(\w+)\s+(?:by|per)\b", asked)) \
            and not re.match(r"(rows?|records?|entries|count|sales|data)$", m[1]):
        notes.append(f"I could not tell what to calculate for \"{m[1]}\", so this counts rows.")

    if SHARE.search(q) and not rate_measured and value_where and (grain and dates or len(value_where) > 1 or any(not value_where[0].startswith(f"{d} ") for d in group_dims[:2])) and re.match(r"(SUM|COUNT)\(", raw_measure):
        if part := _part_of(q, value_where, cols):
            split = [d for d in group_dims[:2] if not part.startswith(f"{d} ")]
            keep = [w for w in value_where if w != part] + flag_where + num_where + date_where + [f"{part.split(' ')[0]} IS NOT NULL"] + [f"{d} IS NOT NULL" for d in split]
            part_name = re.sub(r"\W+", "_", "_".join(re.findall(r"'([^']*)'", part)).lower()).strip("_") or "part"
            labels = ([f"date_trunc('{grain}', {dates[0]}) AS {grain}"] if grain and dates else []) + split
            if missing := next((c.get("missing") for c in cols if c["name"] == part.split(" ")[0]), 0):
                notes.append(f"{missing:,} rows with no {part.split(' ')[0].replace('_', ' ')} are left out of the total.")
            sql = f"SELECT {', '.join([*labels, f'ROUND(100.0 * {raw_measure} FILTER (WHERE {part}) / {raw_measure}, 1) AS percent_{part_name}'])}\nFROM {table}\nWHERE {' AND '.join(keep)}"
            if labels:
                sql += f"\nGROUP BY {', '.join(str(i + 1) for i in range(len(labels)))}\nORDER BY {'1' if grain and dates else f'percent_{part_name} DESC'}\nLIMIT 1000"
            return {"sql": sql, "generator": "rule-based", "notes": notes,
                    "explanation": f"Computes the percentage of {alias.replace('_', ' ')} where {part}" + (f", by {' and '.join([*([grain] if grain and dates else []), *split])}" if labels else "")
                                   + (f", among rows where {' and '.join(w for w in value_where if w != part)}" if len(value_where) > 1 else "") + "."}

    if SHARE.search(q) and not rate_measured and not grain and (alias == "row_count" or re.match(r"(SUM|COUNT)\(", raw_measure)):
        shared = _share_sql(table, measure, alias, group_dims, value_where, flag_where + num_where + date_where, dims)
        if shared:
            split = next((c for c in cols if re.search(rf"GROUP BY {re.escape(c['name'])}\b", shared)), {})
            if split.get("missing"):
                notes.append(f"{split['missing']:,} rows with no {split['name'].replace('_', ' ')} are left out of the total.")
            return {"sql": shared, "explanation": f"Computes the share of total {alias.replace('_', ' ')}.",
                    "generator": "rule-based", "notes": notes}

    if place and not group_by and (m := re.fullmatch(r"(MAX|MIN|AVG|SUM)\((\w+)\)", raw_measure)) and m[2] in numeric:
        low = m[1] == "MIN" or re.search(r"lowest|least|smallest|worst", q)  # "second highest salary": the second different value
        sql = f"SELECT DISTINCT {m[2]}\nFROM {table}\nWHERE {' AND '.join([*where, f'{m[2]} IS NOT NULL'])}\nORDER BY {m[2]} {'ASC' if low else 'DESC'}\nLIMIT 1 OFFSET {place - 1}"
        return {"sql": sql, "generator": "rule-based", "notes": notes,
                "explanation": f"Finds number {place} from the {'lowest' if low else 'highest'} {m[2].replace('_', ' ')} (equal values count once)" + (f", where {' and '.join(where)}" if where else "") + "."}
    if place and not group_by:
        notes.append("I could not work out what to rank, so the place you asked for was not applied.")

    sql = f"SELECT {', '.join(select)}\nFROM {table}"
    if where:
        sql += "\nWHERE " + " AND ".join(where)
    if group_by:
        sql += f"\nGROUP BY {', '.join(group_by)}"
        if having:
            sql += "\nHAVING " + " AND ".join(h.format(measure=measure) for h in having)
        if place:
            sql += f"\nQUALIFY DENSE_RANK() OVER (ORDER BY {measure} {order.rsplit(' ', 1)[1]}) = {place}"
        sql += f"\nORDER BY {order}"
    elif having:
        notes.append("The condition on the total was not applied because the question does not name a group.")
    if grain and dates and order.startswith(f"{grain} ") and not limit_match:
        limit = 1000  # a series in date order is shown whole: 50 rows would be the first weeks of two years
        span = next((c for c in cols if c["name"] == dates[0]), {})
        if grain == "day" and not date_where and span.get("min") and (date.fromisoformat(span["max"][:10]) - date.fromisoformat(span["min"][:10])).days >= limit:
            notes.append(f"Only the first {limit:,} rows are shown. Name a year to see the rest.")
    sql += f"\nLIMIT {limit}"
    expl = f"Computes {alias.replace('_', ' ')}" + (f" by {', '.join(group_dims)}" if group_dims else "") \
        + (f" per {grain}" if grain and dates else "") + (f" where {' and '.join(where)}" if where else "") \
        + (f", and keeps only place {place} (equal values share a place)" if place and group_by else "") + "."
    if "revenue" in alias and (parts := re.fullmatch(r"\w+\((.*[*].*)\)", raw_measure)):
        expl += f" Revenue is {parts[1].replace('*', '×')}."
    if day_type:
        expl = expl[:-1] + ", for weekends and weekdays." + (" A week has 5 weekdays and 2 weekend days, so a total is not a fair comparison." if re.match(r"(SUM|COUNT)\(", raw_measure) else "")
    return {"sql": sql, "explanation": expl, "generator": "rule-based", "notes": notes}


def generate_sql(question: str, table: str, profile: dict, context: dict,
                 previous_sql: str | None = None, errors: list[str] | None = None,
                 force_rules: bool = False) -> dict:
    if not force_rules and llm.is_available():
        try:
            return llm_sql(question, table, profile, context, previous_sql, errors)
        except llm.LLMUnavailable:
            pass
    return rule_based_sql(question, table, profile)
