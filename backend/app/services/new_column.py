"""A calculated column from plain words: "profit = unit price * quantity - 10", "month from order date", "split age into 4 groups"."""
from __future__ import annotations

import re

import duckdb
import pandas as pd
import sqlglot
from sqlglot import exp

from app.sql.validator import validate_sql

_ASK = re.compile(r"^(?:please |can you |now |also )*(?:add|create|make|calculate|compute|insert|build|derive)\s+(?:me\s+)?(?:an?\s+|the\s+)?(?:new\s+|calculated\s+|extra\s+)*(?:column|field|feature|variable)\b\s*"
                  r"(?:called\s+|named\s+|for\s+|of\s+)?(?P<name>.*?)(?:\s*(?:=|:|\bas\b|\bwhich is\b|\bthat is\b|\bequal to\b|\bequals\b|\busing\b)\s*(?P<formula>.+))?$", re.I)
_BARE = re.compile(r"^(?:let\s+|set\s+)?(?P<name>[a-z][\w ]{0,30}?)\s*=\s*(?P<formula>.+)$", re.I)
_PARTS = {"year": "YEAR({})", "quarter": "QUARTER({})", "month": "MONTH({})", "day": "DAY({})", "hour": "HOUR({})", "weekday": "DAYNAME({})", "day of week": "DAYNAME({})", "month name": "MONTHNAME({})"}
_PART = re.compile(rf"^(?:please )?(?:add|create|make|extract|get)\s+(?:an?\s+|the\s+)?(?:new\s+)?(?:column\s+(?:for\s+|with\s+)?(?:the\s+)?)?(?P<part>{'|'.join(sorted(_PARTS, key=len, reverse=True))})(?P<col>\s+column)?(?:\s+(?:from|of|using|out of)\s+(?:the\s+)?(?P<of>.+))?$", re.I)
_NUM = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "ten": 10}
_BINS = re.compile(rf"^(?:please )?(?:split|group|bin|bucket|cut|divide|band)\s+(?:the\s+)?(?P<col>.+?)\s+(?:into|in)\s+(?P<n>\d+|{'|'.join(_NUM)})\s+(?:equal\s+)?(?:groups?|bins?|buckets?|bands?|parts?|ranges?|categories)$", re.I)
_CUTS = re.compile(r"^(?:please )?(?:split|group|bin|bucket|cut|divide|band)\s+(?:the\s+)?(?P<col>.+?)\s+at\s+(?P<at>[\d., and]+)$", re.I)
_SAID = [(r"\bmultiplied by\b|\btimes\b|×", "*"), (r"\bdivided by\b|\bover\b|÷", "/"), (r"\bplus\b", "+"), (r"\bminus\b|\bless\b|−", "-")]


def _find(words: str, cols: list[dict], kinds: set[str]) -> str | None:
    want = re.sub(r"[\s_]+", " ", words.lower()).strip()
    names = {c["name"].lower().replace("_", " "): c["name"] for c in cols if c["semantic_type"] in kinds}
    return names.get(want) or next((n for k, n in names.items() if want and k.split()[-1] == want), None)


def _formula(text: str, cols: list[dict]) -> str:
    """Words to SQL. Columns said with spaces become quoted names."""
    out = text.strip(" ?.")
    for pattern, sign in _SAID:
        out = re.sub(pattern, f" {sign} ", out, flags=re.I)
    held: list[str] = []
    for c in sorted((c["name"] for c in cols), key=len, reverse=True):
        def hold(_, c=c):
            held.append(c)
            return f"\x00{len(held) - 1}\x00"
        out = re.sub(rf"(?<![\w\x00]){re.escape(c).replace('_', '[ _]')}(?![\w\x00])", hold, out, flags=re.I)
    out = re.sub(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s*of\b", lambda m: f"{float(m[1]) / 100:g} *", out, flags=re.I)
    out = re.sub(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)", lambda m: f"{float(m[1]) / 100:g}", out, flags=re.I)
    return re.sub(r"\x00(\d+)\x00", lambda m: '"' + held[int(m[1])] + '"', out).strip()


def checked(expression: str, columns: list[str]) -> str:
    """One value per row from this table's own columns, or ValueError."""
    sql = f"SELECT ({expression}) AS v FROM t"
    result = validate_sql(sql, {"t": columns})
    if not result.ok:
        raise ValueError(" ".join(result.errors))
    tree = sqlglot.parse_one(sql, read="duckdb")
    if not isinstance(tree, exp.Select) or len(tree.expressions) != 1 or list(tree.find_all(exp.AggFunc, exp.Window, exp.Subquery)) or len(list(tree.find_all(exp.Select))) > 1 \
            or any(tree.args.get(k) for k in ("where", "group", "order", "limit", "joins")):
        raise ValueError("The formula must give one value per row, from the columns of this table.")
    for d in list(tree.find_all(exp.Div)):  # dividing by zero leaves the cell empty
        d.set("expression", exp.Nullif(this=d.expression.copy(), expression=exp.Literal.number(0)))
    value = tree.expressions[0].this
    return (value.this if isinstance(value, exp.Paren) else value).sql(dialect="duckdb")


def add(df: pd.DataFrame, name: str, expression: str) -> pd.DataFrame:
    value = checked(expression, list(df.columns))
    con = duckdb.connect(config={"enable_external_access": False})
    try:
        con.register("t", df)
        new = con.execute(f"SELECT {value} AS v FROM t").df()["v"]
    except duckdb.Error as exc:
        raise ValueError(f"That formula does not work on this data: {str(exc).splitlines()[0]}") from exc
    finally:
        con.close()
    new.index = df.index
    return df.assign(**{name: new})


def _bands(col: str, edges: list[float]) -> str:
    def n(v):
        return f"{v:g}"
    whens = [f"WHEN \"{col}\" < {n(edges[0])} THEN 'below {n(edges[0])}'"]
    whens += [f"WHEN \"{col}\" < {n(b)} THEN '{n(a)} to below {n(b)}'" for a, b in zip(edges, edges[1:])]
    return f"CASE WHEN \"{col}\" IS NULL THEN NULL {' '.join(whens)} ELSE '{n(edges[-1])} or more' END"


def parse(text: str, cols: list[dict], df: pd.DataFrame | None = None) -> tuple[str, str, str] | str | None:
    """(column name, SQL expression, what it is in words), a sentence on what is missing, or None when this is not such a request."""
    text = re.sub(r"\s+", " ", text).strip(" ?.!")
    numbers = [c["name"] for c in cols if c["semantic_type"] == "numeric"]
    taken = {c["name"].lower() for c in cols}
    if m := _BINS.match(text) or _CUTS.match(text):
        col = _find(m["col"], cols, {"numeric"})
        if not col or df is None:
            return None
        if "at" in m.groupdict():
            edges = sorted({float(x) for x in re.findall(r"\d+(?:\.\d+)?", m["at"].replace(",", " "))})
        else:
            n = int(m["n"]) if m["n"].isdigit() else _NUM[m["n"].lower()]
            if not 2 <= n <= 20:
                return "I can make 2 to 20 groups."
            cuts = pd.to_numeric(df[col], errors="coerce").quantile([i / n for i in range(1, n)])
            edges = sorted({float(f"{v:.4g}") for v in cuts})
        if not edges:
            return f"I could not find values to split {col} at."
        few = "" if "at" in m.groupdict() or len(edges) == n - 1 else f" Many rows share the same value, so there are {len(edges) + 1} groups, not {n}."
        return f"{col}_group", _bands(col, edges), f"{col.replace('_', ' ')} in {len(edges) + 1} groups.{few}"
    if (m := _PART.match(text)) and (m["col"] or m["of"] or "column" in text.lower()):
        dates = [c["name"] for c in cols if c["semantic_type"] == "datetime"]
        col = _find(m["of"], cols, {"datetime"}) if m["of"] else dates[0] if dates else None
        if not col:
            return "This data has no date column to take that from." if not dates else f"Which date column? I see {', '.join(dates)}."
        part = m["part"].lower()
        name = part.replace(" ", "_")
        name = name if name not in taken else f"{col}_{name}"
        return name, _PARTS[part].format(f'"{col}"'), f"the {part} of {col.replace('_', ' ')}"
    m = _ASK.match(text)
    if m is None:
        m = _BARE.match(text)
        if not m or re.match(r"(?:show|list|how|what|which|where|count|find|give)\b", text, re.I) or not re.search(r"[*/+()%-]|\b(?:times|plus|minus|divided|percent)\b", m["formula"]):
            return None
    name = re.sub(r"\W+", "_", (m["name"] or "").strip().lower()).strip("_")
    example = f"\"add a column {name or 'total'} = {numbers[0].replace('_', ' ')} * {numbers[1].replace('_', ' ') if len(numbers) > 1 else '2'}\"" if numbers else "\"add a column total = price * 2\""
    if not m["formula"]:
        return f"I need a formula for {'**' + name + '**' if name else 'the new column'}. For example {example}." + (f" The number columns are: {', '.join(numbers[:12])}." if numbers else "")
    if not name or name[0].isdigit() or len(name) > 40:
        return f"What should the new column be called? For example {example}."
    if name in taken:
        return f"There is already a column called {name}. Choose another name for the new one."
    formula = _formula(m["formula"], cols)
    unknown = [w for w in re.findall(r"(?<![\w\"'])[a-z_][\w]*(?!\w*[\"'(])", re.sub(r"\"[^\"]*\"|'[^']*'", " ", formula), re.I) if not re.fullmatch(r"and|or|not|null|is|case|when|then|else|end|in|between|like|select|from", w, re.I)]
    if unknown and "(" + unknown[0] not in formula.replace(" ", "") or unknown and not re.search(r"\bselect\b", formula, re.I):
        return f"I did not find {', '.join(dict.fromkeys(unknown))} in this data. The columns are: {', '.join(c['name'] for c in cols[:20])}."
    try:
        checked(formula, [c["name"] for c in cols])
    except ValueError:
        return f"I could not understand that formula. Use columns, numbers and + - * / with brackets, for example {example}."
    return name, formula, formula.replace('"', "")
