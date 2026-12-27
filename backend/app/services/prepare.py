"""Prepare data by asking: "remove rows where quantity is above 50", "rename discount to rebate", "one hot encode region".

`parse` reads the words, `run` does the work on a DataFrame and returns it with a line for each change.
"""
from __future__ import annotations

import re

import duckdb
import numpy as np
import pandas as pd

from app.sql import subset
from app.sql.phrasing import not_understood

_ROWS = r"(?:rows?|records?|entries|lines|orders?|customers?|data|everything|all)"
_DROP = r"(?:remove|delete|drop|exclude|get rid of|filter out|discard)"
_COLUMNS = r"(?:columns?|fields?|variables?|features?)"
_FILLER = re.compile(r"\b(?:rows?|records?|entries|lines|data|dataset|table|the|all|any|only|just|and save(?: it)?(?: as)?.*|save|as a new.*|whose|where|which|that|with|have|has|having|is|are|was|were|from|for|to|in|of|a|an|it|me|please)\b|[?.!,]")
_FILL = re.compile(r"^(?:fill|replace|impute|set)\s+(?:in\s+)?(?:the\s+)?(?:missing|empty|null|blank|nan)\s*(?:values?|cells?)?\s*(?:in|of|for)?\s*(?:the\s+)?(?P<col>.+?)\s+(?:with|by|to|using|as)\s+(?:the\s+|its\s+)?(?P<value>.+)$", re.I)
_RENAME = re.compile(rf"^(?:rename|call)\s+(?:the\s+)?(?:{_COLUMNS}\s+)?(?P<old>.+?)(?:\s+{_COLUMNS})?\s+(?:to|as|into)\s+(?P<new>.+)$", re.I)
_ENCODE = re.compile(r"^(?:one[- ]hot[- ]?encode|(?:do |apply )?one[- ]hot(?: encoding)?(?: of| for| on| to)?|(?:create|make|get|add) (?:dummy|dummies)(?: variables?| columns?)?(?: for| from| of)?|dummy encode)\s+(?:the\s+)?(?P<cols>.+)$", re.I)
_SCALE = re.compile(r"^(?P<how>normali[sz]e|standardi[sz]e|scale|min[- ]max scale|(?:take |apply |add )?(?:the |a )?log(?:arithm)?(?: transform)?(?: of| to)?)\s+(?:the\s+)?(?P<cols>.+)$", re.I)
_OUTLIERS = re.compile(rf"^{_DROP}\s+(?:the\s+|all\s+)?outliers?(?:\s+(?:from|in|of|for)\s+(?:the\s+)?(?P<cols>.+))?$", re.I)
_MISSING = re.compile(rf"^{_DROP}\s+(?:the\s+|all\s+)?(?:{_ROWS}\s+)?(?:with|where|that have|having|containing)\s+(?:any\s+)?(?:missing|empty|null|blank)\s*(?:values?|cells?)?(?:\s*(?:in|of|for)?\s*(?:the\s+)?(?P<cols>.+))?$", re.I)


def certain(said: str) -> bool:
    """Plainly about changing the data, whatever was asked before. "Remove Pune" may also change the last question."""
    s = said.strip().lower()
    return bool(re.match(rf"(?:{_DROP}\b.*\b(?:rows?|records?|entries|lines|{_COLUMNS}|outliers?)\b|keep\b|rename\b|filter (?:the )?(?:data|rows|table|dataset)|fill\b.*\bwith\b)", s)
                or _FILL.match(s) or _ENCODE.match(s) or _SCALE.match(s))


def _named(text: str, cols: list[str]) -> tuple[list[str], str]:
    """Columns named in a list, and the first part that is not one."""
    names = {c.lower().replace("_", " "): c for c in cols}
    out, unknown = [], ""
    for part in re.split(r"\s*,\s*|\s+and\s+|\s*&\s*", re.sub(rf"\b(?:the|{_COLUMNS})\b", " ", text.lower().replace("_", " "))):
        part = re.sub(r"\s+", " ", part).strip()
        if part in names:
            out.append(names[part])
        elif part and not unknown:
            unknown = part
    return out, unknown


def _none(what: str, cols: list[str]) -> str:
    return f"I did not find a column called {what}. The columns are: {', '.join(cols[:20])}."


def parse(text: str, table: str, profile: dict) -> dict | str | None:
    """Arguments for `run`, a sentence on what is wrong, or None when it is not such a request."""
    said = re.sub(r"\s+", " ", text).strip(" ?.!")
    said = re.sub(r"^(?:please|can you|could you|now|then|also)\s+", "", said, flags=re.I)
    q = said.lower()
    cols = [c["name"] for c in profile["column_profiles"]]
    numeric = [c["name"] for c in profile["column_profiles"] if c["semantic_type"] == "numeric" or c["semantic_type"] == "identifier" and c.get("mean") is not None]
    if re.search(r"\b(?:dataset|file)\b", q) and re.match(_DROP, q) and " from " not in q:
        return None
    if m := _RENAME.match(said):
        old, unknown = _named(m["old"], cols)
        if len(old) != 1:
            return _none(unknown, cols)
        new = re.sub(r"\W+", "_", m["new"].strip().lower()).strip("_")
        if not new or new[0].isdigit():
            return "A column name must start with a letter."
        return f"There is already a column called {new}." if new in {c.lower() for c in cols} else {"rename": {old[0]: new}}
    if m := _FILL.match(said):
        found, unknown = _named(m["col"], cols)
        if not found:
            return None if m["col"].strip().lower() in {"values", "data", "it", "them"} else _none(unknown, cols)
        value = m["value"].strip(" '\"")
        kind = {"average": "mean", "most common value": "mode", "most common": "mode", "most frequent value": "mode", "zero": "0"}.get(value.lower().removesuffix(" value"), value)
        if len(found) == 1 and found[0] in numeric and kind.lower() not in {"mean", "median", "mode"} and not re.fullmatch(r"-?\d+(?:\.\d+)?", kind):
            return f"{found[0]} holds numbers, so I can fill it with a number, the mean, the median or the mode."
        return {"fill": {c: kind for c in found}}
    if m := _ENCODE.match(said):
        found, unknown = _named(m["cols"], cols)
        return {"one_hot": found} if found and not unknown else _none(unknown, cols)
    if m := _OUTLIERS.match(said):
        found, unknown = _named(m["cols"], cols) if m["cols"] else (numeric, "")
        return {"remove_outliers": found} if found and not unknown else _none(unknown, cols) if unknown else "This data has no number columns."
    if m := _SCALE.match(said):
        found, unknown = _named(m["cols"], cols)
        if not found:
            return None
        how = m["how"].lower()
        how = "log" if "log" in how else "standardize" if how.startswith("standard") else "normalize"
        return {"scale": {c: how for c in found}} if not unknown else _none(unknown, cols)
    if m := _MISSING.match(said):
        found, unknown = _named(m["cols"], cols) if m["cols"] else (["*"], "")
        return {"drop_missing": found} if found and not unknown else _none(unknown, cols)
    if m := re.match(rf"^{_DROP}\s+(?:the\s+)?(?:{_COLUMNS}\s+(?P<a>.+)|(?P<b>.+?)\s+{_COLUMNS})$", said, re.I):
        found, unknown = _named(m["a"] or m["b"], cols)
        return {"drop_columns": found} if found and not unknown else _none(unknown, cols)
    if m := re.match(rf"^(?:keep|select)\s+(?:only\s+)?(?:the\s+)?(?:{_COLUMNS}\s+(?P<a>.+)|(?P<b>.+?)\s+{_COLUMNS})$", said, re.I):
        found, unknown = _named(m["a"] or m["b"], cols)
        return {"keep_columns": found} if found and not unknown else _none(unknown, cols)
    away = re.match(rf"^{_DROP}\s+(?P<rest>.+)$", said, re.I)
    stay = re.match(r"^(?:keep\s+(?:only\s+|just\s+)?|filter\s+(?:the\s+)?(?:data|rows|table|dataset)?\s*(?:to|for|by|where)?\s*)(?P<rest>.+)$", said, re.I)
    if not (away or stay):
        return None
    rest = (away or stay)["rest"]
    where, notes = subset.only_rows(rest, table, profile)
    if not where or notes:
        if re.search(r"\b(?:rows?|records?|entries|where)\b", rest, re.I):
            unknown = not_understood(_FILLER.sub(" ", rest.lower()), profile)
            return (f"I did not find {', '.join(unknown[:3])} in this data. The columns are: {', '.join(cols[:20])}." if unknown
                    else f"Which rows? For example \"remove rows where {(numeric or cols)[0].replace('_', ' ')} is above 100\".")
        return None
    unknown = not_understood(_FILLER.sub(" ", rest.lower()), profile)
    if unknown:
        return f"I did not find {', '.join(unknown[:3])} in this data, so I changed nothing."
    return {"remove": where} if away else {"keep": where}


def _matching(df: pd.DataFrame, table: str, where: str) -> np.ndarray:
    condition = subset.checked(where, table, [str(c) for c in df.columns])
    con = duckdb.connect(config={"enable_external_access": False})
    try:
        con.register(table, df)
        return con.execute(f'SELECT COALESCE(({condition}), FALSE) AS v FROM "{table}"').fetchnumpy()["v"].astype(bool)
    except duckdb.Error as exc:
        raise ValueError(str(exc).splitlines()[0]) from exc
    finally:
        con.close()


def _need(df: pd.DataFrame, cols: list[str], numbers: bool = False) -> None:
    for c in cols:
        if c not in df.columns:
            raise ValueError(f"There is no column called {c}. The columns are: {', '.join(map(str, df.columns[:20]))}.")
        if numbers and not pd.api.types.is_numeric_dtype(df[c]):
            raise ValueError(f"{c} does not hold numbers.")


def run(df: pd.DataFrame, table: str, keep: str | None = None, remove: str | None = None, drop_missing: list[str] | None = None, remove_outliers: list[str] | None = None,
        drop_columns: list[str] | None = None, keep_columns: list[str] | None = None, rename: dict[str, str] | None = None, fill: dict[str, str] | None = None,
        scale: dict[str, str] | None = None, one_hot: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    out, log = df, []

    def rows(chosen, why: str) -> None:
        nonlocal out
        before = len(out)
        out = out[chosen]
        log.append(f"Removed {before - len(out):,} of {before:,} rows: {why}")
    if keep:
        rows(_matching(out, table, keep), f"kept only rows where {subset.words(keep)}")
    if remove:
        rows(~_matching(out, table, remove), f"those where {subset.words(remove)}")
    if drop_missing:
        cols = [str(c) for c in out.columns] if drop_missing == ["*"] else drop_missing
        _need(out, cols)
        rows(out[cols].notna().all(axis=1).to_numpy(), "a missing value in " + ("any column" if drop_missing == ["*"] else ", ".join(cols)))
    if remove_outliers:
        _need(out, remove_outliers, numbers=True)
        good = np.ones(len(out), dtype=bool)
        for c in remove_outliers:
            q1, q3 = out[c].quantile([0.25, 0.75])
            low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            good &= ~((out[c] < low) | (out[c] > high)).to_numpy()
            log.append(f"{c}: the limits are {low:,.4g} and {high:,.4g} (1.5 times the middle half beyond its ends)")
        rows(good, "outliers. Outliers can be real, so say in your report that you removed them")
    if not len(out):
        raise ValueError("No rows would be left, so I changed nothing.")
    for col, value in (fill or {}).items():
        _need(out, [col])
        s, number = out[col], pd.api.types.is_numeric_dtype(out[col])
        empty = int(s.isna().sum())
        how = str(value).lower()
        if how in {"mean", "median"}:
            _need(out, [col], numbers=True)
            new = float(s.mean() if how == "mean" else s.median())
        elif how == "mode":
            new = s.mode().iloc[0] if s.notna().any() else None
        elif number:
            try:
                new = float(value)
            except ValueError as exc:
                raise ValueError(f"{col} holds numbers, so it needs a number.") from exc
        else:
            new = str(value)
        if new is None or number and pd.isna(new):
            raise ValueError(f"{col} is empty, so there is no {how}.")
        if number and float(new) != int(new):
            s = s.astype(float)
        out = out.assign(**{col: s.fillna(int(new) if number and float(new) == int(new) else new)})
        log.append(f"{col}: filled {empty:,} missing values with {new if not isinstance(new, float) else format(new, ',.6g')}" + (f" (the {how})" if how in {"mean", "median", "mode"} else ""))
    for col, how in (scale or {}).items():
        _need(out, [col], numbers=True)
        s = out[col].astype(float)
        if how == "log":
            if (s <= 0).any():
                raise ValueError(f"{col} has values of 0 or below, which have no logarithm.")
            new, name, words = np.log(s), f"{col}_log", "the natural logarithm"
        elif not s.std():
            raise ValueError(f"Every value of {col} is the same, so it cannot be scaled.")
        elif how == "standardize":
            new, name, words = (s - s.mean()) / s.std(), f"{col}_standardized", f"(value - {s.mean():,.4g}) / {s.std():,.4g}, so the mean is 0 and the standard deviation 1"
        else:
            new, name, words = (s - s.min()) / (s.max() - s.min()), f"{col}_normalized", f"(value - {s.min():,.4g}) / {s.max() - s.min():,.4g}, so it runs from 0 to 1"
        out = out.assign(**{name: new})
        log.append(f"Added {name}: {words}")
    if scale and "log" not in scale.values():
        log.append("Before you train a model, scale with the training rows only. ML Lab does that by itself")
    for col in one_hot or []:
        _need(out, [col])
        values = sorted(out[col].dropna().unique(), key=str)
        if len(values) > 30:
            raise ValueError(f"{col} has {len(values)} different values. One column for each would be too many (at most 30).")
        names = [re.sub(r"\W+", "_", f"{col}_{v}").strip("_") for v in values]
        if len(set(names)) != len(names) or set(names) & set(out.columns):
            raise ValueError(f"The new columns for {col} would have the same names as others.")
        out = out.assign(**{n: (out[col] == v).fillna(False).astype(int) for n, v in zip(names, values)})
        log.append(f"Added {len(names)} columns with 1 or 0: {', '.join(names[:8])}" + (", …" if len(names) > 8 else ""))
    if keep_columns:
        _need(out, keep_columns)
        out = out[keep_columns]
        log.append(f"Kept only {', '.join(keep_columns)}")
    if drop_columns:
        _need(out, drop_columns)
        out = out.drop(columns=drop_columns)
        log.append(f"Dropped {', '.join(drop_columns)}")
        if not len(out.columns):
            raise ValueError("A dataset needs at least one column.")
    if rename:
        _need(out, list(rename))
        for old, new in rename.items():
            if new in out.columns:
                raise ValueError(f"There is already a column called {new}.")
        out = out.rename(columns=rename)
        log += [f"Renamed {a} to {b}" for a, b in rename.items()]
    if not log:
        raise ValueError("Say what to change.")
    return out.reset_index(drop=True), log
