"""Read files the way people keep them: titles above the header, "₹1,200", "85%", a total row at the end.

Only what has one possible meaning is changed, every change is noted for the person, and the original upload is kept.
"""
from __future__ import annotations

import csv
import io
import re
import warnings
from pathlib import Path

import pandas as pd

_BLANK_WORDS = {"-", "--", "---", "\u2013", "\u2014", "?"}
_BLANK_IN_NUMBERS = _BLANK_WORDS | {"na", "n.a.", "nil", "not available", "missing"}
_MONEY = r"(?:₹|\$|€|£|rs\.?|inr|usd|eur|gbp)"
_NUMBER = re.compile(rf"^(\()?\s*(-)?\s*({_MONEY})?\s*(-)?\s*((?:\d{{1,3}}(?:,\d{{2,3}})*,\d{{3}}|\d+)(?:\.\d+)?)\s*({_MONEY})?\s*(%)?\s*(?:/-)?\s*(\))?$", re.I)
_CODE = re.compile(r"(^|_)(id|code|pin|pincode|zip|phone|mobile|contact|roll|account|aadhaar|isbn)(_?no)?(_|$)", re.I)
_DAY_MONTH = re.compile(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{4}|\d{2})(?:\s+\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]m)?)?$", re.I)
_ISO = re.compile(r"^\d{4}-\d{1,2}-\d{1,2}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?Z?)?$")
_TOTAL = re.compile(r"^(?:grand |sub ?)?totals?:?$|^sum:?$", re.I)


def _is_text(s: pd.Series) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def title_rows(grid: list[list], notes: list[str]) -> int:
    """How many rows stand above the column names. A title fills one cell; the header fills most of them."""
    filled = [sum(c is not None and str(c).strip() not in {"", "nan"} for c in row) for row in grid]
    width = max(filled, default=0)
    if width < 2:
        return 0
    header = next((i for i, n in enumerate(filled) if n >= max(2, 0.6 * width)), 0)
    if header == 0 or any(n > 1 for n in filled[:header]) or header + 1 >= len(grid):
        return 0
    title = next((str(c).strip() for row in grid[:header] for c in row if c is not None and str(c).strip() not in {"", "nan"}), "")
    notes.append(f"Skipped {header} row{'s' * (header > 1)} above the column names" + (f' ("{title[:60]}").' if title else "."))
    return header


def _encoding(path: Path) -> str:
    with path.open("rb") as f:
        if f.read(2) in (b"\xff\xfe", b"\xfe\xff"):
            return "utf-16"
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with path.open(encoding=encoding, newline="") as f:
                while f.read(1 << 20):  # in pieces: a large file must not be in memory twice
                    pass
            return encoding
        except UnicodeDecodeError:
            continue
    return "latin-1"


def read_csv(path: Path, notes: list[str], sep: str | None = None) -> pd.DataFrame:
    """CSV in UTF-8, UTF-16 or Windows encoding, separated by comma, semicolon or tab."""
    encoding = _encoding(path)
    with path.open(encoding=encoding, newline="") as f:
        head = "".join(line for _, line in zip(range(25), f))
    if sep is None:
        lines = [x for x in head.splitlines() if x.strip()]
        sep = "," if any("," in x for x in lines[:1]) and not (lines and ";" in lines[0]) else next(
            (s for s in (";", "\t") if sum(s in x for x in lines) > len(lines) / 2), ",")
        if sep == ";" and lines[0].count(",") > lines[0].count(";"):
            sep = ","
    grid = list(csv.reader(io.StringIO(head), delimiter=sep))
    skip = title_rows(grid, notes)
    # Blank lines are skipped by pandas but not by skiprows, which counts lines of the file.
    df = pd.read_csv(path, sep=sep, encoding=encoding, skiprows=skip)
    df.attrs["semicolon"] = sep == ";"
    return df


def sheet_names(path: Path) -> list[str]:
    """Sheets that hold a table: at least a header, a row and two columns."""
    with pd.ExcelFile(path) as book:
        out = []
        for name in book.sheet_names:
            top = book.parse(name, header=None, nrows=25).dropna(how="all").dropna(how="all", axis=1)
            if len(top) >= 2 and len(top.columns) >= 2:
                out.append(name)
        return out


def read_excel(path: Path, notes: list[str], sheet: str | None = None) -> pd.DataFrame:
    with pd.ExcelFile(path) as book:
        chosen, sheet = sheet, sheet or book.sheet_names[0]
        if chosen is None and len(book.sheet_names) > 1:
            others = ", ".join(map(str, book.sheet_names[1:6]))
            notes.append(f'Read the first sheet, "{sheet}". Not read: {others}. Save a sheet as its own file to use it.')
        head = book.parse(sheet, header=None, nrows=25)
        skip = title_rows([[None if pd.isna(c) else c for c in row] for row in head.itertuples(index=False)], notes)
        return book.parse(sheet, skiprows=skip)


def _spread(parsed: pd.Series, text: pd.Series, every: pd.Series, s: pd.Series) -> pd.Series:
    """The result for each different value, put back on every row."""
    return every.map(dict(zip(text, parsed))).reindex(s.index)


def _numbers(s: pd.Series, semicolon: bool) -> tuple[pd.Series, str] | None:
    """The column as numbers and what was removed, only if every value can be read the same way."""
    every = s.dropna().astype(str)
    text = every.drop_duplicates()
    looks = lambda v: _NUMBER.match(v) or v.lower() in _BLANK_IN_NUMBERS or semicolon and re.fullmatch(r"-?[\d.,]+", v)  # noqa: E731
    if not all(map(looks, text.head(200))):
        return None  # words: no need to look at a million of them
    blank = text.str.lower().isin(_BLANK_IN_NUMBERS)
    text = text[~blank]
    if text.empty:
        return None
    if semicolon and text.str.fullmatch(r"-?(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?").all() and text.str.contains(",").any():
        if text[text.str.contains(",")].str.fullmatch(r"-?\d{1,3},\d{3}").all():
            return None  # 1,200 may be 1200 or 1.2
        plain = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
        return _spread(pd.to_numeric(plain), text, every, s), "decimal commas"
    parts = text.str.extract(_NUMBER)
    if parts[4].isna().any() or (text.str.match(r"0[\d,]")).any():
        return None
    money = parts[2].fillna(parts[5]).str.lower().str.rstrip(".").replace({"rs": "₹", "inr": "₹", "usd": "$", "eur": "€", "gbp": "£"})
    percent = parts[6].notna()
    if money.dropna().nunique() > 1 or percent.any() and not percent.all() or (parts[0].notna() != parts[7].notna()).any():
        return None
    value = pd.to_numeric(parts[4].str.replace(",", "", regex=False))
    minus = parts[0].notna() | parts[1].notna() | parts[3].notna()
    value = value.where(~minus, -value)
    seen = [w for w, on in ((f"the {money.dropna().iloc[0] if money.notna().any() else ''} sign", money.notna().any()), ("the % sign (85% is 85)", percent.any()),
                            ("thousands commas", text.str.contains(",").any()), ("marks for missing values", blank.any())) if on]
    return _spread(value, text, every, s), " and ".join(seen) or "text"


def _dates(s: pd.Series, name: str, notes: list[str]) -> pd.Series | None:
    every = s.dropna().astype(str)
    text = every.drop_duplicates()
    if text.empty:
        return None
    named = re.search(r"date|time|day|month", name, re.I) is not None
    if not named and not text.head(200).str.match(r"\d").all():
        return None
    slashed = text.str.extract(_DAY_MONTH)
    if slashed[0].notna().mean() > (0.9 if named else 0.999):
        first, second = pd.to_numeric(slashed[0]), pd.to_numeric(slashed[1])
        day_first = not (second > 12).any() or (first > 12).any()
        if (first > 12).any() and (second > 12).any():
            return None
        parsed = pd.to_datetime(text.where(slashed[0].notna()), errors="coerce", dayfirst=day_first, format="mixed")
        if not (first > 12).any() and not (second > 12).any():
            example = text.iloc[0].split()[0]
            notes.append(f"{name}: read day first, so {example} is {parsed.iloc[0]:%d %B %Y}. If your file puts the month first, these dates are wrong.")
    elif named or text.head(200).str.fullmatch(_ISO).all() and text.str.fullmatch(_ISO).all():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # "Sat", "Sun" in a column called day
            parsed = pd.to_datetime(text, errors="coerce")
    else:
        return None
    parsed = _spread(parsed, text, every, s.dropna())
    if parsed.notna().mean() <= 0.9:
        return None
    if lost := int(parsed.isna().sum()):
        notes.append(f"{name}: {lost:,} value{'s' * (lost > 1)} could not be read as a date and {'are' if lost > 1 else 'is'} empty now.")
    return parsed.reindex(s.index)


def dates_only(df: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    """For typed files and results saved by the app: their words, dashes and totals are meant as they are."""
    for c in df.columns:
        if _is_text(df[c]) and re.search(r"date|time|day|month", c, re.I) and (dates := _dates(df[c], c, notes)) is not None:
            df[c] = dates
    return df


def tidy(df: pd.DataFrame, notes: list[str], semicolon: bool = False) -> pd.DataFrame:
    """Expects safe column names. Returns the frame that is stored."""
    unnamed = [c for c in df.columns if re.fullmatch(r"Unnamed_\d+(_\d+)?|col_\d+", str(c)) and df[c].isna().all()]
    df = df.drop(columns=unnamed)
    before = len(df)
    df = df.dropna(how="all").reset_index(drop=True) if len(df.columns) else df
    if unnamed or before > len(df):
        what = [f"{len(unnamed)} empty column{'s' * (len(unnamed) > 1)}"] * bool(unnamed) + [f"{before - len(df)} empty row{'s' * (before - len(df) > 1)}"] * (before > len(df))
        notes.append(f"Left out {' and '.join(what)}.")
    for c in df.columns:
        if not _is_text(df[c]):
            continue
        # Work on each different value once: a column of a million rows often has ten of them.
        different = pd.Series(df[c].unique(), dtype=object)
        is_str = different.map(lambda v: isinstance(v, str))
        if is_str.any():
            texts = [v for v, on in zip(different, is_str) if on]
            new = {v: v.strip() for v in texts if v != v.strip()}
            marks = {v for v in texts if v.strip() in _BLANK_WORDS | {""}}
            if (new or marks) and len(marks) < len(texts):
                n = int(df[c].isin({v for v in marks if v.strip()}).sum())
                df[c] = df[c].astype(object).map(lambda v: None if v in marks else new.get(v, v) if isinstance(v, str) else v)
                if n:
                    notes.append(f"{c}: {n:,} value{'s' * (n > 1)} written as a dash or question mark {'are' if n > 1 else 'is'} read as missing.")
        if (dates := _dates(df[c], c, notes)) is not None:
            df[c] = dates
        elif is_str.any() and not _CODE.search(c) and (found := _numbers(df[c], semicolon)):
            df[c] = found[0]
            notes.append(f"{c}: read as numbers without {found[1]}.")
    return _without_total(df, notes)


def _without_total(df: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    """A last row that says Total and holds the sums of the rows above would count everything twice."""
    if len(df) < 3:
        return df
    last, above = df.iloc[-1], df.iloc[:-1]
    label = next((v for v in last if isinstance(v, str)), "")
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and pd.notna(last[c])]
    if _TOTAL.match(label.strip()) and any(abs(above[c].sum() - last[c]) <= 0.005 * max(1, abs(last[c])) and last[c] for c in numeric):
        notes.append(f'Left out the last row, "{label.strip()}": it holds the sums of the rows above and would count everything twice.')
        return above.reset_index(drop=True)
    return df
