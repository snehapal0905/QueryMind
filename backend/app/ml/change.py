"""Why did a number change? Splits the difference between two slices of a table into its parts.

A slice is a period ("2024-05" against "2024-06") or a value of a column ("Month-to-month" against
"Two year"). For every other column the change is divided over its values, so the parts add up to
the whole exactly:

    totals  (SUM, counts)   part = value in b - value in a
    averages and rates      part = rate effect + mix effect
                            rate effect = share_b * (avg_b - avg_a)            the group itself changed
                            mix effect  = (share_b - share_a) * (avg_a - all_a)  there is more or less of the group

Dividing by any column always gives *some* biggest part, also when that column has nothing to do
with it. So every column is compared with shuffled copies of itself. Only columns whose split is
clearly more uneven than chance count as an explanation; otherwise the answer is "spread evenly".
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.ml.statistics import _r
from app.rag.chunking import infer_metrics
from app.services import data_engine

MAX_VALUES = 30
CLEAR = 3.0  # standard deviations above shuffled labels


@dataclass(frozen=True)
class Measure:
    name: str
    expr: str                 # one row's contribution
    average: bool = False     # False: add rows up; True: average them
    distinct: str | None = None  # count each value of this column once

    @property
    def label(self) -> str:
        return self.name.replace("_", " ")


def measures(table: str, columns: list[dict]) -> dict[str, Measure]:
    """What can be explained: the inferred metrics, every numeric column, and the row count."""
    out: dict[str, Measure] = {}
    for m in infer_metrics(table, columns):
        if found := re.fullmatch(r"COUNT\(DISTINCT (\w+)\)", m["sql"]):
            out[m["name"]] = Measure(m["name"], "1", distinct=found[1])
        elif " / COUNT(" not in m["sql"] and (found := re.fullmatch(r"(SUM|AVG)\((.*)\)", m["sql"])):
            out[m["name"]] = Measure(m["name"], found[2], average=found[1] == "AVG")
    for c in columns:
        if c["semantic_type"] == "numeric":
            out.setdefault(f"average {c['name']}", Measure(f"average {c['name']}", c["name"], average=True))
            out.setdefault(f"total {c['name']}", Measure(f"total {c['name']}", c["name"]))
    out["rows"] = Measure("rows", "1")
    return out


def pick_measure(text: str, table: str, columns: list[dict]) -> Measure:
    options = measures(table, columns)
    norm = lambda t: re.sub(r"[_\s]+", " ", t.strip().lower())  # noqa: E731
    want = norm(text)
    by_name = {norm(k): v for k, v in options.items()}
    synonyms = {"sales": "revenue", "income": "revenue", "orders": "order count", "customers": "customer count",
                "units": "units sold", "count": "rows"}
    for name in (want, f"{want} rate", synonyms.get(want, want), f"average {want}"):
        if name in by_name:
            return by_name[name]
    raise ValueError(f"Cannot explain '{text}'. Choose one of: {', '.join(options)}.")


# ------------------------------------------------------------------ slices

def period(text: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """"2024", "2024-Q2", "2024-05", "2024-05-17" or "2024-05-01..2024-05-14" -> [start, end)."""
    t = text.strip()
    if ".." in t:
        a, b = (period(x) for x in t.split("..", 1))
        if b[1] <= a[0]:
            raise ValueError(f"'{text}' ends before it starts.")
        return a[0], b[1]
    if m := re.fullmatch(r"(\d{4})-?[Qq]([1-4])", t):
        start = pd.Timestamp(int(m[1]), 3 * int(m[2]) - 2, 1)
        return start, start + pd.DateOffset(months=3)
    for pattern, step in ((r"\d{4}", pd.DateOffset(years=1)), (r"\d{4}-\d{2}", pd.DateOffset(months=1)),
                          (r"\d{4}-\d{2}-\d{2}", pd.DateOffset(days=1))):
        if re.fullmatch(pattern, t):
            try:
                start = pd.Timestamp(t if len(t) > 4 else f"{t}-01-01")
            except ValueError as exc:
                raise ValueError(f"'{text}' is not a real date.") from exc
            return start, start + step
    raise ValueError(f"'{text}' is not a period. Use 2024, 2024-Q2, 2024-05, 2024-05-17 or 2024-05-01..2024-05-14.")


def previous(text: str) -> str:
    """The period just before, of the same kind."""
    start, end = period(text)
    if re.fullmatch(r"\d{4}", text):
        return str(start.year - 1)
    if re.fullmatch(r"\d{4}-\d{2}", text):
        return f"{start - pd.DateOffset(months=1):%Y-%m}"
    if "q" in text.lower():
        p = start - pd.DateOffset(months=3)
        return f"{p.year}-Q{p.quarter}"
    p, last = start - (end - start), start - pd.Timedelta(days=1)
    return f"{p:%Y-%m-%d}" if p == last else f"{p:%Y-%m-%d}..{last:%Y-%m-%d}"


def _latest_two(dates: pd.Series) -> tuple[str, str, list[str]]:
    """The last two complete months (or days for short data)."""
    first, last = dates.min(), dates.max()
    if (last - first).days < 70:
        day = last.normalize() - pd.Timedelta(days=6)
        b = f"{day:%Y-%m-%d}..{last:%Y-%m-%d}"
        return previous(b), b, []
    month, notes = last.to_period("M"), []
    if last.normalize() < month.end_time.normalize() - pd.Timedelta(days=1):
        notes.append(f"{month} is not complete (data ends {last:%Y-%m-%d}), so the last two complete months are compared.")
        month -= 1
    return str(month - 1), str(month), notes


# ------------------------------------------------------------------ the split

def _split(codes: np.ndarray, k: int, v: np.ndarray, in_b: np.ndarray, average: bool):
    """Per group: value in a, value in b, its part of the change, and the uneven share of that part."""
    cell = codes + k * in_b
    total = np.bincount(cell, weights=v, minlength=2 * k)
    n = np.bincount(cell, minlength=2 * k).astype(float)
    ta, tb, na, nb = total[:k], total[k:], n[:k], n[k:]
    if not average:
        part = tb - ta
        base = ta.sum()
        expected = part.sum() * (ta / base if base else na / max(na.sum(), 1))
        return ta, tb, na, nb, part, part - expected, None
    wa, wb = na / na.sum(), nb / nb.sum()
    all_a = ta.sum() / na.sum()
    # A group missing from one side has no average there. Using the other side's keeps the sum exact.
    ma = np.divide(ta, na, out=np.full(k, np.nan), where=na > 0)
    mb = np.divide(tb, nb, out=np.full(k, np.nan), where=nb > 0)
    ma, mb = np.where(np.isnan(ma), mb, ma), np.where(np.isnan(mb), ma, mb)
    ma, mb = np.nan_to_num(ma), np.nan_to_num(mb)
    rate, mix = wb * (mb - ma), (wb - wa) * (ma - all_a)
    part = rate + mix
    return ma, mb, na, nb, part, part - wb * part.sum(), (rate, mix)


def _groups(s: pd.Series) -> tuple[np.ndarray, list[str]] | None:
    """A column as at most MAX_VALUES labelled groups; numbers become quarters of the rows."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return None
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.nunique() > 8:
        cut = pd.qcut(s.astype(float), 4, duplicates="drop")
        if cut.cat.categories.size < 2:
            return None
        whole = bool((s.dropna() % 1 == 0).all())
        fmt = lambda x: f"{x:,.0f}" if whole or abs(x) >= 1000 else f"{x:,.4g}"  # noqa: E731
        lo, hi = float(s.min()), float(s.max())
        edges = [lo, *[float(i.right) for i in cut.cat.categories[:-1]], hi]
        names = [f"{fmt(a)} to {fmt(b)}" if i == 0 else f"over {fmt(a)} to {fmt(b)}" for i, (a, b) in enumerate(zip(edges, edges[1:]))]
        codes = cut.cat.codes.to_numpy().astype(int)
    else:
        text = s.astype(object).where(s.notna(), None).map(lambda v: None if v is None else str(v))
        top = text.value_counts().index[:MAX_VALUES]
        names = list(map(str, top))
        codes = pd.Categorical(text, categories=top).codes.astype(int)
        rest = (codes < 0) & text.notna().to_numpy()
        if rest.any():
            codes = np.where(rest, len(names), codes)
            names.append("(all others)")
    if (codes < 0).any():
        codes = np.where(codes < 0, len(names), codes)
        names.append("(missing)")
    return (codes, names) if len(names) > 1 else None


def load(path: Path, table: str, measure: Measure) -> pd.DataFrame:
    """The table plus __v, one row's contribution. The expression comes from `measures`, never from a person."""
    con = data_engine._connect({table: path})
    try:
        return con.execute(f'SELECT *, CAST(({measure.expr}) AS DOUBLE) AS __v FROM "{table}"').df()
    finally:
        con.close()


def explain(path: Path, table: str, columns: list[dict], measure: str, a: str | None = None, b: str | None = None,
            split_by: str | None = None, dimensions: list[str] | None = None) -> dict:
    m = pick_measure(measure, table, columns)
    types = {c["name"]: c["semantic_type"] for c in columns}
    for c in [split_by, *(dimensions or [])]:
        if c and c not in types:
            raise ValueError(f"Unknown column '{c}'. Columns: {', '.join(types)}.")
    df = load(path, table, m)
    df = df[df["__v"].notna()].reset_index(drop=True)
    notes: list[str] = []
    split_by = split_by or next((c for c, t in types.items() if t == "datetime"), None)
    if split_by is None:
        raise ValueError("There is no date column, so set split_by to a column and a and b to two of its values.")
    timed = types[split_by] == "datetime"
    if timed:
        dates = pd.to_datetime(df[split_by])
        if getattr(dates.dt, "tz", None) is not None:
            dates = dates.dt.tz_localize(None)
        if b is None and a is None:
            a, b, notes = _latest_two(dates)
        elif b is None:
            raise ValueError("Give both periods, or only b to compare it with the period before it.")
        a = a or previous(b)
        ra, rb = period(a), period(b)
        if ra[0] < rb[1] and rb[0] < ra[1]:
            raise ValueError(f"{a} and {b} overlap.")
        mask_a, mask_b = ((dates >= r[0]) & (dates < r[1]) for r in (ra, rb))
        for name, r in ((a, ra), (b, rb)):
            if r[1] - pd.Timedelta(days=2) > dates.max() or r[0] + pd.Timedelta(days=2) < dates.min():
                notes.append(f"The data does not cover all of {name}: it runs from {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}. "
                             "Part of the difference is simply missing days.")
    else:
        if a is None or b is None:
            raise ValueError(f"Give two values of {split_by} to compare as a and b.")
        text = df[split_by].astype(str).str.strip().str.lower()
        mask_a, mask_b = text == a.strip().lower(), text == b.strip().lower()
    for name, mask in ((a, mask_a), (b, mask_b)):
        if not mask.any():
            have = f"{dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}" if timed else ", ".join(map(str, df[split_by].value_counts().index[:12]))
            raise ValueError(f"No rows for {split_by} = {name}. The data has: {have}.")

    unusual = _usual_movement(df, dates, m, a, b) if timed else None
    d = df[mask_a | mask_b].copy()
    in_b = mask_b[mask_a | mask_b].to_numpy().astype(int)
    if m.distinct:
        keep = ~pd.DataFrame({"k": d[m.distinct].to_numpy(), "b": in_b}).duplicated().to_numpy()
        fixed = {c for c in d.columns if c in types and d.assign(__b=in_b).groupby(["__b", m.distinct])[c].nunique(dropna=False).max() == 1}
        d, in_b = d[keep], in_b[keep]
    v = d["__v"].to_numpy(dtype=float)
    va, vb = v[in_b == 0], v[in_b == 1]
    before, after = (va.mean(), vb.mean()) if m.average else (va.sum(), vb.sum())
    change = after - before

    used = set(re.findall(r"\w+", m.expr)) | {split_by, m.distinct}
    names = dimensions or [c for c, t in types.items() if c not in used and t in {"categorical", "boolean", "numeric"}]
    if m.distinct:
        left_out = [c for c in names if c not in fixed]
        names = [c for c in names if c in fixed]
        if left_out:
            notes.append(f"Not used: {', '.join(left_out)}. One {m.distinct} can have several values there, so its parts would not add up.")
    rng = np.random.default_rng(0)
    rounds = int(np.clip(2e7 / max(len(v), 1) / max(len(names), 1), 30, 200))
    found = []
    for c in names:
        g = _groups(d[c])
        if g is None:
            continue
        codes, labels = g
        k = len(labels)
        if m.average and len(np.unique(v)) == 2 and pd.Series(v).groupby(codes).nunique().max() == 1:
            continue  # the same yes/no answer under another name
        xa, xb, na, nb, part, uneven, effects = _split(codes, k, v, in_b, m.average)
        score = np.abs(uneven).sum() / 2
        null = np.array([np.abs(_split(rng.permutation(codes), k, v, in_b, m.average)[5]).sum() / 2 for _ in range(rounds)])
        strength = (score - null.mean()) / (null.std() or 1e-12)
        rows = [{"value": labels[i], a: _r(xa[i]), b: _r(xb[i]), "rows": [int(na[i]), int(nb[i])], "change": _r(part[i]),
                 "share_of_change_pct": _r(100 * part[i] / change, 1) if abs(change) > 1e-12 else None,
                 **({"from_the_group_changing": _r(effects[0][i]), "from_group_size": _r(effects[1][i])} if effects else {})}
                for i in np.argsort(-np.abs(part)) if na[i] or nb[i]]
        found.append({"column": c, "explains": bool(strength > CLEAR and score > null.mean() * 1.25), "strength": _r(strength, 1),
                      "beyond_even_pct": _r(100 * max(score - null.mean(), 0) / abs(change), 1) if abs(change) > 1e-12 else None,
                      "_score": score - null.mean(), "parts": rows[:8], **({"parts_not_shown": len(rows) - 8} if len(rows) > 8 else {})})
    found.sort(key=lambda f: (not f["explains"], -f["_score"]))
    for f in found:
        del f["_score"]
    out = {"measure": m.name, "compared_by": split_by, "a": a, "b": b, "value_a": _r(before), "value_b": _r(after),
           "change": _r(change), "change_pct": _r(100 * change / abs(before), 1) if before else None}
    if m.average:
        se = np.sqrt(va.var(ddof=1) / len(va) + vb.var(ddof=1) / len(vb)) if min(len(va), len(vb)) > 1 else 0
        out["beyond_chance"] = bool(abs(change) > 1.96 * se) if se else None
    elif m.expr != "1":
        # sum = rows x average, so the change divides into "more rows" and "bigger rows"
        count = (len(vb) - len(va)) * va.mean()
        out["volume_or_size"] = {"rows": [len(va), len(vb)], "average_per_row": [_r(va.mean()), _r(vb.mean())],
                                 "change_from_number_of_rows": _r(count), "change_from_average_per_row": _r(change - count)}
    if timed and not m.average:
        days = [(r[1] - r[0]).days for r in (ra, rb)]
        if days[0] != days[1]:
            pa, pb = before / days[0], after / days[1]
            out["per_day"] = {"days": days, a: _r(pa), b: _r(pb), "change_pct": _r(100 * (pb / pa - 1), 1) if pa else None}
    if unusual:
        out["usual_movement"] = unusual
    out["explained_by"] = [f for f in found if f["explains"]][:5]
    even = [f["column"] for f in found if not f["explains"]]
    if even:
        out["spread_evenly_over"] = even
    out["verdict"] = _verdict(out, m)
    out["notes"] = notes + ["This shows where the change happened, not what caused it."]
    return out


def _usual_movement(df: pd.DataFrame, dates: pd.Series, m: Measure, a: str, b: str) -> dict | None:
    """How much this measure normally moves between two neighbouring periods of this kind."""
    if m.distinct or a != previous(b):
        return None
    freq = "Y" if re.fullmatch(r"\d{4}", b) else "M" if re.fullmatch(r"\d{4}-\d{2}", b) else "Q" if "q" in b.lower() else None
    if freq is None:
        return None
    g = df["__v"].groupby(dates.dt.to_period(freq))
    s = (g.mean() if m.average else g.sum()).sort_index()
    now = pd.Period(period(b)[0], freq)
    s = s[s.index < now].iloc[1:]  # the first period may be incomplete
    moves = s.pct_change().replace([np.inf, -np.inf], np.nan).dropna().abs()
    if len(moves) < 6:
        return None
    return {"median_change_pct": _r(100 * moves.median(), 1), "largest_change_pct": _r(100 * moves.max(), 1), "periods": len(moves)}


def number(x: float | None, rate: bool = False) -> str:
    if x is None:
        return "–"
    if rate:
        return f"{100 * x:.1f}%"
    return f"{x:,.0f}" if abs(x) >= 1000 or float(x).is_integer() else f"{x:,.2f}"


def _verdict(r: dict, m: Measure) -> str:
    rate = m.name.endswith("_rate") and m.average
    show = lambda x: number(x, rate)  # noqa: E731
    a, b, change = r["a"], r["b"], r["change"]
    if not change:
        return f"{m.label.capitalize()} is the same in {a} and {b}: {show(r['value_a'])}."
    size = f"{abs(100 * change):.1f} percentage points" if rate else f"{show(abs(change))}" + (f" ({abs(r['change_pct'])}%)" if r["change_pct"] is not None else "")
    text = f"{m.label.capitalize()} is {'higher' if change > 0 else 'lower'} in {b} than in {a} by {size}: {show(r['value_a'])} → {show(r['value_b'])}."
    if r.get("beyond_chance") is False:
        text += " That is small enough to be chance."
    u = r.get("usual_movement")
    if u and r["change_pct"] is not None:
        if abs(r["change_pct"]) <= 1.5 * u["median_change_pct"]:
            text += f" That is a normal movement: the typical change is {u['median_change_pct']}%."
        elif abs(r["change_pct"]) > u["largest_change_pct"]:
            text += f" That is the largest move in the {u['periods']} changes before it (previous largest {u['largest_change_pct']}%)."
    pd_ = r.get("per_day")
    if pd_ and pd_["change_pct"] is not None:
        text += f" The periods have {pd_['days'][0]} and {pd_['days'][1]} days; per day the change is {pd_['change_pct']:+}%."
    vs = r.get("volume_or_size")
    if vs:
        rows, avg = vs["change_from_number_of_rows"], vs["change_from_average_per_row"]
        main = "the number of rows" if abs(rows) >= abs(avg) else "the average size per row"
        text += f" Most of it comes from {main} ({show(rows)} from the number of rows, {show(avg)} from the average size)."
    if r["explained_by"]:
        f = r["explained_by"][0]
        p = next((x for x in f["parts"] if (x["change"] > 0) == (change > 0)), f["parts"][0])
        text += f" The column that matters most is {f['column']}: {f['column']} = {p['value']} accounts for {p['share_of_change_pct']}% of the change"
        same = [x for x in f["parts"] if x is not p and (x["change"] > 0) != (change > 0)]
        text += f", while {same[0]['value']} pulled the other way." if same and abs(same[0]["change"]) > 0.1 * abs(change) else "."
    elif r.get("beyond_chance") is not False:
        text += " No column explains it: the change is spread evenly, as if everything moved together."
    return text


# ------------------------------------------------------------------ plain questions (no model)

MONTHS = {m: i for i, names in enumerate(("jan january", "feb february", "mar march", "apr april", "may", "jun june", "jul july",
                                          "aug august", "sep sept september", "oct october", "nov november", "dec december"), 1) for m in names.split()}
WHY = re.compile(r"\b(why|explain|what caused|what drove|reason)\b.*\b(fall|fell|falling|drop\w*|declin\w*|decreas\w*|down|lower|less|ris\w+|rose|"
                 r"grow\w*|grew|increas\w*|up|higher|more|chang\w*|differ\w*|jump\w*|spike\w*)\b", re.I)


def parse(question: str, table: str, columns: list[dict]) -> dict | None:
    """"Why did revenue fall in June 2024?" -> arguments for `explain`. None when it is not such a question."""
    from app.sql.conditions import iso_dates
    if not WHY.search(question):
        return None
    q = iso_dates(question).lower().replace("_", " ")
    options = measures(table, columns)
    hit = [(q.find(w), len(w), k) for k in options for w in {k.replace("_", " "), k.replace("_", " ").removesuffix(" rate"),
           k.replace("_", " ").removeprefix("average ")} if re.search(rf"\b{re.escape(w)}\b", q)]
    for w, k in (("sales", "revenue"), ("income", "revenue"), ("orders", "order_count"), ("customers", "customer_count"), ("units", "units_sold")):
        if k in options and re.search(rf"\b{w}\b", q):
            hit.append((q.find(w), len(w), k))
    if not hit:
        return None
    args = {"measure": min(hit, key=lambda h: (h[0], -h[1]))[2]}
    if any(c["semantic_type"] == "datetime" for c in columns):
        years = re.findall(r"\b((?:19|20)\d\d)\b", q)
        last = next(c["max"] for c in columns if c["semantic_type"] == "datetime")
        found = [(x.start(), x[0].upper()) for x in re.finditer(r"\b(?:19|20)\d\d-(?:\d\d(?:-\d\d)?|q[1-4])\b", q)]
        if not found:
            for x in re.finditer(r"\b(?:(" + "|".join(MONTHS) + r")|q([1-4]))\b(?:\s+((?:19|20)\d\d))?", q):
                if x[1] == "may" and not re.search(r"\b(in|from|to|since|and|during|between|of|vs)\s+$", q[:x.start()]):
                    continue
                year = x[3] or (years[-1] if years else last[:4])
                found.append((x.start(), f"{year}-{MONTHS[x[1]]:02d}" if x[1] else f"{year}-Q{x[2]}"))
        if not found:
            found = [(q.find(y), y) for y in dict.fromkeys(years)]
        periods = list(dict.fromkeys(p for _, p in sorted(found)))[:2]
        if periods:
            args["b"] = periods[-1]
            if len(periods) == 2:
                args["a"], args["b"] = sorted(periods) if re.search(r"\b(from|between)\b", q) else periods
            return args
    for c in columns:  # two values of one column: "why is churn higher for Fiber than DSL?"
        spots = sorted((x.start(), str(v["value"])) for v in c.get("top_values", [])
                       if len(str(v["value"])) > 1 and (x := re.search(rf"(?<![\w-]){re.escape(str(v['value']).lower().replace('_', ' '))}(?![\w-])", q)))
        if len(spots) >= 2:
            return args | {"split_by": c["name"], "b": spots[0][1], "a": spots[1][1]}
    return args if any(c["semantic_type"] == "datetime" for c in columns) else None
