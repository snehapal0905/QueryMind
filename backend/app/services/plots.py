"""The plots of a statistics course, with one or two sentences on what they show. Each returns (facts, chart)."""
from __future__ import annotations

import numpy as np
import pandas as pd

MAX_GROUPS = 10
MAX_POINTS = 600


def _n(v: float) -> str:
    return f"{float(v):,.4g}" if abs(v) < 1000 else f"{float(v):,.0f}"


def _plain(v: float) -> float:
    return round(float(v), 4)


def _numbers(df: pd.DataFrame, col: str) -> tuple[pd.Series, str]:
    s = pd.to_numeric(df[col], errors="coerce").astype(float)
    empty = int(s.isna().sum())
    s = s.dropna()
    if s.empty:
        raise ValueError(f"{col} has no numbers to plot.")
    return s, f" {empty:,} empty value{'s are' if empty > 1 else ' is'} left out." if empty else ""


def _step(raw: float) -> float:
    unit = 10 ** np.floor(np.log10(raw))
    return float(next(k * unit for k in (1, 2, 2.5, 5, 10) if k * unit >= raw * 0.999))


def histogram(df: pd.DataFrame, col: str) -> tuple[dict, dict]:
    s, left_out = _numbers(df, col)
    whole, span = bool((s % 1 == 0).all()), s.max() - s.min()
    if span == 0:
        raise ValueError(f"Every value of {col} is {_n(s.iloc[0])}, so there is no spread to plot.")
    if whole and span <= 30:
        values = s.astype(int).value_counts()
        data = [{"x": str(v), "y": int(values.get(v, 0))} for v in range(int(s.min()), int(s.max()) + 1)]
    else:
        width = 2 * (s.quantile(0.75) - s.quantile(0.25)) / len(s) ** (1 / 3)
        step = _step(float(np.clip(width or span / 20, span / 30, span / 8)))
        step = max(step, 1.0) if whole else step
        first = np.floor(s.min() / step + 1e-9) * step
        edges = first + step * np.arange(int(np.ceil((s.max() - first) / step - 1e-9)) + 1)  # a maximum on an edge belongs to the last bar
        edges[0], edges[-1] = min(edges[0], s.min()), max(edges[-1], s.max())
        counts, edges = np.histogram(s, bins=edges)
        data = [{"x": f"{_edge(a)} to {_edge(b)}", "y": int(n)} for a, b, n in zip(edges, edges[1:], counts)]
    q1, mid, q3, skew = s.quantile(0.25), s.median(), s.quantile(0.75), s.skew() if len(s) > 2 else 0.0
    shape = ("It has a long tail of high values, which pull the mean up, so the median describes a typical row better." if skew > 1 else
             "It has a long tail of low values, which pull the mean down, so the median describes a typical row better." if skew < -1 else
             "It leans to one side only a little." if abs(skew) > 0.5 else "It is about the same on both sides of the middle.")
    facts = {"rows": len(s), "mean": _plain(s.mean()), "median": _plain(mid), "std": _plain(s.std()) if len(s) > 1 else 0.0, "q1": _plain(q1), "q3": _plain(q3),
             "min": _plain(s.min()), "max": _plain(s.max()), "skew": _plain(skew),
             "summary": f"Half of the {len(s):,} values of **{col}** lie between {_n(q1)} and {_n(q3)}. The median is {_n(mid)} and the mean is {_n(s.mean())}. {shape}{left_out}"}
    return facts, {"type": "histogram", "title": f"Distribution of {col.replace('_', ' ')}", "x_label": col, "y_label": "rows", "data": data}


def _edge(v: float) -> str:
    return f"{round(float(v), 6):,.6g}" if abs(v) < 1e6 else f"{v:,.0f}"


def _one_box(s: pd.Series, name: str) -> dict:
    q1, mid, q3 = (float(s.quantile(p)) for p in (0.25, 0.5, 0.75))
    reach = 1.5 * (q3 - q1)
    inside, out = s[(s >= q1 - reach) & (s <= q3 + reach)], s[(s < q1 - reach) | (s > q3 + reach)]
    far = out.loc[(out - mid).abs().sort_values(ascending=False).index]
    return {"x": name, "rows": len(s), "low": _plain(inside.min()), "q1": _plain(q1), "median": _plain(mid), "q3": _plain(q3), "high": _plain(inside.max()),
            "fences": [_plain(q1 - reach), _plain(q3 + reach)], "outside": len(out), "outliers": [_plain(v) for v in far.head(60)]}


def box(df: pd.DataFrame, col: str, by: str | None = None) -> tuple[dict, dict]:
    s, left_out = _numbers(df, col)
    if by is None:
        boxes = [_one_box(s, col.replace("_", " "))]
        b = boxes[0]
        text = f"The middle half of **{col}** lies between {_n(b['q1'])} and {_n(b['q3'])}, with a median of {_n(b['median'])}. "
        if b["outside"]:
            text += (f"{b['outside']:,} of {len(s):,} values ({b['outside'] / len(s):.1%}) are outliers by the usual rule: below {_n(b['fences'][0])} or above {_n(b['fences'][1])}, "
                     f"which is 1.5 times the box beyond its ends. The furthest are {', '.join(_n(v) for v in b['outliers'][:5])}. Look at them before you remove any: they can be real.")
        else:
            text += f"There are no outliers by the usual rule: nothing is below {_n(b['fences'][0])} or above {_n(b['fences'][1])}, 1.5 times the box beyond its ends."
    else:
        groups = df.loc[s.index, by].astype(object)
        order = groups.value_counts()
        parts = [(str(g), s[groups == g]) for g in order.index[:MAX_GROUPS]]
        boxes = sorted((_one_box(v, g) for g, v in parts if len(v)), key=lambda b: -b["median"])
        if not boxes:
            raise ValueError(f"{by} has no values to group by.")
        text = f"**{boxes[0]['x']}** has the highest median {col} ({_n(boxes[0]['median'])})"
        text += f" and **{boxes[-1]['x']}** the lowest ({_n(boxes[-1]['median'])})." if len(boxes) > 1 else "."
        if len(boxes) > 1 and boxes[0]["q1"] <= boxes[-1]["q3"]:
            text += " Their boxes overlap, so many rows do not follow this order."
        if len(order) > MAX_GROUPS:
            text += f" Only the {MAX_GROUPS} largest of {len(order)} groups are shown."
    return ({"boxes": [{k: v for k, v in b.items() if k != "outliers"} for b in boxes], "outside": sum(b["outside"] for b in boxes), "summary": text + left_out},
            {"type": "box", "title": col.replace("_", " ").capitalize() + (f" by {by.replace('_', ' ')}" if by else ""), "x_label": by or "", "y_label": col, "data": boxes})


def scatter(df: pd.DataFrame, x: str, y: str) -> tuple[dict, dict]:
    d = df[[x, y]].apply(pd.to_numeric, errors="coerce").astype(float).dropna()
    if len(d) < 3 or d[x].nunique() < 2 or d[y].nunique() < 2:
        raise ValueError(f"{x} and {y} need at least 3 rows with different numbers.")
    r = float(d[x].corr(d[y]))
    slope, start = np.polyfit(d[x], d[y], 1)
    size = "no clear straight-line link" if abs(r) < 0.1 else ("a weak" if abs(r) < 0.3 else "a moderate" if abs(r) < 0.7 else "a strong") + f" {'rising' if r > 0 else 'falling'} link"
    text = f"**{x}** and **{y}** show {size} (r = {r:.2f})."
    if abs(r) >= 0.1:
        text += f" On the line, each extra 1 in {x} goes with {_n(slope)} in {y}. That does not show that one causes the other."
    rank = float(d[x].rank().corr(d[y].rank()))
    if abs(rank) - abs(r) > 0.1:
        text += " The link is stronger by rank than along a line, so it is probably curved."
    shown = d.sample(MAX_POINTS, random_state=0) if len(d) > MAX_POINTS else d
    if len(d) > MAX_POINTS:
        text += f" The plot shows {MAX_POINTS} random rows of {len(d):,}; the numbers use all of them."
    ends = [float(d[x].min()), float(d[x].max())]
    return ({"r": round(r, 4), "slope": _plain(slope), "rows": len(d), "summary": text},
            {"type": "points", "title": f"{y.replace('_', ' ').capitalize()} against {x.replace('_', ' ')}", "x_label": x, "y_label": y,
             "data": [{"x": _plain(a), "y": _plain(b)} for a, b in shown.to_numpy()], "trend": [{"x": v, "y": _plain(slope * v + start)} for v in ends]})


def correlations(df: pd.DataFrame, columns: list[str]) -> tuple[dict, dict]:
    usable = [c for c in columns if pd.to_numeric(df[c], errors="coerce").nunique() > 1]
    left = usable[12:]
    usable = usable[:12]
    if len(usable) < 2:
        raise ValueError("A correlation matrix needs two number columns or more.")
    m = df[usable].apply(pd.to_numeric, errors="coerce").corr(min_periods=3)
    pairs = sorted(({"a": a, "b": b, "r": round(float(m.loc[a, b]), 3)} for i, a in enumerate(usable) for b in usable[i + 1:] if pd.notna(m.loc[a, b])), key=lambda p: -abs(p["r"]))
    strong = [p for p in pairs if abs(p["r"]) >= 0.3][:3]
    text = ("The strongest links are " + ", ".join(f"**{p['a']}** and **{p['b']}** ({p['r']:+.2f})" for p in strong) + "."
            if strong else f"No two columns move together clearly. The largest is {pairs[0]['a']} and {pairs[0]['b']} ({pairs[0]['r']:+.2f})." if pairs else "No pair has enough rows.")
    text += " Values run from -1 to 1, and 0 means no straight-line link. A link does not show a cause."
    if left:
        text += f" Not shown: {', '.join(left)}."
    return ({"pairs": pairs[:20], "summary": text},
            {"type": "heatmap", "title": "Correlations", "x_label": "", "y_label": "r", "labels": usable,
             "data": [{"x": b, "y": a, "v": None if pd.isna(m.loc[a, b]) else round(float(m.loc[a, b]), 2)} for a in usable for b in usable]})
