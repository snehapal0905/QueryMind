"""Chart specs (rendered by Recharts in the frontend). Built from verified results only."""
from __future__ import annotations


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


MOST_SERIES = 6


def _dated(values: list) -> bool:
    return all(isinstance(v, str) and len(v) >= 10 and v[4] == "-" for v in values)


def _several_series(cols: list[str], rows: list[list], title: str) -> dict | None:
    """Two sides ("2023" and "2024") or two labels ("region" and "month") are drawn as one line or bar colour each."""
    if len(cols) == 4 and cols[3] in {"change", "difference"}:
        a, b = cols[1], cols[2]
        cut = 0
        while (nxt := a.find("_", cut) + 1) and a[:nxt] == b[:nxt]:
            cut = nxt
        names = [a[cut:].replace("_", " "), b[cut:].replace("_", " ")]
        data = [{"x": r[0], names[0]: r[1], names[1]: r[2]} for r in rows[:1000]]
        label, value = cols[0], a[:cut].strip("_")
    elif len(cols) == 3 and not any(_is_num(r[0]) or _is_num(r[1]) for r in rows) and all(_is_num(r[2]) or r[2] is None for r in rows):
        firsts, seconds = {r[0] for r in rows}, {r[1] for r in rows}
        x, s = (0, 1) if _dated(list(firsts)) or not _dated(list(seconds)) and len(firsts) >= len(seconds) else (1, 0)
        if len({(r[0], r[1]) for r in rows}) != len(rows) or len({r[s] for r in rows}) < 2:
            return None
        weight: dict = {}
        for r in rows:
            weight[r[s]] = weight.get(r[s], 0) + abs(r[2] or 0)
        names = sorted(weight, key=lambda k: -weight[k])[:MOST_SERIES]
        if len(weight) > MOST_SERIES:
            title += f" ({MOST_SERIES} largest of {len(weight)})"
        by_x: dict = {}
        for r in rows:
            if r[s] in names:
                by_x.setdefault(r[x], {"x": r[x]})[str(r[s])] = r[2]
        data, names, label, value = list(by_x.values()), [str(n) for n in names], cols[x], cols[2]
    else:
        return None
    if "x" in names:
        return None
    time = _dated([d["x"] for d in data])
    if time:
        data = sorted(({**d, "x": d["x"][:10]} for d in data), key=lambda d: d["x"])
    line = time and len(data) > 3
    return {"type": "lines" if line else "bars", "title": title, "x_label": label, "y_label": value, "series": names,
            "data": [{**d, "x": str(d["x"])} for d in data[:1000 if line else 25]]}


def chart_from_sql(result: dict, title: str) -> dict | None:
    cols, rows = result["columns"], result["rows"]
    if not rows or len(cols) < 2:
        return None
    if several := _several_series(cols, rows, title):
        return several
    num_idx = [i for i in range(len(cols)) if all(_is_num(r[i]) or r[i] is None for r in rows)]
    if not num_idx:
        return None
    y = num_idx[-1]
    x = next((i for i in range(len(cols)) if i not in num_idx), None)
    if x is None:
        return None
    is_time = all(isinstance(r[x], str) and len(r[x]) >= 10 and r[x][4] == "-" for r in rows)
    data = [{"x": (r[x][:10] if is_time else str(r[x])), "y": r[y]} for r in rows[:1000 if is_time else 50]]
    if is_time:
        data.sort(key=lambda d: d["x"])
    return {"type": "line" if is_time else "bar", "title": title, "x_label": cols[x], "y_label": cols[y], "data": data}


def charts_from_ml(ml: dict) -> list[dict]:
    charts = []
    if "forecasting" in ml:
        f = ml["forecasting"]
        data = [{"x": h["period"], "actual": h["value"]} for h in f["history"]]
        data += [{"x": p["period"], "forecast": p["value"], "lower": p["lower"], "upper": p["upper"]} for p in f["forecast"]]
        charts.append({"type": "forecast", "title": f"{f['measure_text'][:1].upper()}{f['measure_text'][1:]} forecast ({f['best_model']})",
                       "x_label": f["grain"], "y_label": f["measure"], "data": data})
    if "prediction" in ml:
        p = ml["prediction"]
        charts.append({"type": "hbar", "title": f"What drives {p['target']} (permutation importance)",
                       "x_label": "importance", "y_label": "feature",
                       "data": [{"x": i["feature"], "y": i["importance"]} for i in p["feature_importance"][:10]]})
        metric = "f1" if p["task"] == "classification" else "rmse"
        charts.append({"type": "bar", "title": f"Model comparison (test {metric.upper()})", "x_label": "model",
                       "y_label": metric, "data": [{"x": m["model"], "y": m["test_metrics"].get(metric)} for m in p["models"]]})
    if "clustering" in ml:
        c = ml["clustering"]
        charts.append({"type": "scatter", "title": f"Customer segments (k={c['best_k']}, PCA projection)",
                       "x_label": "PC1", "y_label": "PC2", "data": c["projection"]})
    if "anomaly_detection" in ml:
        a = ml["anomaly_detection"]
        if a["top_drivers"]:
            charts.append({"type": "hbar", "title": "What makes flagged rows unusual (share of anomalies with an extreme value)",
                           "x_label": "feature", "y_label": "share of anomalies",
                           "data": [{"x": d["feature"], "y": d["share_of_anomalies"]} for d in a["top_drivers"]]})
    return charts
