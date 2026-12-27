"""Chart specs (rendered by Recharts in the frontend). Built from verified results only."""
from __future__ import annotations


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def chart_from_sql(result: dict, title: str) -> dict | None:
    cols, rows = result["columns"], result["rows"]
    if not rows or len(cols) < 2:
        return None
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
