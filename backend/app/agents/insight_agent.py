"""Insight agent: convert verified outputs into findings, each with its evidence.

Findings are built deterministically from the numbers (so every claim is traceable).
If an LLM is configured it writes a short executive summary *from those findings
only*; the Reviewer then checks that summary's numbers against the evidence.
"""
from __future__ import annotations

import json
import re
import time

from app.agents.charts import chart_from_sql, charts_from_ml
from app.agents.context import RunContext
from app.agents.state import AgentState, step
from app.llm import client as llm
from app.sql.series import period_name


GRAINS = {"day", "week", "month", "quarter", "year"}


def fmt(v) -> str:
    if isinstance(v, float):
        if abs(v) >= 1000:
            return f"{v:,.2f}"
        return f"{v:.4g}" if abs(v) < 1 else f"{v:,.2f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def _show(name: str, v) -> str:
    """A rate column is a fraction; people read it as a percentage."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if name.endswith("_rate") and 0 <= v <= 1:
            return f"{100 * v:.1f}%"
        if name.startswith("percent"):
            return f"{v}%"
    return fmt(v)


def _trend_findings(cols: list[str], rows: list[list]) -> list[dict]:
    def name(row):
        return str(row[0])[:{"year": 4, "month": 7, "quarter": 7}.get(cols[0], 10)] if cols[0] in GRAINS else row[0]

    kind, value = cols[-1], cols[-2]
    measure = (re.sub(r"_\d{4}$", "", value)).replace("_", " ")
    known = [r for r in rows if r[-1] is not None]
    if not known:
        texts = ["There is nothing earlier in the data to compare with." if kind == "growth_pct" else "There are not enough periods for a moving average."]
    elif kind == "running_total":
        last = max(known, key=lambda r: str(r[0]))
        texts = [f"The running total of {measure} reaches {fmt(last[-1])} by {name(last)}."]
    elif kind == "moving_avg":
        known.sort(key=lambda r: str(r[0]))
        texts = [f"The moving average of {measure} goes from {fmt(known[0][-1])} in {name(known[0])} to {fmt(known[-1][-1])} in {name(known[-1])}."]
    else:
        up, down = max(known, key=lambda r: r[-1]), min(known, key=lambda r: r[-1])
        first = known[0] if known[0] in (up, down) else up
        texts = [f"{name(first)}: {measure} changed by {first[-1]:+.1f}% to {fmt(first[-2])}."]
        if len(known) > 1:
            other = down if first is up else up
            texts = [f"The {'strongest' if first is up else 'weakest'} change in {measure} was {first[-1]:+.1f}% ({name(first)}), to {fmt(first[-2])}."]
            texts.append(f"The {'weakest' if other is down else 'strongest'} change was {other[-1]:+.1f}% ({name(other)}).")
            rose = sum(r[-1] > 0 for r in known)
            texts.append(f"It rose in {rose} of {len(known)} comparisons.")
    return [{"finding": t, "evidence": "SQL result", "source": "sql"} for t in texts]


def _split_series(cols: list[str], rows: list[list]) -> list[dict]:
    """A series per group. First against last means something inside a group, not across them."""
    measure, groups = cols[2].replace("_", " "), {}
    for r in sorted((r for r in rows if r[2] is not None), key=lambda r: str(r[0])):
        groups.setdefault(r[1], []).append(r)
    if not groups:
        return []

    def when(r):
        return str(r[0])[:{"year": 4, "month": 7, "quarter": 7}.get(cols[0], 10)]
    size = {g: sum(r[2] for r in v) for g, v in groups.items()}
    texts = []
    for g in sorted(groups, key=lambda g: -size[g])[:4]:
        first, last = groups[g][0], groups[g][-1]
        moved = f" ({(last[2] / first[2] - 1) * 100:+.1f}%)" if first[2] > 0 else ""
        texts.append(f"{g}: {_show(cols[2], first[2])} in {when(first)} to {_show(cols[2], last[2])} in {when(last)}{moved}." if len(groups[g]) > 1
                     else f"{g}: {_show(cols[2], first[2])} in {when(first)}, the only {cols[0]} with data.")
    peak = max((r for v in groups.values() for r in v), key=lambda r: r[2])
    texts.append(f"The highest {measure} is {_show(cols[2], peak[2])} for {peak[1]} in {when(peak)}." + (f" {len(groups) - 4} more groups are in the table." if len(groups) > 4 else ""))
    # one finding: callers show only the first few
    return [{"finding": " ".join(texts), "evidence": f"{len(rows)} rows", "source": "sql"}]


def _side_findings(cols: list[str], rows: list[list]) -> list[dict]:
    """Two sides per group: "West: 100 to 150 (+50.0%)"."""
    shared = len(re.match(r"(?:[^_]+_)*", cols[1])[0]) if cols[1].split("_")[0] == cols[2].split("_")[0] else 0
    while shared and cols[1][:shared] != cols[2][:shared]:
        shared = cols[1].rfind("_", 0, shared - 1) + 1
    measure = cols[1][:shared].strip("_").replace("_", " ")
    a, b = (c[shared:].replace("_", " ") for c in cols[1:3])
    known = [r for r in rows if r[1] is not None and r[2] is not None and r[3] is not None]
    if not known:
        return [{"finding": f"No group has {measure} on both sides, so there is nothing to compare.", "evidence": f"{len(rows)} rows", "source": "sql"}]
    known.sort(key=lambda r: -r[3])
    best, worst = known[0], known[-1]

    def one(r):
        name = str(r[0])[:{"year": 4, "month": 7, "quarter": 7}.get(cols[0], 10)] if cols[0] in GRAINS else r[0]
        if cols[-1] == "change":
            return f"{name}: {_show(measure.replace(' ', '_'), r[1])} to {_show(measure.replace(' ', '_'), r[2])}" + (f" ({(r[2] / r[1] - 1) * 100:+.1f}%)" if r[1] > 0 else "")
        return f"{name}: {_show(measure.replace(' ', '_'), r[1])} against {_show(measure.replace(' ', '_'), r[2])}"
    up = sum(r[3] > 0 for r in known)
    if cols[-1] == "change":
        texts = [f"From {a} to {b}, {measure} rose in {up} of {len(known)} groups.",
                 f"{'Biggest rise' if best[3] > 0 else 'Smallest fall'}: {one(best)}."] + ([f"{'Smallest rise' if worst[3] > 0 else 'No change' if worst[3] == 0 else 'Biggest fall'}: {one(worst)}."] if len(known) > 1 else [])
    else:
        texts = [f"{a} has more {measure} than {b} in {up} of {len(known)} groups.", f"The gap is most in favour of {a if best[3] > 0 else b} in {one(best if best[3] > 0 else worst)}."]
        if 0 < up < len(known):
            texts.append(f"It is most in favour of {b} in {one(worst)}.")
    if len(known) < len(rows):
        texts.append(f"{len(rows) - len(known)} groups have {measure} on one side only.")
    return [{"finding": t, "evidence": "SQL result", "source": "sql"} for t in texts]


def sql_findings(question: str, final: dict) -> list[dict]:
    res = final["result"]
    cols, rows = res["columns"], res["rows"]
    out = []
    if not rows:
        return out
    if cols[-1] in {"growth_pct", "running_total", "moving_avg"}:
        return _trend_findings(cols, rows)
    if len(cols) == 4 and cols[-1] in {"change", "difference"} and len(rows) > 1:
        return _side_findings(cols, rows)
    if "last_order" in cols and len(rows) > 1:
        many = f"{len(rows):,}" + (" or more" if len(rows) >= 1000 else "")
        out.append({"finding": f"{many} customers. The most valuable is {rows[0][0]}, whose last order was on {str(rows[0][1])[:10]} ({cols[-1]} {fmt(rows[0][-1])}).", "evidence": f"{len(rows)} rows", "source": "sql"})
        return out
    if len(rows) == 1 and len(cols) == 3 and cols[-1] == "percent_of_total":
        out.append({"finding": f"{rows[0][0]} accounts for {rows[0][2]}% of total {cols[1].replace('_', ' ')} ({fmt(rows[0][1])}).",
                    "evidence": "SQL result", "source": "sql"})
        return out
    if len(cols) == 1 or len(rows) == 1:
        pairs = ", ".join(f"{c.replace('_', ' ')} = {str(v)[:10] if c in GRAINS else _show(c, v)}" for c, v in zip(cols, rows[0]))
        out.append({"finding": f"Answer: {pairs}.", "evidence": "SQL result", "source": "sql"})
        return out
    two_labels = len(cols) == 3 and not any(isinstance(r[1], (int, float)) for r in rows) and cols[0] not in GRAINS
    if two_labels and (final.get("explanation") or "").startswith("For each "):
        groups: dict = {}
        for r in rows:
            groups.setdefault(r[0], []).append(f"{r[1]} ({_show(cols[2], r[2])})")
        listed = "; ".join(f"{g}: {', '.join(v)}" for g, v in list(groups.items())[:8]) + ("; and more in the table" if len(groups) > 8 else "")
        return [{"finding": f"By {cols[2].replace('_', ' ')}, {listed}.", "evidence": f"{len(rows)} rows", "source": "sql"}]
    if two_labels:  # "West, Electronics" is one group
        rows = [[f"{r[0]}, {r[1]}", r[2]] for r in rows]
    label, value = cols[0], cols[-1]
    nums = [r[-1] for r in rows if isinstance(r[-1], (int, float))]
    is_time = isinstance(rows[0][0], str) and len(rows[0][0]) >= 10 and rows[0][0][4] == "-"
    top = rows[0]
    if is_time and len(cols) == 3 and not any(isinstance(r[1], (int, float)) for r in rows):
        return _split_series(cols, rows)
    if is_time:
        peak = max(rows, key=lambda r: r[-1] if r[-1] is not None else float("-inf"))
        low = min(rows, key=lambda r: r[-1] if r[-1] is not None else float("inf"))
        out.append({"finding": f"Peak {label}: {str(peak[0])[:10]} with {value} = {fmt(peak[-1])}.",
                    "evidence": f"max over {len(rows)} periods", "source": "sql"})
        out.append({"finding": f"Lowest {label}: {str(low[0])[:10]} with {value} = {fmt(low[-1])}.",
                    "evidence": f"min over {len(rows)} periods", "source": "sql"})
        first, last = sorted(rows, key=lambda r: str(r[0]))[:: len(rows) - 1]
        if first[-1] and last[-1] is not None:
            change = (last[-1] / first[-1] - 1) * 100
            out.insert(0, {"finding": f"From {str(first[0])[:10]} to {str(last[0])[:10]}, {value} changed by {change:+.1f}%.",
                           "evidence": f"{fmt(first[-1])} to {fmt(last[-1])}", "source": "sql"})
    else:
        additive = not re.match(r"avg|max|min|percent|median|stddev|variance|p\d", value) and not value.endswith("rate")
        share = f" ({top[-1] / sum(nums) * 100:.1f}% of the total shown)" if additive and sum(nums) else ""
        name = value.replace("_", " ")
        rising = len(rows) > 1 and None not in (top[-1], rows[-1][-1]) and top[-1] < rows[-1][-1]
        out.append({"finding": f"{top[0]} {'is lowest' if rising else 'ranks first'} on {name} with {_show(value, top[-1])}{share}.",
                    "evidence": f"row 1 of {len(rows)}", "source": "sql"})
        if len(rows) >= 2 and isinstance(rows[-1][-1], (int, float)) and rows[-1][-1]:
            if len(rows) == 2:
                gap = f"the difference is {_show(value, round(abs(top[-1] - rows[-1][-1]), 4))}"
            else:
                gap = f"the highest is {max(top[-1], rows[-1][-1]) / min(top[-1], rows[-1][-1]):.1f}x the lowest" if top[-1] > 0 and rows[-1][-1] > 0 else ""
            out.append({"finding": f"{rows[-1][0]} is {'highest' if rising else 'last'} with {_show(value, rows[-1][-1])}{'; ' + gap if gap else ''}.",
                        "evidence": f"row {len(rows)} of {len(rows)}", "source": "sql"})
    return out


def ml_findings(ml: dict) -> tuple[list[dict], list[str], list[str]]:
    findings, recs, limits = [], [], []
    if "prediction" in ml:
        p = ml["prediction"]
        m = p["best_metrics"]
        if p["task"] == "classification":
            metric_txt = f"F1 {fmt(m['f1'])}, recall {fmt(m['recall'])}, ROC-AUC {fmt(m.get('roc_auc'))}"
        else:
            metric_txt = f"R² {fmt(m['r2'])}, MAE {fmt(m['mae'])}, RMSE {fmt(m['rmse'])}"
        findings.append({"finding": f"Best model for {p['target']}: {p['best_model']} ({metric_txt} on held-out test data).",
                         "evidence": p["selection_reason"], "source": "ml"})
        if p.get("giveaway"):
            findings.append({"finding": p["giveaway"]["text"], "evidence": "each input tried alone and in pairs against the target", "source": "ml"})
        drivers = [f["feature"] for f in p["feature_importance"][:3] if (f["importance"] or 0) > 0]
        if drivers:
            findings.append({"finding": f"Strongest drivers of {p['target']}: {', '.join(drivers)}.",
                             "evidence": "permutation importance on the test split", "source": "ml"})
            recs.append(f"Focus retention / pricing actions on the segments defined by {drivers[0]}.")
        limits.append("Feature importance shows association, not causation.")
    if "anomaly_detection" in ml:
        a = ml["anomaly_detection"]
        findings.append({"finding": f"{a['isolation_forest_count']:,} of {a['rows_scanned']:,} rows ({a['anomaly_pct']}%) are unusual; "
                                    f"{a['high_confidence_count']} are confirmed by both Isolation Forest and LOF.",
                         "evidence": f"contamination = {a['contamination']}", "source": "ml"})
        if a["anomalies"] and a["anomalies"][0]["reasons"]:
            findings.append({"finding": "Most anomalous row: " + "; ".join(a["anomalies"][0]["reasons"]) + ".",
                             "evidence": f"row {a['anomalies'][0]['row']}, score {a['anomalies'][0]['score']}", "source": "ml"})
        if a["top_drivers"]:
            recs.append(f"Review flagged records first where {a['top_drivers'][0]['feature']} is extreme.")
        limits.append("Anomalies are statistical outliers, not confirmed fraud; they need human review.")
    if "clustering" in ml:
        c = ml["clustering"]
        segs = "; ".join(f"#{x['cluster']} ({x['share_pct']}%): {x['label']}" for x in c["clusters"])
        findings.append({"finding": f"Found {c['best_k']} segments — {segs}.", "evidence": c["selection_reason"], "source": "ml"})
        recs.append("Tailor offers to each segment's defining traits.")
    if "forecasting" in ml:
        f = ml["forecasting"]
        at = f["asked"]  # "in March" is answered with March, not with the month after the data ends
        nxt, rest = f["forecast"][at], [] if at else f["forecast"][1:]
        name = lambda x: period_name(x["period"], f["grain"])  # noqa: E731
        text = f"Forecast for {f['measure_text']} in {name(nxt)}: {fmt(nxt['value'])} (likely range {fmt(nxt['lower'])} to {fmt(nxt['upper'])})."
        last = f["history"][-1]
        if last["value"] and f["additive"]:
            move = (nxt["value"] - last["value"]) / abs(last["value"]) * 100
            text += f" That is {abs(move):.1f}% {'above' if move > 0 else 'below'} {name(last)} ({fmt(last['value'])})." if abs(move) >= 0.05 else f" That is the same as {name(last)}."
        text += "".join(f" {name(x)[:1].upper()}{name(x)[1:]}: {fmt(x['value'])}." for x in rest[:11])
        if rest and f["summable"]:
            text += f" Together, {len(rest) + 1} {f['grain']}s: {fmt(sum(x['value'] for x in f['forecast']))}."
        findings.append({"finding": text, "evidence": f["selection_reason"], "source": "ml"})
        if f["groups"]:
            findings.append({"finding": f"By {(f['group'] or 'group').replace('_', ' ')}, for {name(nxt)}: " + ", ".join(f"{g['name']} {fmt(g['forecast'][at]['value'])}" for g in f["groups"]) + ".",
                             "evidence": "one forecast per group", "source": "ml"})
        findings.append({"finding": " ".join([f["selection_reason"], *f["notes"]]), "evidence": f"{f['tests']} earlier points in time, {f['tested_ahead']} {f['grain']}s ahead", "source": "ml"})
        if last["value"] and f["additive"]:
            recs.append(f"Plan for a {move:+.1f}% change versus the last full {f['grain']}.")
        limits.append(f"Forecast trained on {len(f['history'])} {f['grain']}s; accuracy drops further ahead.")
    return findings, recs, limits


NARRATIVE_SYSTEM = """You are QueryMind's insight writer. Write a 2-4 sentence executive summary
of the findings for a business reader. Use ONLY numbers that appear in the findings,
copied exactly. Do not add new facts. Return JSON: {"summary": "..."}"""


def make_insight_agent(ctx: RunContext):
    def insight_agent(state: AgentState) -> dict:
        t0 = time.perf_counter()
        findings, charts = [], []
        final = (state.get("sql") or {}).get("final")
        if final:
            findings += sql_findings(state["question"], final)
            title = (state.get("plan") or {}).get("sql_question") or state["question"]
            chart = chart_from_sql(final["result"], title[:1].upper() + title[1:])
            if chart:
                charts.append(chart)
        ml_f, recs, limits = ml_findings(state.get("ml_results") or {})
        findings += ml_f
        charts += charts_from_ml(state.get("ml_results") or {})
        if state.get("sql") and not final:
            limits.append("The SQL step failed after the maximum number of repairs; see the trace for errors.")
        summary_template = " ".join(f["finding"] for f in findings[:3]) or "No result could be computed for this question."
        last = final or ((state.get("sql") or {}).get("attempts") or [{}])[-1]
        if not findings and not final and any(e.startswith(("Query returned no rows", "Query returned only NULL")) for e in last.get("errors") or []):
            summary_template = "No rows in your data match this question."
        if not findings and state.get("ml_errors"):
            summary_template = " ".join(state["ml_errors"])
        summary, writer = summary_template, "template"
        if findings and llm.is_available():
            try:
                out = llm.complete_json(NARRATIVE_SYSTEM, json.dumps({"question": state["question"], "findings": findings}))
                summary, writer = out.get("summary") or summary_template, llm.model_name()
            except llm.LLMUnavailable:
                pass
        insights = {"notes": last.get("notes") or [], "summary": summary, "summary_template": summary_template, "writer": writer,
                    "findings": findings, "recommendations": recs, "limitations": limits}
        return {"insights": insights, "charts": charts,
                "trace": step("Insight Agent", f"{len(findings)} finding(s), {len(charts)} chart(s), summary by {writer}", t0)}
    return insight_agent
