"""Plain-talk requests for the built-in mode: greetings, "tell me about this data", what a term means, first rows.

Each function returns text or a tool call, or None when the request is something else.
"""
from __future__ import annotations

import re

from app.database.models import Dataset
from app.ml import change
from app.rag.embeddings import tokenize
from app.services import catalog, explore

TERMS = {
    r"p[- ]?values?": "A **p-value** says how often a difference at least this big would appear if there were no real difference. Below 0.05 is usually called significant. It does not say how big or important the difference is.",
    r"effect sizes?": "**Effect size** says how big a difference is, whatever the number of rows. With many rows even tiny differences are significant, so read both.",
    r"correlations?": "**Correlation** runs from -1 to 1 and says how closely two numbers move together. 0 means no straight-line pattern. It does not show that one causes the other.",
    r"standard deviation|std": "**Standard deviation** is the typical distance of values from their average. In a bell-shaped column, about two thirds of values lie within one of the average.",
    r"medians?": "The **median** is the middle value when all are sorted. A few extreme values barely move it, unlike the average.",
    r"outliers?|anomal(?:y|ies)": "An **outlier** is a value far from the rest. It can be a mistake or a real rare case, so look before you delete it.",
    r"over ?fitting": "**Overfitting** is when a model memorises its training rows and then does badly on new ones. Compare the score on training rows with the score on rows it has not seen.",
    r"cross[- ]validation": "**Cross-validation** splits the data into parts, trains on all but one, tests on that one, and repeats. The average is a steadier score than one split.",
    r"precision": "**Precision**: of the rows the model flagged, the share that were right. It matters when a false alarm is costly.",
    r"recall": "**Recall**: of the rows that really were positive, the share the model found. It matters when missing one is costly.",
    r"f1(?: score)?": "**F1** combines precision and recall in one number. It is low when either of them is low.",
    r"roc(?:[- ]?auc)?|auc": "**ROC AUC** is the chance that the model scores a random positive row above a random negative one. 0.5 is guessing and 1 is perfect.",
    r"accuracy": "**Accuracy** is the share of right answers. If 95% of rows are \"No\", always saying \"No\" scores 95%, so compare with a baseline.",
    r"group by": "**GROUP BY** makes one row for each different value of a column, so `SUM`, `AVG` and `COUNT` are worked out for each group.",
    r"having": "**HAVING** filters groups after they are calculated. **WHERE** filters rows before.",
    r"(?:sql )?joins?": "A **join** puts two tables side by side where a column matches. If the value repeats in both tables, rows multiply and totals get too big.",
    r"clustering|segmentation": "**Clustering** puts similar rows in groups without being told the groups. Someone still has to decide what each group means.",
    r"regression": "**Regression** predicts a number, such as a price. Predicting a category, such as yes or no, is **classification**.",
    r"data leakage|leakage": "**Leakage** is when a model uses something it would not know at the time of prediction. The score looks great and then fails in real use.",
    r"churn(?: rate)?": "**Churn** is customers leaving. The churn rate is the number who left divided by all customers.",
}
_ASK = r"(?:what(?:'s| is| are| does)|explain|define|meaning of|matlab)"


def define(q: str) -> str | None:
    t = q.strip(" ?.!")
    for pattern, text in TERMS.items():
        if re.fullmatch(rf"{_ASK}\s+(?:me\s+)?(?:an?\s+|the\s+)?(?:{pattern})(?:\s+(?:means?|mean|matlab))?", t) or re.fullmatch(rf"(?:{pattern})\s+(?:means?|matlab)", t):
            return text
    return None


def small_talk(q: str) -> str | None:
    t = q.strip(" ?.!,")
    if re.fullmatch(r"(?:hi+|hey+|hello|hlo|namaste|good (?:morning|afternoon|evening))(?: (?:there|bhai|querymind))?", t):
        return "Hello! Ask me something about your data, or tell me what to make."
    if re.fullmatch(r"(?:thanks?|thank you|thx|shukriya|dhanyavaad|ok(?:ay)?|great|nice|cool|bye)(?: (?:so much|a lot|bhai))?", t):
        return "You're welcome. What next?" if t[0] in "ts" or "dhan" in t else "Good. What next?"
    if re.fullmatch(r"(?:help|(?:what|kya) (?:all |kya )?(?:can|kar) .*|how (?:do|can) i use .*|who are you|what are you)", t):
        return ("I work on your data. You can ask for:\n\n- **Answers**: totals, averages, top lists, trends, why a number changed\n"
                "- **Things to use**: a dashboard, a report, slides, a project pack, an Excel file\n"
                "- **Models**: what drives a result, who is most at risk, forecasts, segments, unusual rows\n"
                "- **Better data**: find problems, make a cleaned copy\n- **Learning**: practice exercises, or \"what is a p-value?\"\n\n"
                "I have no AI model in this mode, so short and direct requests work best.")
    return None


def _n(v) -> str:
    try:
        return f"{float(v):,.6g}"
    except (TypeError, ValueError):
        return str(v)[:10]


def about(name: str, ds: Dataset) -> str:
    cols = catalog.columns(ds)
    of = lambda t: [c for c in cols if c["semantic_type"] == t]  # noqa: E731
    lines = [f"**{ds.file_name}** has {ds.rows:,} rows and {ds.columns} columns."]
    for c in of("datetime")[:1]:
        lines.append(f"- Dates: `{c['name']}` runs from {str(c.get('min'))[:10]} to {str(c.get('max'))[:10]}")
    if n := of("numeric"):
        lines.append("- Numbers: " + ", ".join(f"`{c['name']}` ({_n(c.get('min'))} to {_n(c.get('max'))})" for c in n[:8]))
    if g := of("categorical") + of("boolean"):
        lines.append("- Groups: " + ", ".join(f"`{c['name']}` (" + ", ".join(str(v["value"]) for v in c.get("top_values", [])[:4])
                                              + (", …" if c["unique"] > 4 else "") + ")" for c in g[:8]))
    lines.append("- " + missing(ds))
    lines.append(f"- Duplicate rows: {(ds.profile.get('duplicate_rows') or 0):,}")
    if notes := ds.profile.get("read_notes"):
        lines.append("- Changed while reading the file: " + " ".join(notes[:6]))
    return "\n".join(lines)


def missing(ds: Dataset) -> str:
    gaps = sorted((c for c in catalog.columns(ds) if c["missing_pct"]), key=lambda c: -c["missing_pct"])
    return ("Missing values: " + ", ".join(f"`{c['name']}` {c['missing_pct']}%" for c in gaps)) if gaps else "No missing values."


def named(q: str, table: str, columns: list[dict]) -> list[str]:
    """Columns and metrics named in the question, in its order. "regions" also names region."""
    words = [w.rstrip("s") for w in tokenize(q)]
    found: dict[str, int] = {}
    for n in [*(c["name"] for c in columns), *(m for m in change.measures(table, columns) if " " not in m and m != "rows")]:
        parts = [w.rstrip("s") for w in tokenize(n)]
        at = [i for i in range(len(words) - len(parts) + 1) if words[i:i + len(parts)] == parts]
        if at:
            found[n] = at[0]
    # "churn rate" names the metric, not also the column churn
    keep = [n for n in found if not any(m != n and found[m] == found[n] and len(m) > len(n) for m in found)]
    return sorted(keep, key=found.get)


def route(q: str, name: str, ds: Dataset) -> tuple[str, dict] | None:
    """Requests that go to the newer tools."""
    cols = catalog.columns(ds)
    if m := re.search(r"\b(?:first|top|show|sample|preview)\s+(?:me\s+)?(?:the\s+)?(?:first\s+)?(\d+)?\s*(?:rows|records|lines|entries)\b", q):
        return "run_sql", {"sql": f"SELECT * FROM {name} LIMIT {min(int(m[1] or 10), 50)}"}
    who = named(q, name, cols)
    flag = next((c["name"] for c in cols if c["semantic_type"] in {"boolean"} and explore.TARGET.search(c["name"])
                 and (c["name"] in who or f"{c['name']}_rate" in who or c["name"] == "churn" and re.search(r"\b(leave|leaving|churn\w*|quit|cancel)", q))), None)
    if flag and re.search(r"\b(who|which|list|show|find)\b.*\b(likely|risk|going|about) ?(to|of)?\b|\bat risk\b", q) and not re.search(r"\brate\b", q):
        return "rank_at_risk", {"dataset": name, "target": flag}
    if re.search(r"\bwhat (?:drives?|affects?|influences?|causes?|impacts?)\b|\b(?:drivers?|factors?|reasons?) (?:of|behind|for)\b|\bhow (?:(?:to|can i|do i|can we|do we) )?(?:reduce|lower|increase|improve|raise|grow)\b|\b(?:reduce|lower|increase|improve|grow)\b.*\bhow\b", q):
        if flag:
            return "find_drivers", {"dataset": name, "measure": f"{flag}_rate"}
        if who:
            return "find_drivers", {"dataset": name, "measure": who[0]}
    if len(who) >= 2 and re.search(r"\b(correlat\w*|affects?|impacts?|influences?|depends?|related|relationship|relation|link|significant\w*|differ\w*|statistical\w*)\b", q) \
            and not re.search(r"\bdatasets?|tables?|files?\b", q):
        return "test_relationship", {"dataset": name, "a": who[0], "b": who[1]}
    if re.search(r"\b(segments?|cluster\w*|personas?)\b|\bgroup similar\b", q) and not re.search(r"\b(by|per|each|which) (?:customer )?segments?\b", q) \
            and not any("segment" in w or "cluster" in w for w in who if re.search(rf"\b{re.escape(w.replace('_', ' '))}\b", q)):
        return "segment_rows", {"dataset": name}
    return None


def say(tool: str, r: dict) -> str | None:
    """The result in words."""
    if tool == "run_sql":
        return f"Here are {len(r['rows'])} rows of the data."
    if tool == "find_drivers":
        return "\n".join(f"- {x}" for x in r["findings"]) + f"\n\n{r['note']}"
    if tool == "test_relationship":
        return r["verdict"] + "".join(f"\n\n{n}" for n in r["notes"])
    if tool == "rank_at_risk":
        label = r["label_column"]
        rows = "\n".join(f"| {x.get(label, x['row'])} | {x['chance']:.0%} | " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in x["facts"].items()) + " |" for x in r["rows"])
        return (f"These {len(r['rows'])} have the highest estimated chance of **{r['meaning']}**, out of {r['considered']:,} where it has not happened.\n\n"
                f"| {label.replace('_', ' ')} | chance | what stands out |\n|---|---|---|\n{rows}\n\n{r['note']}")
    if tool == "segment_rows":
        return f"I found {len(r['segments'])} segments:\n\n" + "\n".join(
            f"- **Segment {s['cluster']}** ({s['share_pct']}%): {s['label']}" for s in r["segments"]) + (f"\n\n{r['note']}" if r.get("note") else "")
    return None
