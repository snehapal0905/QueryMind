"""A complete project from one dataset: runnable notebook, Word report, slides, viva questions, data.

Everything is written from one analysis (html_report.analyse), so the files agree with each other. The
notebook recomputes the numbers itself, so its reader can check and change every step.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
from sqlalchemy.orm import Session

from app.config import settings
from app.ml import change
from app.services import explore, html_report, model_registry

BLUE = "257DE0"


def _model(db: Session, a: dict) -> dict | None:
    """Trains on a yes/no focus such as churn. Skipped when the data does not suit it."""
    if not explore.is_rate(a["measure"]):
        return None
    target = a["measure"].name.removesuffix("_rate")
    same = [c for c in a["duplicates_of_measure"]]
    from app.services import catalog
    features = [c["name"] for c in catalog.columns(a["ds"]) if c["name"] != target and c["name"] not in same
                and c["semantic_type"] in {"numeric", "categorical", "boolean"}]
    try:
        model, res = model_registry.train(db, a["ds"], target, features=features)
    except ValueError:
        return None
    return {**res, "id": model.id, "features_used": features, "left_out": same}


def _baseline(res: dict) -> str:
    row = next((m for m in res["models"] if "aseline" in m["model"] or "ummy" in m["model"]), None)
    return f"{row['model']}: {_metrics(row['test_metrics'])}" if row else ""


def _metrics(m: dict) -> str:
    return ", ".join(f"{k.replace('_', ' ')} {v:.3f}" for k, v in m.items() if isinstance(v, (int, float)))


# ------------------------------------------------------------------ notebook

def notebook(a: dict, title: str, author: str, model: dict | None) -> str:
    table, m, csv = a["table"], a["measure"], a["csv"]
    dates = [c["name"] for c in a["ds"].profile["column_profiles"] if c["semantic_type"] == "datetime"]
    cells: list[dict] = []
    md = lambda t: cells.append({"cell_type": "markdown", "metadata": {}, "source": t})  # noqa: E731
    code = lambda t: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t})  # noqa: E731
    md(f"# {title}\n\n{author + ' · ' if author else ''}{datetime.now():%d %B %Y}\n\nQuestion: **what is related to {m.label}?**\n\n"
       "Run all cells from top to bottom. Needs `pip install pandas duckdb matplotlib scipy scikit-learn`.")
    code("import duckdb\nimport matplotlib.pyplot as plt\nimport pandas as pd\nfrom scipy import stats\n\nplt.rcParams.update({\"figure.figsize\": (8, 3.6), "
         "\"axes.spines.top\": False, \"axes.spines.right\": False})\nBLUE = \"#257de0\"")
    md("## 1. Load the data")
    code(f"{table} = pd.read_csv({csv!r}" + (f", parse_dates={dates!r}" if dates else "") + f")\nprint({table}.shape)\n{table}.head()")
    code(f"{table}.info()")
    md("## 2. Check its quality\n\n" + ("\n".join(f"- {i['column'] + ': ' if i['column'] else ''}{i['problem']}" for i in a["quality"]["issues"][:8]) or "No problems were found."))
    code(f"print(\"Duplicate rows:\", {table}.duplicated().sum())\nmissing = {table}.isna().mean().mul(100).round(1)\nmissing[missing > 0].sort_values(ascending=False)")
    md(f"## 3. Look at {m.label}\n\nThe queries are SQL. DuckDB can query a pandas DataFrame by its name.")
    for t in a["tiles"]:
        if t["kind"] == "number" or not t.get("data"):
            continue
        md(f"### {t['title']}")
        x, y, kind = t["columns"][0], t["y_label"], {"line": "plot", "hbar": "barh", "bar": "bar"}[t["kind"]]
        text = f"d[{x!r}].astype(str)" if kind != "plot" else f"pd.to_datetime(d[{x!r}])"
        code(f"d = duckdb.sql(\"\"\"\n{t['sql']}\n\"\"\").df()\nfig, ax = plt.subplots()\nax.{kind}({text}, d[{y!r}], color=BLUE)\nax.set_title({t['title']!r})\n"
             + ("ax.invert_yaxis()\n" if kind == "barh" else "") + "plt.show()\nd")
    tests = [f for f in a["ranked"] if f["type"] != "numeric"][:4]
    if tests and not m.distinct:
        md("## 4. Test the differences\n\nA difference in a chart can be chance. The test gives a p-value; the effect size says whether the difference matters.\n"
           "Several columns are tested, so the p-values are multiplied by the number of tests (Bonferroni).")
        code(f"value = duckdb.sql(\"SELECT CAST(({m.expr}) AS DOUBLE) AS v FROM {table}\").df()[\"v\"]\ncolumns = {[f['column'] for f in tests]!r}\nrows = []\nfor c in columns:\n"
             "    ok = value.notna() & " + f"{table}[c].notna()\n"
             "    if value.nunique() == 2:  # yes/no: chi-square and Cramér's V\n"
             f"        counts = pd.crosstab({table}[c][ok], value[ok])\n        r = stats.chi2_contingency(counts)\n"
             "        p, effect = r.pvalue, (r.statistic / (counts.values.sum() * (min(counts.shape) - 1))) ** 0.5\n"
             "    else:  # numbers: Kruskal-Wallis and epsilon squared\n"
             f"        parts = [g for _, g in value[ok].groupby({table}[c][ok]) if len(g) >= 3]\n        r = stats.kruskal(*parts)\n"
             "        n = sum(map(len, parts))\n        p, effect = r.pvalue, max(0, (r.statistic - len(parts) + 1) / (n - len(parts)))\n"
             "    rows.append({\"column\": c, \"p\": min(1, p * len(columns)), \"effect size\": round(effect, 3)})\npd.DataFrame(rows)")
    if model:
        pos = model["positive_class"]
        md(f"## 5. Predict {model['target']}\n\nThe score is measured on rows the model has not seen, and compared with a baseline that always gives the most common answer."
           + (f"\n\nLeft out because they repeat the answer: {', '.join(model['left_out'])}." if model["left_out"] else ""))
        numeric = [c["name"] for c in a["ds"].profile["column_profiles"] if c["name"] in model["features_used"] and c["dtype"].startswith(("int", "float"))]
        other = [c for c in model["features_used"] if c not in numeric]
        code("from sklearn.compose import make_column_transformer\nfrom sklearn.dummy import DummyClassifier\nfrom sklearn.ensemble import RandomForestClassifier\n"
             "from sklearn.impute import SimpleImputer\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.metrics import classification_report, roc_auc_score\n"
             "from sklearn.model_selection import train_test_split\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import OneHotEncoder, StandardScaler\n\n"
             f"numeric = {numeric!r}\ntext = {other!r}\ndata = {table}.dropna(subset=[{model['target']!r}])\nX = data[numeric + text].copy()\nX[text] = X[text].astype(object).where(X[text].notna(), \"missing\").astype(str)\n"
             f"y = data[{model['target']!r}].astype(str) == {str(pos)!r}\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)\n\n"
             "def prepare():\n    return make_column_transformer(\n        (make_pipeline(SimpleImputer(strategy=\"median\"), StandardScaler()), numeric),\n"
             "        (OneHotEncoder(handle_unknown=\"ignore\", min_frequency=5), text))\n\nmodels = {\n    \"Baseline\": DummyClassifier(),\n"
             "    \"Logistic regression\": LogisticRegression(max_iter=2000, class_weight=\"balanced\"),\n    \"Random forest\": RandomForestClassifier(300, min_samples_leaf=5, class_weight=\"balanced\", random_state=42, n_jobs=-1),\n}\n"
             "for name, m in models.items():\n    pipe = make_pipeline(prepare(), m).fit(X_train, y_train)\n    print(f\"{name}: ROC AUC {roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1]):.3f}\")\n"
             "    print(classification_report(y_test, pipe.predict(X_test), zero_division=0))")
    md("## Conclusions\n\n" + "\n".join(f"- {x}" for x in a["findings"]) + "\n\nThese are associations. They do not show what causes what.\n\n"
       "**Your turn:** add what this means for your question, and what you would study next.")
    return json.dumps({"cells": [{**c, "id": f"c{i}"} for i, c in enumerate(cells)], "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5}, ensure_ascii=False, indent=1)


# ------------------------------------------------------------------ Word report

def _picture(t: dict) -> io.BytesIO:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter
    data = [d for d in t["data"] if d["y"] is not None]
    x, y = [d["x"][:24].replace("$", r"\$") for d in data], [d["y"] for d in data]
    side = t["kind"] == "hbar"
    fig = Figure(figsize=(6.4, max(1.6, 0.34 * len(data) + 0.7) if side else 2.8), dpi=200, layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.spines[["top", "right", "bottom" if side else "left"]].set_visible(False)
    ax.spines[["left" if side else "bottom"]].set_color("#c2c2c2")
    ax.tick_params(length=0, colors="#666666", labelsize=8)
    fmt = FuncFormatter(lambda v, _: html_report._short(v, t["percent"]))
    if side:
        ax.barh(x, y, color=f"#{BLUE}", height=0.6)
        ax.invert_yaxis()
        ax.xaxis.set_visible(False)
        for i, v in enumerate(y):
            ax.annotate(html_report._short(v, t["percent"]), (max(v, 0), i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color="#191919")
    else:
        if t["kind"] == "line":
            ax.plot(x, y, color=f"#{BLUE}", linewidth=2)
            ax.set_ylim(bottom=min(0, min(y)))
        else:
            ax.bar(x, y, color=f"#{BLUE}", width=0.6)
        ax.set_xticks(range(0, len(x), max(1, -(-len(x) // 8))))
        ax.yaxis.set_major_formatter(fmt)
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
    out = io.BytesIO()
    fig.savefig(out, format="png")
    out.seek(0)
    return out


def _clean(text) -> str:
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(text))  # not allowed in Office files


def report_docx(a: dict, title: str, author: str, model: dict | None) -> bytes:
    from docx import Document
    from docx.shared import Cm, Pt, RGBColor
    d = Document()
    d.core_properties.title, d.core_properties.author = _clean(title), _clean(author)
    d.styles["Normal"].font.name, d.styles["Normal"].font.size = "Calibri", Pt(11)
    for s in ("Title", "Heading 1", "Heading 2"):
        d.styles[s].font.color.rgb = RGBColor(0x19, 0x19, 0x19)
    for s in d.sections:
        s.left_margin = s.right_margin = Cm(2.5)

    def grid(head: list[str], rows: list[list]) -> None:
        t = d.add_table(1, len(head), style="Light Grid Accent 1")
        for cell, h in zip(t.rows[0].cells, head):
            cell.text = _clean(h)
        for r in rows:
            for cell, v in zip(t.add_row().cells, r):
                cell.text = _clean(v)
        d.add_paragraph()
    ds, m = a["ds"], a["measure"]
    d.add_heading(_clean(title), 0)
    d.add_paragraph(_clean(" · ".join(x for x in (author, f"{datetime.now():%d %B %Y}") if x)))
    d.add_heading("Summary", 1)
    for x in a["findings"]:
        d.add_paragraph(_clean(x), style="List Bullet")
    d.add_heading("Data", 1)
    d.add_paragraph(_clean(f"The file {ds.file_name} has {ds.rows:,} rows and {ds.columns} columns."))
    grid(["Column", "Type", "Missing", "Distinct values"],
         [[c["name"], c["semantic_type"], f"{c['missing_pct']}%", f"{c['unique']:,}"] for c in ds.profile["column_profiles"][:30]])
    d.add_heading("Data quality", 2)
    if a["quality"]["issues"]:
        grid(["Column", "Problem", "Suggested fix"], [[i["column"] or "(whole table)", i["problem"], i["suggested_fix"].replace("_", " ")] for i in a["quality"]["issues"][:12]])
    else:
        d.add_paragraph("No problems were found.")
    d.add_heading("Method", 1)
    d.add_paragraph(_clean(f"The analysis looks at {m.label}. It was calculated for the values of each column with SQL. Differences were tested with "
                           "a chi-square test (yes/no values), Welch's t-test (two groups) or a Kruskal-Wallis test (more groups). "
                           f"{len(a['ranked'])} columns were tested, so p-values were adjusted with the Benjamini-Hochberg method."))
    d.add_heading("Results", 1)
    for i, t in enumerate((t for t in a["tiles"] if t["kind"] != "number" and t.get("data")), 1):
        d.add_heading(_clean(t["title"]), 2)
        d.add_picture(_picture(t), width=Cm(15.5))
        d.add_paragraph(_clean(f"Figure {i}. {t['title']}. {a['notes'].get(t['title'], '')}".strip()))
    if model:
        d.add_heading(_clean(f"Predicting {model['target']}"), 1)
        d.add_paragraph(_clean(f"{model['selection_reason']} Scores are from rows the models did not see."))
        keys = list(model["best_metrics"])
        grid(["Model", *[k.replace("_", " ") for k in keys]], [[x["model"], *[html_report._short(x["test_metrics"].get(k) or 0) for k in keys]] for x in model["models"]])
        d.add_paragraph(_clean("Most useful inputs: " + ", ".join(i["feature"] for i in model["feature_importance"][:5]) + "."))
    d.add_heading("Limits", 1)
    for x in ("The results show association, not cause.", "They describe this data. Other periods or groups may differ.",
              *(f"{i['column'] or 'Table'}: {i['problem']}." for i in a["quality"]["issues"] if i["severity"] == "high")):
        d.add_paragraph(_clean(x), style="List Bullet")
    d.add_heading("Conclusion", 1)
    d.add_paragraph("[Write in your own words: what do these results mean for your question, and what would you study next?]")
    out = io.BytesIO()
    d.save(out)
    return out.getvalue()


# ------------------------------------------------------------------ slides

def slides_pptx(a: dict, title: str, author: str, model: dict | None) -> bytes:
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.dml.color import RGBColor
    from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
    from pptx.enum.text import MSO_ANCHOR
    from pptx.util import Inches, Pt
    ink, soft, blue = RGBColor(0x19, 0x19, 0x19), RGBColor(0x66, 0x66, 0x66), RGBColor.from_string(BLUE)
    p = Presentation()
    p.slide_width, p.slide_height = Inches(13.333), Inches(7.5)

    def page(heading: str):
        s = p.slides.add_slide(p.slide_layouts[5])  # title only, so outlines and screen readers find the title
        t = s.shapes.title
        t.left, t.top, t.width, t.height = Inches(.7), Inches(.45), Inches(11.9), Inches(1.1)
        write(t.text_frame, [heading], 30, bold=True)
        return s

    def write(frame, lines: list[str], size: int, color=ink, bold=False, gap=0) -> None:
        frame.word_wrap = True
        frame.vertical_anchor = MSO_ANCHOR.TOP
        for i, line in enumerate(lines):
            para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            para.text, para.space_after = _clean(line), Pt(gap)
            para.alignment = 1
            for r in para.runs:
                r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, "Calibri"

    def box(s, lines, x, y, w, h, size, **kw):
        write(s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame, lines, size, **kw)
    ds, m = a["ds"], a["measure"]
    s = page(title)
    s.shapes.title.top = Inches(2.5)
    write(s.shapes.title.text_frame, [title], 44, bold=True)
    box(s, [" · ".join(x for x in (author, f"{datetime.now():%d %B %Y}") if x)], .7, 4.2, 11.9, .6, 20, color=soft)
    s = page("The data")
    numbers = [t for t in a["tiles"] if t["kind"] == "number" and t.get("value") is not None][:4]
    for i, t in enumerate(numbers):
        box(s, [change.number(t["value"], t["percent"])], .7 + 3.05 * i, 2.1, 2.9, .9, 36, bold=True)
        box(s, [t["title"]], .7 + 3.05 * i, 2.9, 2.9, .5, 18, color=soft)
    box(s, [f"{ds.file_name}: {ds.rows:,} rows, {ds.columns} columns", f"Data quality score: {a['quality']['score']} out of 100",
            f"Question: what is related to {m.label}?"], .7, 4.2, 11.9, 2.2, 20, gap=10)
    # Charts whose difference was confirmed first; at most five, so the talk stays short.
    charts = [t for t in a["tiles"] if t["kind"] != "number" and t.get("data")]
    clear = {f"{m.label.capitalize()} by {f['column'].replace('_', ' ')}" for f in a["ranked"] if f["clear"]}
    charts.sort(key=lambda t: (t["kind"] != "line", t["title"] not in clear))
    for t in charts[:5]:
        data = [d for d in t["data"] if d["y"] is not None]
        s = page(t["title"])
        cd = CategoryChartData(number_format="0.0%" if t["percent"] else "#,##0" if max(abs(d["y"]) for d in data) >= 100 else "0.00")
        cd.categories = [_clean(d["x"][:7] if t["kind"] == "line" and d["x"].endswith("-01") else d["x"][:30]) for d in data]
        cd.add_series(_clean(t["y_label"].replace("_", " ")), [d["y"] for d in data])
        kind = {"line": XL_CHART_TYPE.LINE, "hbar": XL_CHART_TYPE.BAR_CLUSTERED, "bar": XL_CHART_TYPE.COLUMN_CLUSTERED}[t["kind"]]
        c = s.shapes.add_chart(kind, Inches(.7), Inches(1.6), Inches(11.9), Inches(4.7), cd).chart
        c.has_legend, c.has_title, c.font.size, c.font.color.rgb = False, False, Pt(14), soft
        plot, series = c.plots[0], c.plots[0].series[0]
        c.value_axis.major_gridlines.format.line.color.rgb = RGBColor(0xE7, 0xE7, 0xE7)
        c.value_axis.format.line.fill.background()
        if t["kind"] == "line":
            series.format.line.color.rgb, series.format.line.width, series.smooth = blue, Pt(2.5), False
            from pptx.enum.chart import XL_MARKER_STYLE
            series.marker.style = XL_MARKER_STYLE.NONE
        else:
            series.format.fill.solid()
            series.format.fill.fore_color.rgb = blue
            series.invert_if_negative = False
            plot.gap_width = 60
            if t["kind"] == "hbar":
                c.category_axis.reverse_order = True
                c.value_axis.visible, c.value_axis.has_major_gridlines = False, False
            if len(data) <= 12:
                plot.has_data_labels = True
                plot.data_labels.position, plot.data_labels.font.size = XL_LABEL_POSITION.OUTSIDE_END, Pt(14)
                plot.data_labels.font.color.rgb = ink
        c.value_axis.minimum_scale = 0 if min(d["y"] for d in data) >= 0 else None
        if t["kind"] == "hbar" and max(d["y"] for d in data) > 0:
            c.value_axis.maximum_scale = 1.15 * max(d["y"] for d in data)  # room for the labels
        if note := a["notes"].get(t["title"]):
            box(s, [note], .7, 6.45, 11.9, .7, 18, color=soft)
    if model:
        s = page(f"Predicting {model['target']}")
        best = next(x for x in model["models"] if x["model"] == model["best_model"])
        box(s, [f"Best model: {model['best_model']}", f"On unseen rows: {_metrics(dict(list(best['test_metrics'].items())[:5]))}",
                *([f"For comparison, {_baseline(model)}"] if _baseline(model) else []),
                "Most useful inputs: " + ", ".join(i["feature"].replace("_", " ") for i in model["feature_importance"][:4])], .7, 1.9, 11.9, 4, 22, gap=14)
    s = page("What the data shows")
    lines = [x if len(x) < 230 else x[:x.rfind(". ", 0, 230) + 1] or x[:230] for x in a["findings"]]
    box(s, [f"•  {x}" for x in lines[:5]], .7, 1.7, 11.9, 5, 18, gap=10)
    s = page("Limits and next steps")
    box(s, ["•  The results show association, not cause.", "•  They describe this data; other periods or groups may differ.",
            "•  Next: [write what you would study next]"], .7, 1.9, 11.9, 4, 22, gap=12)
    out = io.BytesIO()
    p.save(out)
    return out.getvalue()


# ------------------------------------------------------------------ viva questions

def viva(a: dict, title: str, model: dict | None) -> str:
    ds, m, q = a["ds"], a["measure"], a["quality"]
    clear = [f for f in a["ranked"] if f["clear"]]
    unclear = [f for f in a["ranked"] if not f["clear"]]
    qa: list[tuple[str, str]] = [
        ("Describe your data in one minute.", f"{ds.file_name} has {ds.rows:,} rows and {ds.columns} columns. I looked at {m.label}. " + a["findings"][0]),
        ("What was wrong with the data, and what did you do about it?",
         " ".join(f"{i['column'] or 'The table'}: {i['problem']}." for i in q["issues"][:3]) + " I reported these. Say here what you changed, if anything." if q["issues"]
         else "The checks for duplicates, missing values, outliers and inconsistent text found nothing serious."),
        ("Which column is most strongly related to your measure?",
         f"{clear[0]['column'].replace('_', ' ').capitalize()}: {clear[0]['effect_name']} {clear[0]['effect']}, a {clear[0]['effect_label']} effect. {a['notes'].get(m.label.capitalize() + ' by ' + clear[0]['column'].replace('_', ' '), '')}"
         if clear else f"None clearly. {len(a['ranked'])} columns were tested and no meaningful difference was found. That is also a result."),
        ("What does a p-value below 0.05 mean?", "If there were no real difference, a difference at least this big would appear in fewer than 5% of samples. It is not the probability that the result is wrong."),
        ("Why look at effect size as well?", f"With {ds.rows:,} rows, even tiny differences can get a small p-value. The effect size says whether the difference is big enough to matter."),
        ("You tested many columns. Is that a problem?", f"Yes: with {len(a['ranked'])} tests some would look significant by chance. The p-values were adjusted with the Benjamini-Hochberg method."),
        ("Does your result show a cause?", "No. The data was observed, not produced by an experiment. Another factor could explain both. A controlled experiment would be needed to claim a cause."),
    ]
    if unclear:
        qa.append(("Which column turned out not to matter?", f"{unclear[-1]['column'].replace('_', ' ').capitalize()}: the effect is negligible or not significant (adjusted p = {unclear[-1]['p_adjusted']:.3g})."))
    if m.average and explore.is_rate(m):
        qa.append((f"How is {m.label} calculated?", f"The number of rows where {m.name.removesuffix('_rate')} is true, divided by all rows. Groups are compared by their own rate, so different group sizes do not matter."))
    if a["changed"]:
        qa.append(("How did it change in the last period?", a["changed"]["verdict"]))
    if model:
        qa += [("Why did you choose this model?", f"{model['selection_reason']} On unseen rows it scored: {_metrics(model['best_metrics'])}."),
               ("How do you know the model is not just memorising?", "It is scored on rows kept out of training, and models are compared with cross-validation on the training rows only."),
               ("Is accuracy enough to judge it?", f"No. If one answer is much more common, always giving that answer already scores well. {_baseline(model)}".strip() + " Precision, recall and ROC AUC show more."),
               ("What does the model rely on most?", ", ".join(i["feature"].replace("_", " ") for i in model["feature_importance"][:4]) + ". This is measured by shuffling a column and seeing how much worse the model gets."),
               ("What is data leakage, and could you have it?", "Leakage is using information that would not exist when predicting. " + (f"I left out {', '.join(model['left_out'])}, because it repeats the answer. " if model["left_out"] else "") + "Check each input: would you know it on the day you predict?")]
    qa.append(("What would you do with more time?", "Collect data from another period or place and test whether the same pattern appears. [Add your own idea.]"))
    return f"# Viva preparation: {title}\n\nThe answers use the numbers in this project. Practise saying them in your own words.\n\n" + "\n\n".join(
        f"**{i}. {x}**\n\n{y}" for i, (x, y) in enumerate(qa, 1)) + "\n"


# ------------------------------------------------------------------ all together

def build(db: Session, ref: str, title: str | None = None, author: str = "", focus: str | None = None) -> tuple[str, bytes, dict]:
    """Returns (file name, zip bytes, what is inside)."""
    a = html_report.analyse(db, ref, focus)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(a["ds"].file_name).stem).strip("_") or "project"
    a["csv"] = f"{stem}.csv"
    title = (title or f"What is related to {a['measure'].label}?").strip()[:150]
    model = _model(db, a)
    df = pd.read_parquet(a["ds"].file_path)
    files = {
        "README.md": f"# {title}\n\n| File | What it is |\n|---|---|\n| analysis.ipynb | Runnable notebook: open in Jupyter, VS Code or Google Colab and choose Run all |\n"
                     f"| report.docx | Written report |\n| slides.pptx | Presentation with editable charts |\n| viva.md | Likely questions with answers |\n| report.html | Interactive report, opens in any browser |\n| {a['csv']} | The data |\n\n"
                     "Before you hand it in: run the notebook, write the parts in [square brackets] yourself, and follow your institution's rules on saying which tools you used.\n",
        "analysis.ipynb": notebook(a, title, author, model), "report.docx": report_docx(a, title, author, model),
        "slides.pptx": slides_pptx(a, title, author, model), "viva.md": viva(a, title, model), "report.html": html_report.page(a),
        a["csv"]: df.to_csv(index=False),
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            z.writestr(f"{stem}_project/{name}", content)
    return f"{stem}_project.zip", out.getvalue(), {"title": title, "contains": list(files), "findings": a["findings"],
                                                  **({"model": model["best_model"], "metrics": model["best_metrics"]} if model else {})}
