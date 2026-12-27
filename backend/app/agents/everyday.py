"""Plain-talk requests for the built-in mode: greetings, "tell me about this data", what a term means, first rows.

Each function returns text or a tool call, or None when the request is something else.
"""
from __future__ import annotations

import re

from sqlalchemy import select

from app.agents import stats_request
from app.database.models import Dataset, MlExperiment, TrainedModel
from app.ml import change, task_detection
from app.rag.embeddings import tokenize
from app.services import catalog, explore
from app.sql import subset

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
TERMS |= {
    r"anova|analysis of variance": "**ANOVA** (analysis of variance) tests whether the mean is the same in several groups. It compares the spread between groups with the spread inside them. It says that some group differs, not which.",
    r"t[- ]?tests?": "A **t-test** asks whether two means differ by more than chance would explain, or whether one mean differs from a given number.",
    r"chi[- ]?squared?(?: tests?)?": "A **chi-square test** asks whether two category columns are related. It compares the counts you see with the counts you would expect if they had nothing to do with each other.",
    r"confidence intervals?": "A **confidence interval** is a range for an unknown value, such as the true mean. If you repeated the study many times, 95% of the 95% intervals would hold it.",
    r"standard error": "The **standard error** is how far a sample mean typically is from the true mean: the standard deviation divided by the square root of n. More rows make it smaller.",
    r"skew(?:ness|ed data)?": "**Skewness** says whether one side has a longer tail. Above 0 the tail is on the high side, below 0 on the low side, and 0 is symmetric.",
    r"kurtosis": "**Kurtosis** says how heavy the tails are. Excess kurtosis is 0 for a normal distribution, and higher when extreme values are more common.",
    r"z[- ]?scores?": "A **z-score** is how many standard deviations a value lies from the mean: (value - mean) / standard deviation.",
    r"iqr|inter ?quartile range": "The **interquartile range** is Q3 minus Q1: the width of the middle half of the values. Extreme values do not affect it.",
    r"mean|averages?": "The **mean**, or average, is the sum divided by the count. A few extreme values can pull it far from a typical value.",
    r"mode": "The **mode** is the value that occurs most often. There can be more than one, or none.",
    r"normal distribution|bell curve": "A **normal distribution** is the symmetric bell shape. About 68% of values lie within 1 standard deviation of the mean, 95% within 2, and 99.7% within 3.",
    r"type (?:1|i|one) errors?": "A **type I error** is rejecting a null hypothesis that is true: a false alarm. At the 5% level it happens in 5% of such tests.",
    r"type (?:2|ii|two) errors?": "A **type II error** is not rejecting a null hypothesis that is false: a missed effect. Small samples make it more likely.",
    r"central limit theorem|clt": "The **central limit theorem** says that means of large random samples are close to normally distributed, even when the data are not.",
    r"decision trees?": "A **decision tree** asks one question about a row at a time, such as \"tenure under 12 months?\", until it reaches an answer. It is easy to read, but a deep one memorises the data. Say \"build a decision tree\" to see one for your data.",
    r"random forests?": "A **random forest** grows many decision trees, each on a random part of the rows and columns, and lets them vote. It is steadier than one tree, but you can no longer read it as simple rules.",
    r"(?:gradient )?boosting|xg ?boost": "**Gradient boosting** (XGBoost is a well-known version) builds small trees one after another, each correcting the mistakes of those before. It is often the most accurate choice for tables, and it overfits if it runs too long.",
    r"logistic regression": "**Logistic regression** adds up weighted inputs and turns the sum into a chance between 0 and 1. In spite of its name it is for yes/no questions. It is fast and a good first model.",
    r"linear regression": "**Linear regression** predicts a number as a weighted sum of the inputs: a straight line when there is one input. It misses curves unless you add them.",
    r"k[- ]?means": "**K-means** puts rows into k groups so that each row is close to the middle of its group. You choose k, and columns must be on the same scale.",
    r"silhouette(?: score)?": "The **silhouette score** says how clearly groups are apart, from -1 to 1. Below about 0.25 they overlap a lot.",
    r"confusion matrix": "A **confusion matrix** counts right and wrong answers for each class: true positives, false positives, false negatives and true negatives. Precision and recall are worked out from it.",
    r"feature importance": "**Feature importance** says how much worse a model gets when one column is shuffled. It shows what the model uses, not what causes the result.",
    r"baselines?(?: model)?": "A **baseline** is the simplest possible guess, such as always the most common answer. A model is only useful if it beats that.",
    r"train[- ]test split|test set|held[- ]out (?:data|rows)": "A **train-test split** keeps some rows aside, usually 20%, that the model never sees while learning. The score on those rows is the honest one.",
    r"r2|r[- ]squared|r²": "**R²** is the share of the ups and downs in a number that the model explains. 1 is perfect, 0 is no better than guessing the average, and it can be below 0.",
    r"mae|mean absolute error": "**MAE** is how far predictions are off on average, in the same unit as the thing predicted.",
    r"rmse|root mean squared? error": "**RMSE** is like MAE, but large misses count more. It is in the same unit as the thing predicted.",
    r"under ?fitting": "**Underfitting** is when a model is too simple to catch the pattern, so it does badly even on its training rows.",
    r"variance": "**Variance** is the average squared distance from the mean. Its square root is the standard deviation, which is easier to read because it is in the original unit.",
    r"percentiles?": "The 90th **percentile** is the value that 90% of rows are at or below. The 50th is the median.",
    r"null hypothesis": "The **null hypothesis** says there is no real difference or link. A test asks how surprising the data would be if that were true.",
    r"isolation forest": "An **isolation forest** splits the data at random and sees how fast each row ends up alone. Odd rows are separated in few steps.",
    r"supervised learning": "**Supervised learning** learns from rows where the answer is known, such as who left. **Unsupervised learning**, such as clustering, has no answers to learn from.",
    r"unsupervised learning": "**Unsupervised learning** looks for structure without known answers, such as groups of similar customers.",
    r"primary key": "A **primary key** is a column whose value is different in every row and never empty, such as an order id. Other tables point to it.",
    r"window functions?": "A **window function** works out a value from nearby rows without merging them, such as a running total or a rank inside each group: `SUM(x) OVER (ORDER BY day)`.",
}
_ASK = r"(?:what(?:'s| is| are| does)|explain|define|meaning of|matlab)"


def define(q: str) -> str | None:
    t = q.strip(" ?.!")
    if m := re.fullmatch(r"(?:what(?:'s| is) (?:the )?)?(?:difference|compare)(?: between)? (.+?) (?:and|vs\.?|or) (.+)|(?:compare )?(.+?) (?:vs\.?|versus) (.+)", t):
        pair = [define(f"what is {w.strip()}") for w in m.groups() if w]
        if all(pair):
            return "\n\n".join(pair)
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


def cannot(q: str, name: str, ds: Dataset) -> str | None:
    """A request for something this data does not allow, or that lacks one choice. Better said than answered with a row count."""
    cols = catalog.columns(ds)
    if re.search(r"\bforecast\w*|\bprojections?\b|\bpredict\w*\b.*\bnext (?:\w+ )?(?:day|week|month|quarter|year)", q) and not any(c["semantic_type"] == "datetime" for c in cols):
        return f"I cannot forecast from **{name}**: it has no date column, so there is no past to continue. Load data with a date on each row, or ask me to predict a column instead."
    if missing_part := stats_request.read(q, name, ds)[1] or plot_request(q, name, ds)[1]:
        return missing_part
    if (re.search(task_detection.MODEL, q) or _TREE.search(q)) and task_detection.pick_target(q, ds.profile) is None:
        fit = [c["name"] for c in cols if c["semantic_type"] in {"boolean", "numeric"} or c["semantic_type"] == "categorical" and c["unique"] <= 10]
        if fit:
            return (f"Which column should it predict? For **{name}** these would work: " + ", ".join(f"`{c}`" for c in fit[:6])
                    + f".\n\nSay for example \"train a model to predict {fit[0].replace('_', ' ')}\".")
    return None


_TREE = re.compile(r"\bdecision trees?\b|\btree\b.*\b(?:for|predict)\b")


def model_quality(db, q: str, ds: Dataset) -> str | None:
    """How good the last model on this data is, against the simplest guess."""
    if re.search(r"\b(?:how (?:good|accurate|reliable|sure)|accura\w+|trust|rely)\b.*\bforecast", q):
        last = db.scalars(select(MlExperiment).where(MlExperiment.dataset_id == ds.id, MlExperiment.task == "forecasting").order_by(MlExperiment.id.desc()).limit(1)).first()
        if last is None or "tests" not in last.details:
            return f"I have not made a forecast from **{ds.file_name}** yet. Say for example \"forecast revenue for the next 3 months\"."
        d = last.details
        return (f"The last forecast was for **{last.target}**. {d['selection_reason']}\n\nEach test went back in time, forecast {d['tested_ahead']} {d['grain']}s "
                "with only what was known then, and compared that with what happened. Further ahead the error is larger, and no test covers a change that never happened before.")
    if not re.search(r"\b(?:how (?:good|accurate|reliable|well|trustworthy)|accura\w+|trust|performance|score|which|why|best|baseline)\b.*\b(?:models?|predictions?|classifier)\b", q) \
            or re.search(task_detection.MODEL, q) or any(re.search(r"model|predict", c["name"], re.I) for c in catalog.columns(ds)):
        return None
    runs = [(e.created_at, e.target, e.model_name, e.task, e.metrics, e.details, [{**m["test_metrics"], "model": m["model"]} for m in e.details.get("models", [])],
             e.details.get("selection_reason", "")) for e in db.scalars(select(MlExperiment).where(
                 MlExperiment.dataset_id == ds.id, MlExperiment.task.in_(["classification", "regression"])).order_by(MlExperiment.id.desc()).limit(1))]
    runs += [(m.created_at, m.target, m.algorithm, m.task, m.metrics, m.card, m.card.get("leaderboard", []), m.card.get("why", ""))
             for m in db.scalars(select(TrainedModel).where(TrainedModel.dataset_id == ds.id).order_by(TrainedModel.id.desc()).limit(1))]
    if not runs:
        return f"I have not trained a model on **{ds.file_name}** yet. Say for example \"train a model\" or \"predict\" and the name of a column."
    _, target, algorithm, task, m, info, board, why = max(runs, key=lambda r: r[0].replace(tzinfo=None))
    base = next((b for b in board if b["model"].startswith("Baseline")), {})
    rows = f"{info['test_rows']:,} rows" if info.get("test_rows") else "rows"
    out = [f"The last model on **{ds.file_name}** predicts `{target}` ({algorithm}). It was tested on {rows} it had not seen."]
    if task == "regression":
        out.append(f"- It is off by {_n(m['mae'])} on average" + (f". Always guessing the average is off by {_n(base['mae'])}." if base.get("mae") is not None else "."))
        out.append(f"- R² is {m['r2']:.2f}: 1 is perfect and 0 is no better than the average.")
    else:
        out.append(f"- It is right for {m['accuracy']:.0%} of them" + (f". Always giving the most common answer is right for {base['accuracy']:.0%}." if base.get("accuracy") is not None else "."))
        if yes := info.get("positive_class"):
            out.append(f"- Of the rows that really were {target} = {yes}, it found {m['recall']:.0%}. Of those it flagged, {m['precision']:.0%} were.")
        if m.get("roc_auc") is not None:
            out.append(f"- ROC AUC is {m['roc_auc']:.2f}: 0.5 is guessing and 1 is perfect.")
    if info.get("giveaway"):
        out.append(f"\n**Check this first:** {info['giveaway']['text']}")
    return "\n".join(out) + (f"\n\n{why}" if why else "")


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


_TYPE_WORDS = {"numeric": "number", "datetime": "date", "boolean": "yes/no", "categorical": "category", "identifier": "ID", "text": "text"}


def structure(q: str, name: str, ds: Dataset) -> str | None:
    """Shape, column names and types, as df.shape and df.info() give them."""
    if not re.search(r"\bhow many (?:rows and columns|columns(?: and rows)?|features|variables)\b|\b(?:shape|size|dimensions?|schema|structure) of (?:the |my |this )?(?:data|dataset|table|file)\b"
                     r"|\b(?:data ?types?|dtypes?)\b|\b(?:list|show|what are)(?: me)?(?: all)?(?: the)? (?:columns?|column names|features)\b|\b(?:what|which) columns (?:are|do|does|is)\b(?!.*\b(?:missing|empty|correlat|relat|affect|drive|important))", q):
        return None
    cols = catalog.columns(ds)
    lines = "\n".join(f"| {c['name']} | {_TYPE_WORDS.get(c['semantic_type'], c['semantic_type'])} | {c.get('missing') or 0:,} | {c.get('unique') or 0:,} |" for c in cols[:60])
    return f"**{name}** has {ds.rows:,} rows and {ds.columns} columns.\n\n| Column | Type | Missing | Different values |\n|---|---|---|---|\n{lines}"


_LOW = r"cheapest|smallest|lowest|bottom|least expensive"
_HIGH = r"most expensive|largest|biggest|highest|costliest|most valuable|top"
_SORTED = re.compile(r"^(?:show |list )?(?:me )?(?:the )?(?:data |rows |table |dataset )?(?:sort|sorted|order|ordered|arrange|arranged)(?: the| my)?(?: data| rows| table| dataset)? (?:by|on) (?P<col>[\w ]+?)(?:,? (?:in )?(?P<way>asc\w*|desc\w*|high\w* (?:to low\w*|first)|low\w* (?:to high\w*|first)|largest first|smallest first)(?: order)?)?$")
_BY = re.compile(rf"\b(?P<way>{_HIGH}|{_LOW}) (?P<n>\d+)? ?(?:rows|records|entries|lines) (?:by|on|with|for)(?: the)?(?: highest| lowest)? (?P<col>[\w ]+)$")
_BIG = re.compile(rf"^(?:show|list|give|find|get|what are|which are|which were)?(?: me)? ?(?:the |our )?(?:(?P<a>\d+) (?P<way>{_HIGH}|{_LOW})|(?P<way2>{_HIGH}|{_LOW}) (?P<b>\d+)) (?:orders|transactions|sales|purchases|bills)$")


def rows_wanted(q: str, name: str, ds: Dataset) -> str | None:
    """"Top 10 rows by quantity", "sort by price descending", "the 5 most expensive orders": rows in order, not a total."""
    from app.rag.chunking import column_roles, infer_metrics
    q = q.strip(" ?.!")
    cols = catalog.columns(ds)
    if m := _SORTED.match(q) or _BY.search(q):
        col = next((c["name"] for c in cols if c["name"].lower().replace("_", " ") == m["col"].strip().replace("_", " ")), None)
        if not col:
            return None
        way, sized = m["way"] or "", "n" in m.groupdict()
        low = bool(re.match(_LOW, way)) if sized else not re.match(r"desc|high|largest", way)
        n = min(int(m["n"] or 10), 50) if sized else 20
        return f'SELECT * FROM {name} WHERE "{col}" IS NOT NULL ORDER BY "{col}" {"ASC" if low else "DESC"} LIMIT {n}'
    if m := _BIG.match(q):
        worth = next((x["sql"] for x in infer_metrics(name, cols) if x["name"] == "revenue"), "")
        order = next((c for c in cols if c["name"] == column_roles(cols).get("order")), None)
        if worth.startswith("SUM(") and order and order.get("unique") == ds.rows:
            low = re.fullmatch(_LOW, m["way"] or m["way2"])
            return f"SELECT *, ROUND({worth[4:-1]}, 2) AS order_value FROM {name} ORDER BY order_value {'ASC' if low else 'DESC'} NULLS LAST LIMIT {min(int(m['a'] or m['b']), 50)}"
    return None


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


def columns_in(q: str, cols: list[dict], types: set[str]) -> list[str]:
    """Columns the question names, in its order. One word is enough when only one column has it: "tenure" is tenure_months."""
    usable = [c["name"] for c in cols if c["semantic_type"] in types]
    words = [w.rstrip("s") for w in tokenize(q)]
    parts = {n: [w.rstrip("s") for w in tokenize(n)] for n in usable}
    same = lambda w, p: w == p or len(p) >= 5 and w.startswith(p) and len(w) - len(p) <= 3  # noqa: E731  churned -> churn
    found: dict[str, int] = {}
    taken: set[int] = set()
    for n in sorted(usable, key=lambda n: -len(parts[n])):
        for i in range(len(words) - len(parts[n]) + 1):
            span = set(range(i, i + len(parts[n])))
            if parts[n] and not span & taken and all(same(words[i + j], p) for j, p in enumerate(parts[n])):
                found[n] = i
                taken |= span
                break
    for i, w in enumerate(words):
        owners = [n for n in usable if len(w) >= 4 and w in parts[n]]
        if i not in taken and len(owners) == 1 and owners[0] not in found:
            found[owners[0]] = i
    return sorted(found, key=found.get)


_NUMBERS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
_KINDS = (("correlation", re.compile(r"\bcorrelation (?:matrix|table|plot|chart|heat ?map)\b|\bheat ?map\b|\b(?:show|find|all|list|what are)\b.*\bcorrelations\b|^correlations?$")),
          ("scatter", re.compile(r"\bscatter(?:[- ]?plot|[- ]?graph| chart| diagram)?\b|\bplot\b.*\b(?:vs\.?|versus|against)\b")),
          ("box", re.compile(r"\bbox(?:[- ]?plots?| and whiskers?(?: plot)?| chart)\b|\boutliers?\b|\bextreme values\b")),
          ("histogram", re.compile(r"\bhistogram\b|\b(?:frequency )?distribution\b|\bhow (?:is|are) .* (?:distributed|spread)\b")))


def _with(args: dict, q: str, name: str, ds: Dataset, skip: set[str] = frozenset()) -> dict:
    """Adds the filter the question names, so that it is never dropped silently."""
    where, _ = subset.only_rows(q, name, ds.profile, skip)
    return {**args, "where": where} if where else args


def plot_request(q: str, name: str, ds: Dataset) -> tuple[dict | None, str | None]:
    """(arguments for the plot tool, or None; what is missing, or None)."""
    kind = next((k for k, pattern in _KINDS if pattern.search(q)), None)
    if kind is None:
        return None, None
    cols = catalog.columns(ds)
    args = _with({"dataset": name, "kind": kind}, q, name, ds)
    used = args.get("where", "")
    said = columns_in(q, cols, {"numeric", "categorical", "boolean"})
    numeric = [c["name"] for c in cols if c["semantic_type"] == "numeric"]
    numbers = [c for c in said if c in numeric and c not in used]
    groups = [c for c in said if c not in numeric and c not in used and re.search(r"\b(?:by|per|for each|across|between|in each)\b", q)]
    example = lambda k: " and ".join(f"`{c}`" for c in numeric[:k])  # noqa: E731
    if kind == "correlation":
        return (args, None) if len(numeric) > 1 else (None, f"**{name}** has fewer than two number columns, so there is nothing to correlate.")
    if kind == "scatter":
        if len(numbers) == 2:
            return {**args, "x": numbers[0], "y": numbers[1]}, None
        return None, "Name two number columns for a scatter plot" + (f", such as {example(2)}." if len(numeric) > 1 else f", but **{name}** does not have two.")
    if len(numbers) == 1:
        if groups:
            return {**args, "kind": "box", "x": numbers[0], "by": groups[0]}, None
        return {**args, "x": numbers[0]}, None
    if numbers or said or re.search(r"\boutliers?|distribut|spread|extreme", q) or not numeric:
        return None, None  # the other routes know more: outliers in all columns, or counts of a category
    return None, f"Which column should I plot? For example {example(1)}."


def route(q: str, name: str, ds: Dataset) -> tuple[str, dict] | None:
    """Requests that go to the newer tools."""
    cols = catalog.columns(ds)
    if found := stats_request.read(q, name, ds)[0]:
        return found
    if (wanted := plot_request(q, name, ds)[0]) is not None:
        return "plot", wanted
    if re.search(r"\b(?:anomal\w+|unusual|outliers?|suspicious|strange|abnormal|weird)\b", q) and any(c["semantic_type"] == "numeric" for c in cols) \
            and not re.search(r"\bhow many\b|\bwhy\b", q):
        numbers = columns_in(q, cols, {"numeric"})
        args = _with({"dataset": name}, q, name, ds)
        numbers = [c for c in numbers if c not in args.get("where", "")]
        return "find_anomalies", {**args, **({"features": numbers} if numbers else {})}
    if ordered := rows_wanted(q, name, ds):
        return "run_sql", {"sql": ordered}
    if m := re.search(r"\b(?:first|top|show|sample|preview)\s+(?:me\s+)?(?:the\s+)?(?:first\s+)?(\d+)?\s*(?:rows|records|lines|entries)\b", q):
        return "run_sql", {"sql": f"SELECT * FROM {name} LIMIT {min(int(m[1] or 10), 50)}"}
    if _TREE.search(q) and (goal := task_detection.pick_target(q, ds.profile)):
        return "decision_tree", _with({"dataset": name, "target": goal}, q, name, ds, {goal})
    who = named(q, name, cols)
    flag = next((c["name"] for c in cols if c["semantic_type"] in {"boolean"} and explore.TARGET.search(c["name"])
                 and (c["name"] in who or f"{c['name']}_rate" in who or c["name"] == "churn" and re.search(r"\b(leave|leaving|churn\w*|quit|cancel)", q))), None)
    if flag and re.search(r"\b(who|which|list|show|find)\b.*\b(likely|risk|going|about) ?(to|of)?\b|\bat risk\b", q) and not re.search(r"\brate\b", q):
        return "rank_at_risk", _with({"dataset": name, "target": flag}, q, name, ds, {flag})
    if re.search(r"\bwhat (?:drives?|affects?|influences?|causes?|impacts?)\b|\b(?:drivers?|factors?|reasons?) (?:of|behind|for)\b|\bhow (?:(?:to|can i|do i|can we|do we) )?(?:reduce|lower|increase|improve|raise|grow)\b|\b(?:reduce|lower|increase|improve|grow)\b.*\bhow\b", q):
        if flag:
            return "find_drivers", {"dataset": name, "measure": f"{flag}_rate"}
        if who:
            return "find_drivers", {"dataset": name, "measure": who[0]}
    if len(who) < 2 and re.search(r"\bsignificant|\bdiffer", q):
        who = columns_in(q, cols, {"numeric", "categorical", "boolean"})
    if len(who) >= 2 and re.search(r"\b(correlat\w*|affects?|impacts?|influences?|depends?|related|relationship|relation|link|significant\w*|differ\w*|statistical\w*)\b", q) \
            and not re.search(r"\bdatasets?|tables?|files?\b", q):
        return "test_relationship", _with({"dataset": name, "a": who[0], "b": who[1]}, q, name, ds, {w.removesuffix("_rate") for w in who[:2]})
    if re.search(r"\b(segments?|cluster\w*|personas?)\b|\bgroup similar\b", q) and not re.search(r"\b(by|per|each|which) (?:customer )?segments?\b", q) \
            and not any("segment" in w or "cluster" in w for w in who if re.search(rf"\b{re.escape(w.replace('_', ' '))}\b", q)):
        args = _with({"dataset": name}, q, name, ds)
        if m := re.search(r"\b(?:by|using|based on|on)\b(.*)", q):
            if chosen := [c for c in columns_in(m[1], cols, {"numeric", "categorical", "boolean"}) if c not in args.get("where", "")]:
                args["features"] = chosen
        if m := re.search(rf"\b(\d+|{'|'.join(_NUMBERS)}) (?:\w+ )?(?:segments?|clusters?|groups?|personas?)\b", q):
            args["segments"] = min(max(int(m[1]) if m[1].isdigit() else _NUMBERS[m[1]], 2), 12)
        return "segment_rows", args
    return None


def say(tool: str, r: dict) -> str | None:
    """The result in words."""
    if kept := r.get("only_rows_where"):
        text = say(tool, {k: v for k, v in r.items() if k != "only_rows_where"})
        return text and f"*Only rows where {kept}.*\n\n{text}"
    if tool in {"plot", "describe_numbers", "statistical_test"}:
        return r["summary"]
    if tool == "find_anomalies":
        rows = "\n".join(f"- Row {x['row'] + 1}: {'; '.join(x['reasons'])}" for x in r["examples"][:5] if x["reasons"])
        return (f"{r['unusual_rows']:,} of {r['rows_scanned']:,} rows are the most unusual, and {r['confirmed_by_second_method']:,} of them are confirmed by a second method."
                + (f" The first ones:\n\n{rows}" if rows else "") + "\n\nI look for the most unusual 1% of rows, so there are always some. Unusual does not mean wrong.")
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
    if tool == "decision_tree":
        s, number = r["score"], r["task"] == "regression"
        lines = [f"- If {' and '.join(x['when']) or 'nothing else is known'}: " + (f"{_n(x['value'])} on average" if number else f"{x['share']:.0%} {r['target']} = {x['value']}")
                 + f" ({x['rows']:,} rows)" for x in r["rules"]]
        if number:
            score = f"it is off by {_n(s['mae'])} on average, against {_n(s['mae_of_the_average'])} when always guessing the average"
        else:
            score = f"it is right for {s['accuracy']:.0%}, against {s['always_the_usual_answer']:.0%} when always answering {s['usual_answer']}" + (
                f". ROC AUC is {s['roc_auc']:.2f} (0.5 is guessing, 1 is perfect)" if s.get("roc_auc") is not None else "")
        out = f"A decision tree for **{r['target']}**, as rules:\n\n" + "\n".join(lines) + f"\n\nOn {r['test_rows']:,} rows it had not seen, {score}."
        if s["mae"] > 0.9 * s["mae_of_the_average"] if number else s.get("roc_auc", 1) < 0.6:
            out += f" That is hardly better than guessing: these columns say little about {r['target']}, so do not rely on the rules."
        if r["left_out"]:
            out += f"\n\nI left out {' and '.join(r['left_out']['columns'])}: {r['left_out']['why']}, so the tree would only repeat that."
        return out + "\n\nThe rules describe your data. They do not show what causes the result."
    if tool == "segment_rows":
        return f"I found {len(r['segments'])} segments:\n\n" + "\n".join(
            f"- **Segment {s['cluster']}** ({s['share_pct']}%): {s['label']}" for s in r["segments"]) + (f"\n\n{r['note']}" if r.get("note") else "")
    return None
