"""Practice on your own data: exercises made from a dataset, checked by running them.

An exercise is fully determined by (dataset, skill, level, seed), so nothing secret is stored or
sent: the server rebuilds it to check an answer. SQL is graded by comparing results, not text, so
any correct query passes. The next exercise depends on what the person has shown they can do.
"""
from __future__ import annotations

import math
import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import permutations
from pathlib import Path

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import Dataset, PracticeAttempt
from app.services import catalog, data_engine


@dataclass
class Exercise:
    skill: str
    level: int
    seed: int
    prompt: str
    lesson: str                       # the idea, shown before trying
    hints: list[str]
    solution: str                     # SQL, or the right option for a choice question
    why: str                          # shown with the solution
    kind: str = "sql"                 # sql | choice
    options: list[str] = field(default_factory=list)
    ordered: bool = False

    @property
    def id(self) -> str:
        return f"{self.skill}-{self.level}-{self.seed}"


@dataclass(frozen=True)
class Table:
    name: str
    path: Path
    columns: list[dict]
    rows: int

    def of(self, *types: str, most: int = 10 ** 9, least: int = 1) -> list[dict]:
        return [c for c in self.columns if c["semantic_type"] in types and least <= c["unique"] <= most]

    @property
    def numbers(self) -> list[dict]:
        return [c for c in self.of("numeric") if c.get("min") is not None and c["max"] > c["min"]]

    @property
    def groups(self) -> list[dict]:
        return self.of("categorical", "boolean", least=2, most=30)

    @property
    def dates(self) -> list[dict]:
        return [c for c in self.of("datetime") if c.get("min") and c["min"][:7] != c["max"][:7]]


class NotPossible(Exception):
    """This dataset has no columns for the skill."""


def _need(items: list) -> list:
    if not items:
        raise NotPossible
    return items


words = lambda name: name.replace("_", " ")  # noqa: E731


def _literal(v) -> str:
    return str(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v).lower() if isinstance(v, bool) else "'" + str(v).replace("'", "''") + "'"


def _nice(c: dict, share: float) -> float:
    raw = c["min"] + share * (c["max"] - c["min"])
    mean = c.get("median") or raw
    raw = (raw + mean) / 2  # stay near the bulk of the data
    if c["dtype"].startswith(("int", "Int", "uint")):
        return round(raw)
    digits = max(0, 1 - math.floor(math.log10(abs(raw)))) if raw else 0
    v = round(raw, min(digits, 3))
    return int(v) if float(v).is_integer() else v


# ------------------------------------------------------------------ the skills

def _filter(t: Table, r: random.Random, level: int) -> dict:
    c = r.choice(_need(t.groups))
    v = r.choice(c["top_values"][:4])["value"]
    if level == 1:
        return dict(prompt=f"How many rows have {words(c['name'])} equal to {v}?",
                    solution=f"SELECT COUNT(*)\nFROM {t.name}\nWHERE {c['name']} = {_literal(v)}",
                    hints=["Count rows with COUNT(*).", "Keep only the rows you want with WHERE.", f"WHERE {c['name']} = {_literal(v)}"],
                    why="WHERE keeps the matching rows first; COUNT(*) then counts what is left.")
    n = r.choice(_need(t.numbers))
    cut = _nice(n, r.uniform(.2, .6))
    joiner, text = ("AND", "and") if level == 2 else ("OR", "or")
    return dict(prompt=f"How many rows have {words(c['name'])} equal to {v} {text} {words(n['name'])} above {cut}?",
                solution=f"SELECT COUNT(*)\nFROM {t.name}\nWHERE {c['name']} = {_literal(v)} {joiner} {n['name']} > {cut}",
                hints=["You need two conditions in WHERE.", f"Join them with {joiner}.", f"{n['name']} > {cut}"],
                why=f"With {joiner}, a row counts when {'both conditions are' if joiner == 'AND' else 'at least one condition is'} true.")


def _aggregate(t: Table, r: random.Random, level: int) -> dict:
    n = r.choice(_need(t.numbers))
    fn, name = r.choice([("AVG", "average"), ("MAX", "highest"), ("MIN", "lowest")])
    if level == 1:
        return dict(prompt=f"What is the {name} {words(n['name'])}?", solution=f"SELECT {fn}({n['name']})\nFROM {t.name}",
                    hints=[f"SQL has a function for the {name} value.", f"The function is {fn}.", f"{fn}({n['name']})"],
                    why=f"{fn} turns a whole column into one number. Empty values are skipped.")
    if level == 2:
        return dict(prompt=f"Show the lowest, average and highest {words(n['name'])}, in that order, in one row.",
                    solution=f"SELECT MIN({n['name']}), AVG({n['name']}), MAX({n['name']})\nFROM {t.name}",
                    hints=["One SELECT can hold several functions.", "Separate them with commas.", f"MIN({n['name']}), AVG({n['name']}), ..."],
                    why="Each function reads the same rows, so one query gives all three.")
    c = r.choice(_need(t.groups))
    v = r.choice(c["top_values"][:4])["value"]
    return dict(prompt=f"What is the {name} {words(n['name'])} among rows where {words(c['name'])} is {v}, and how many such rows are there? Two columns: the {name} value, then the count.",
                solution=f"SELECT {fn}({n['name']}), COUNT(*)\nFROM {t.name}\nWHERE {c['name']} = {_literal(v)}",
                hints=["Filter first, then calculate.", f"SELECT {fn}({n['name']}), COUNT(*)", f"WHERE {c['name']} = {_literal(v)}"],
                why="WHERE runs before the functions, so both numbers describe the same filtered rows. Always look at the count next to an average.")


def _group(t: Table, r: random.Random, level: int) -> dict:
    c = r.choice(_need(t.groups))
    if level == 1:
        return dict(prompt=f"How many rows are there for each {words(c['name'])}? Two columns: {c['name']}, then the count.",
                    solution=f"SELECT {c['name']}, COUNT(*)\nFROM {t.name}\nGROUP BY {c['name']}",
                    hints=["“For each” means GROUP BY.", f"GROUP BY {c['name']}", f"SELECT {c['name']}, COUNT(*)"],
                    why="GROUP BY makes one pile of rows per value, and COUNT(*) counts each pile.")
    n = r.choice(_need(t.numbers))
    if level == 2:
        return dict(prompt=f"What is the average {words(n['name'])} for each {words(c['name'])}, highest first? Two columns: {c['name']}, then the average.",
                    solution=f"SELECT {c['name']}, AVG({n['name']}) AS average\nFROM {t.name}\nGROUP BY {c['name']}\nORDER BY average DESC", ordered=True,
                    hints=[f"Group by {c['name']}.", "Give the average a name with AS, so you can sort by it.", "ORDER BY average DESC"],
                    why="ORDER BY runs last, so it can use the name given to the average. DESC means highest first.")
    d = r.choice(_need([g for g in t.groups if g["name"] != c["name"]]))
    return dict(prompt=f"How many rows are there for each combination of {words(c['name'])} and {words(d['name'])}? Three columns: {c['name']}, {d['name']}, count.",
                solution=f"SELECT {c['name']}, {d['name']}, COUNT(*)\nFROM {t.name}\nGROUP BY {c['name']}, {d['name']}",
                hints=["GROUP BY can take two columns.", f"GROUP BY {c['name']}, {d['name']}", "Every column that is not inside a function must be in GROUP BY."],
                why="Grouping by two columns makes one pile per pair of values that occurs in the data.")


def _having(t: Table, r: random.Random, level: int) -> dict:
    c = r.choice(_need([g for g in t.groups if g["unique"] >= 3]))
    counts = sorted((v["count"] for v in c["top_values"]), reverse=True)
    cut = (counts[len(counts) // 2] + counts[len(counts) // 2 - 1]) // 2
    if level == 1:
        k = min(3, c["unique"] - 1)
        return dict(prompt=f"Which {k} values of {words(c['name'])} have the most rows? Two columns: {c['name']}, then the count, largest first.",
                    solution=f"SELECT {c['name']}, COUNT(*) AS n\nFROM {t.name}\nGROUP BY {c['name']}\nORDER BY n DESC\nLIMIT {k}", ordered=True,
                    hints=["Count the rows for each value first.", "Sort by the count, largest first.", f"LIMIT {k} keeps the first {k} rows."],
                    why="“Top N” is always the same recipe: group, sort descending, limit.")
    if level == 2:
        return dict(prompt=f"Which values of {words(c['name'])} have more than {cut} rows? Two columns: {c['name']}, then the count.",
                    solution=f"SELECT {c['name']}, COUNT(*)\nFROM {t.name}\nGROUP BY {c['name']}\nHAVING COUNT(*) > {cut}",
                    hints=["WHERE cannot see the counts, because it runs before grouping.", "HAVING filters groups.", f"HAVING COUNT(*) > {cut}"],
                    why="WHERE filters rows before grouping. HAVING filters the groups afterwards.")
    n = r.choice(_need(t.numbers))
    return dict(prompt=f"For which values of {words(c['name'])} is the average {words(n['name'])} above the average of the whole table? Two columns: {c['name']}, then its average.",
                solution=f"SELECT {c['name']}, AVG({n['name']})\nFROM {t.name}\nGROUP BY {c['name']}\nHAVING AVG({n['name']}) > (SELECT AVG({n['name']}) FROM {t.name})",
                hints=["You need the overall average inside the condition.", "A query in brackets can be used as a number.", f"HAVING AVG({n['name']}) > (SELECT AVG(...) FROM {t.name})"],
                why="The query in brackets runs on its own and gives one number, which every group is compared with.")


def _dates(t: Table, r: random.Random, level: int) -> dict:
    d = r.choice(_need(t.dates))
    years = list(range(int(d["min"][:4]), int(d["max"][:4]) + 1))
    y = r.choice(years)
    if level == 1:
        return dict(prompt=f"How many rows have {words(d['name'])} in {y}?", solution=f"SELECT COUNT(*)\nFROM {t.name}\nWHERE YEAR({d['name']}) = {y}",
                    hints=["You can take the year out of a date.", f"YEAR({d['name']})", f"WHERE YEAR({d['name']}) = {y}"],
                    why=f"YEAR() gives the year as a number. A range works too: >= '{y}-01-01' AND < '{y + 1}-01-01'.")
    if level == 2:
        return dict(prompt=f"How many rows are there in each month, oldest first? Two columns: the first day of the month, then the count.",
                    solution=f"SELECT DATE_TRUNC('month', {d['name']}) AS month, COUNT(*)\nFROM {t.name}\nWHERE {d['name']} IS NOT NULL\nGROUP BY month\nORDER BY month", ordered=True,
                    hints=["Every date in a month must become the same value.", f"DATE_TRUNC('month', {d['name']})", "Group and sort by that value."],
                    why="DATE_TRUNC cuts a date back to the start of its month, so all days of one month land in one group.")
    n = r.choice(_need(t.numbers))
    return dict(prompt=f"For each month, show the total {words(n['name'])} and the total of the month before. Three columns: month, total, previous total. Oldest first.",
                solution=f"WITH m AS (\n  SELECT DATE_TRUNC('month', {d['name']}) AS month, SUM({n['name']}) AS total\n  FROM {t.name}\n  WHERE {d['name']} IS NOT NULL\n  GROUP BY 1\n)\n"
                         "SELECT month, total, LAG(total) OVER (ORDER BY month)\nFROM m\nORDER BY month", ordered=True,
                hints=["First make a table of monthly totals with WITH.", "LAG looks at the row before.", "LAG(total) OVER (ORDER BY month)"],
                why="A window function can see neighbouring rows without grouping them away. The first month has no previous one, so it is empty.")


def _shares(t: Table, r: random.Random, level: int) -> dict:
    c = r.choice(_need(t.groups))
    v = r.choice(c["top_values"][:3])["value"]
    if level == 1:
        return dict(prompt=f"What percentage of all rows have {words(c['name'])} equal to {v}? Give a number from 0 to 100.",
                    solution=f"SELECT 100.0 * COUNT(*) FILTER (WHERE {c['name']} = {_literal(v)}) / COUNT(*)\nFROM {t.name}",
                    hints=["Do not use WHERE: you still need all rows for the total.", "COUNT(*) FILTER (WHERE ...) counts only some rows.", "100.0 * part / whole"],
                    why="A WHERE would remove the other rows, and the answer would always be 100%.")
    if level == 2:
        return dict(prompt=f"What percentage of rows does each {words(c['name'])} have? Two columns: {c['name']}, then the percentage from 0 to 100.",
                    solution=f"SELECT {c['name']}, 100.0 * COUNT(*) / SUM(COUNT(*)) OVER ()\nFROM {t.name}\nGROUP BY {c['name']}",
                    hints=["You need each group's count and the total of all groups.", "SUM(COUNT(*)) OVER () adds up the group counts.", "100.0 * COUNT(*) / SUM(COUNT(*)) OVER ()"],
                    why="OVER () looks at all groups at once, so every row can be divided by the same total.")
    d = r.choice(_need([g for g in t.groups if g["name"] != c["name"] and g["unique"] <= 12]))
    return dict(prompt=f"Within each {words(d['name'])}, what percentage of rows have {words(c['name'])} equal to {v}? Two columns: {d['name']}, then the percentage from 0 to 100.",
                solution=f"SELECT {d['name']}, 100.0 * COUNT(*) FILTER (WHERE {c['name']} = {_literal(v)}) / COUNT(*)\nFROM {t.name}\nGROUP BY {d['name']}",
                hints=[f"One percentage per {words(d['name'])}: group by it.", "The whole is now the group, not the table.", f"COUNT(*) FILTER (WHERE {c['name']} = {_literal(v)}) / COUNT(*)"],
                why="This is a rate per group, such as a conversion or churn rate. It is fair to compare groups of different sizes with it.")


def _choice(r: random.Random, right: str, wrong: list[str], **kw) -> dict:
    options = [right, *wrong]
    r.shuffle(options)
    return dict(kind="choice", solution=right, options=options, **kw)


def _statistics(t: Table, r: random.Random, level: int) -> dict:
    df = pd.read_parquet(t.path)
    if level == 1:
        n = r.choice(_need([c for c in t.numbers if c.get("std")]))
        mean, median, std = n["mean"], n["median"], n["std"]
        gap = (mean - median) / std
        right = ("A few very large values pull the average up" if gap > .1 else "A few very small values pull the average down" if gap < -.1
                 else "The values are spread fairly evenly around the middle")
        return _choice(r, right, [x for x in ("A few very large values pull the average up", "A few very small values pull the average down",
                                              "The values are spread fairly evenly around the middle") if x != right] + ["The column must contain errors"],
                       prompt=f"In your data, {words(n['name'])} has average {mean:,.2f} and median {median:,.2f} (standard deviation {std:,.2f}). What does that suggest?",
                       hints=["The median is the middle value; extreme values barely move it.", "Compare the gap between them with the standard deviation."],
                       why=f"The gap is {abs(gap):.2f} standard deviations. The average follows extreme values, the median does not. When they differ much, report the median.")
    if level == 2:
        pairs = [(a["name"], b["name"], float(df[a["name"]].astype(float).corr(df[b["name"]].astype(float)))) for i, a in enumerate(t.numbers) for b in t.numbers[i + 1:]]
        a, b, x = r.choice(_need([p for p in pairs if not math.isnan(p[2]) and not .25 < abs(p[2]) < .35 and not .65 < abs(p[2]) < .72]))
        up = "rise together" if x > 0 else "move in opposite directions"
        right = f"They tend to {up}, strongly" if abs(x) >= .7 else f"They tend to {up}, but there is a lot of scatter" if abs(x) >= .3 else "There is little or no straight-line relationship"
        wrong = [f"{words(a).capitalize()} causes {words(b)}", f"They tend to {'move in opposite directions' if x > 0 else 'rise together'}, strongly",
                 "There is little or no straight-line relationship" if abs(x) >= .3 else "They tend to rise together, strongly" if x <= 0 else "Knowing one gives you the other exactly"]
        return _choice(r, right, list(dict.fromkeys(wrong)), prompt=f"The correlation between {words(a)} and {words(b)} in your data is {x:.2f}. What can you say?",
                       hints=["The sign gives the direction, the size gives the strength.", "Correlation never proves a cause."],
                       why="Near 0 means no straight-line pattern, near 1 or -1 a tight one. A common third factor can create a correlation, so it does not show a cause.")
    from app.ml.statistics import compare_groups
    g, n = r.choice(_need([c for c in t.groups if c["unique"] <= 6])), r.choice(_need(t.numbers))
    try:
        res = compare_groups(df, n["name"], g["name"])
    except ValueError as exc:
        raise NotPossible from exc
    p = "less than 0.0001" if res["p_value"] < 1e-4 else f"{res['p_value']:.4f}"
    size = res["effect_label"]
    right = ("No clear evidence of a difference" if not res["significant"] else
             "A real difference, but too small to matter much" if size == "negligible" else f"A real difference of {size} size")
    wrong = [w for w in ("No clear evidence of a difference", "A real difference, but too small to matter much",
                         f"A real difference of {'large' if size != 'large' else 'small'} size", f"{words(g['name']).capitalize()} causes the difference") if w != right][:3]
    return _choice(r, right, wrong, prompt=f"You test whether {words(n['name'])} differs between {words(g['name'])} groups. The p-value is {p} and the effect size "
                   f"({res['effect_name']}) is {res['effect_size']}, which counts as {size}. What is the best conclusion?",
                   hints=["The p-value says whether there is a difference.", "The effect size says whether it matters."],
                   why="With many rows even tiny differences get a small p-value, so always read the effect size too. Neither shows a cause.")


def _models(t: Table, r: random.Random, level: int) -> dict:
    flag = r.choice(_need([c for c in t.of("boolean") if len(c.get("top_values", [])) == 2]))
    big, small = flag["top_values"]
    share = 100 * big["count"] / (big["count"] + small["count"])
    if level == 1:
        return _choice(r, f"{share:.1f}%", [f"{100 - share:.1f}%", "50.0%", "0.0%"] if abs(share - 50) > 1 else ["0.0%", "100.0%", "25.0%"],
                       prompt=f"In your data, {words(flag['name'])} is {big['value']} in {share:.1f}% of rows. A “model” always answers {big['value']}. How accurate is it?",
                       hints=["It is right whenever the true answer is the common one."],
                       why="This is the baseline. A trained model is only useful if it clearly beats it, which is why accuracy alone can mislead.")
    if level == 2:
        return _choice(r, "Recall", ["Accuracy", "Precision", "R²"],
                       prompt=f"You want to find as many rows with {words(flag['name'])} = {small['value']} as possible, and a few false alarms are fine. Which number matters most?",
                       hints=["Which one asks: of all the real cases, how many did we catch?"],
                       why="Recall is the share of real cases that were found. Precision is the share of alarms that were right. Raising one usually lowers the other.")
    return _choice(r, "Leave it out: it would not be known when you predict", ["Keep it: it makes the model more accurate", "Keep it, but scale it first", "Turn it into text"],
                   prompt=f"You predict {words(flag['name'])}. One column was filled in only after the outcome was known, and with it the model scores 99%. What should you do?",
                   hints=["Could you fill in that column on the day you use the model?"],
                   why="This is called leakage. The score looks perfect in tests and collapses in real use. A score that is too good is a reason to look for it.")


SKILLS: dict[str, tuple[str, str, Callable, list[str]]] = {
    "filter": ("Filter rows", "WHERE keeps only the rows that match a condition.", _filter, []),
    "aggregate": ("Summarise a column", "Functions such as AVG, MIN and MAX turn many rows into one number.", _aggregate, []),
    "group": ("Compare groups", "GROUP BY gives one result row for each value of a column.", _group, ["aggregate"]),
    "having": ("Top lists and group filters", "Sort and limit for a top list; HAVING filters after grouping.", _having, ["group"]),
    "shares": ("Percentages and rates", "A percentage needs two numbers: the part and the right whole.", _shares, ["group"]),
    "dates": ("Work with dates", "Cut dates down to a year or month, then group by it.", _dates, ["group"]),
    "statistics": ("Read statistics", "Decide what an average, a correlation or a test really tells you.", _statistics, []),
    "models": ("Judge a model", "Know when a model is useful, and when its score is misleading.", _models, ["statistics"]),
}
LEVELS = 3


def table(db: Session, ref: str) -> tuple[Table, Dataset]:
    name, ds = catalog.resolve(db, ref)
    return Table(name, Path(ds.file_path), catalog.columns(ds), ds.rows), ds


def build(t: Table, skill: str, level: int, seed: int) -> Exercise:
    """Raises NotPossible when the dataset has no suitable columns."""
    if skill not in SKILLS or not 1 <= level <= LEVELS:
        raise ValueError("Unknown exercise.")
    _, lesson, make, _ = SKILLS[skill]
    r = random.Random(f"{t.name}:{skill}:{level}:{seed}")
    return Exercise(skill, level, seed, lesson=lesson, **make(t, r, level))


def by_id(t: Table, exercise_id: str) -> Exercise:
    m = re.fullmatch(r"([a-z]+)-(\d)-(\d{1,9})", exercise_id)
    if not m:
        raise ValueError("Unknown exercise.")
    try:
        return build(t, m[1], int(m[2]), int(m[3]))
    except NotPossible as exc:
        raise ValueError("This exercise does not fit the dataset.") from exc


def public(e: Exercise) -> dict:
    """What the learner may see before answering."""
    return {"id": e.id, "skill": e.skill, "skill_name": SKILLS[e.skill][0], "level": e.level, "prompt": e.prompt, "lesson": e.lesson,
            "kind": e.kind, "options": e.options, "hints": len(e.hints)}


# ------------------------------------------------------------------ checking

def _same(a, b) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        # Rounding is a fair choice, so a correctly rounded answer (two decimals or more) is accepted.
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9) or any(math.isclose(a, round(b, k), abs_tol=1e-9) for k in (2, 3, 4))
    a, b = (str(v)[:10] if re.match(r"\d{4}-\d\d-\d\dT00:00:00", str(v)) else str(v) for v in (a, b))
    return a == b


def _key(row: list) -> tuple:
    return tuple((0, "") if v is None else (1, f"{v:020.1f}") if isinstance(v, (int, float)) and not isinstance(v, bool) else (2, str(v)) for v in row)


def compare(got: data_engine.QueryResult, want: data_engine.QueryResult, ordered: bool) -> str | None:
    """None when right, otherwise what is different, without giving the answer away."""
    if len(got.columns) != len(want.columns):
        return f"Your result has {len(got.columns)} column{'s' * (len(got.columns) != 1)}; the question asks for {len(want.columns)}."
    if got.row_count != want.row_count:
        more = got.row_count > want.row_count
        return (f"Your result has {got.row_count} rows and should have {'fewer' if more else 'more'}. "
                + ("Is a condition or a GROUP BY missing?" if more else "Is a condition too strict, or grouped too broadly?"))
    same = lambda x, y: all(_same(p, q) for p, q in zip(x, y))  # noqa: E731
    if all(same(x, y) for x, y in zip(got.rows, want.rows)):
        return None
    left = list(want.rows)
    unmatched = 0
    index: dict[tuple, list[int]] = {}
    for i, row in enumerate(left):
        index.setdefault(_key([v for v in row if isinstance(v, str) or v is None]), []).append(i)
    for row in got.rows:
        spots = index.get(_key([v for v in row if isinstance(v, str) or v is None]), [])
        hit = next((i for i in spots if same(row, left[i])), None)
        if hit is None:
            unmatched += 1
        else:
            spots.remove(hit)
    if not unmatched:
        if not ordered:
            return None
        # Ties may come in any order: check that the sorted column agrees.
        numbers = [i for i, v in enumerate(want.rows[0]) if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if numbers and all(_same(x[numbers[-1]], y[numbers[-1]]) for x, y in zip(got.rows, want.rows)):
            return None
        return "The numbers are right, but the order is not. Check ORDER BY."
    if len(want.columns) > 1 and any(same(list(p), want.rows[0]) for p in permutations(got.rows[0])):
        return "The right values are there, but the columns are in a different order than the question asks."
    return f"The shape is right, but {unmatched} of {got.row_count} row{'s' * (got.row_count != 1)} differ. Check the condition and the function you used."


def _mark(db: Session, ds: Dataset, e: Exercise, correct: bool, helped: bool) -> None:
    db.add(PracticeAttempt(dataset_id=ds.id, exercise=e.id, skill=e.skill, level=e.level, correct=correct, helped=helped))
    db.commit()


def check(db: Session, ref: str, exercise_id: str, answer: str, hints_used: int = 0) -> dict:
    t, ds = table(db, ref)
    e = by_id(t, exercise_id)
    seen = bool(db.scalar(select(PracticeAttempt.id).where(PracticeAttempt.exercise == e.id, PracticeAttempt.dataset_id == ds.id,
                                                          PracticeAttempt.skill == "shown").limit(1)))
    if e.kind == "choice":
        if answer not in e.options:
            raise ValueError("Pick one of the options.")
        ok = answer == e.solution
        _mark(db, ds, e, ok, seen or hints_used > 1)
        return {"correct": ok, "feedback": e.why if ok else "Not quite. " + e.hints[0], **({"why": e.why} if ok else {})}
    out = catalog.execute(db, answer, question="(practice)", audit=False, max_rows=2000)
    if not out["ok"]:  # a typing error is not a wrong answer, so it is not recorded
        return {"correct": False, "error": True, "feedback": " ".join(out["errors"])}
    got = data_engine.QueryResult(out["result"]["columns"], out["result"]["rows"], out["result"]["row_count"], False, 0)
    want = data_engine.run_query(e.solution, t.name, t.path, max_rows=2000)
    problem = compare(got, want, e.ordered)
    _mark(db, ds, e, problem is None, seen or hints_used > 1)
    return {"correct": problem is None, "feedback": problem or "Correct! " + e.why, "columns": got.columns, "rows": got.rows[:20],
            **({"solution": e.solution} if problem is None else {})}


def hint(db: Session, ref: str, exercise_id: str, number: int) -> dict:
    e = by_id(table(db, ref)[0], exercise_id)
    if not 1 <= number <= len(e.hints):
        raise ValueError("There are no more hints.")
    return {"hint": e.hints[number - 1], "left": len(e.hints) - number}


def solution(db: Session, ref: str, exercise_id: str) -> dict:
    t, ds = table(db, ref)
    e = by_id(t, exercise_id)
    db.add(PracticeAttempt(dataset_id=ds.id, exercise=e.id, skill="shown", level=e.level, correct=False, helped=True))
    db.commit()
    return {"solution": e.solution, "why": e.why}


# ------------------------------------------------------------------ progress and what comes next

def progress(db: Session) -> dict[str, dict]:
    """Level per skill. Two right answers in a row without much help finish a level."""
    out = {s: {"name": SKILLS[s][0], "level": 1, "done": False, "streak": 0, "tries": 0, "right": 0} for s in SKILLS}
    solved: set[str] = set()
    for a in db.scalars(select(PracticeAttempt).where(PracticeAttempt.skill != "shown").order_by(PracticeAttempt.id)):
        p = out.get(a.skill)
        if p is None:
            continue
        p["tries"] += 1
        p["right"] += a.correct
        if a.level < p["level"] or p["done"] or f"{a.dataset_id}:{a.exercise}" in solved:
            continue  # repeating an exercise already solved proves nothing new
        if a.correct:
            solved.add(f"{a.dataset_id}:{a.exercise}")
        p["streak"] = p["streak"] + 1 if a.correct and not a.helped else 0
        if p["streak"] >= 2:
            p["streak"] = 0
            if p["level"] == LEVELS:
                p["done"] = True
            else:
                p["level"] += 1
    return out


def upcoming(db: Session, ref: str, skill: str | None = None) -> dict:
    """The next exercise: a chosen skill, or the weakest one whose basics are in place."""
    t, ds = table(db, ref)
    state = progress(db)
    tried = {a for a in db.scalars(select(PracticeAttempt.exercise).where(PracticeAttempt.dataset_id == ds.id))}
    ready = [s for s in SKILLS if not state[s]["done"] and all(state[n]["level"] > 1 or state[n]["done"] for n in SKILLS[s][3])]
    order = [skill] if skill in SKILLS else sorted(ready, key=lambda s: (state[s]["level"], state[s]["tries"], list(SKILLS).index(s)))
    order += [s for s in SKILLS if s not in order and skill not in SKILLS]
    for s in order:
        for level in dict.fromkeys((state[s]["level"], *range(state[s]["level"] - 1, 0, -1))):
            prompts = set()
            for seed in range(1, 60):
                try:
                    e = build(t, s, level, seed)
                except NotPossible:
                    break
                if e.id in tried:
                    prompts.add(e.prompt)
                elif e.prompt not in prompts:
                    return {"exercise": public(e), "table": t.name, "columns": [{"name": c["name"], "type": c["semantic_type"]} for c in t.columns]}
    raise ValueError("This dataset has no more exercises" + (f" for {SKILLS[skill][0].lower()}" if skill in SKILLS else "") + ". Try another dataset.")
