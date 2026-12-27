"""Recognise statistics-course questions and work out their columns. Returns (tool, arguments) or a sentence on what is missing."""
from __future__ import annotations

import re

from app.database.models import Dataset
from app.services import catalog
from app.sql import subset

_NUMBER = r"(-?\d[\d,]*(?:\.\d+)?)"
_TESTS = (("t_test", re.compile(r"\bt[- ]?tests?\b")), ("anova", re.compile(r"\banova\b|\banalysis of variance\b")),
          ("chi_square", re.compile(r"\bchi[- ]?squared?\b|\btest of independence\b")),
          ("normality", re.compile(r"\bnormality\b|\bnormal(?:ly)? distribut\w+|\bshapiro\b|\b(?:is|are) .* normal\b")),
          ("regression", re.compile(r"\b(?:linear |simple |multiple )*regression (?:of|for|between|with|on)\b|\bregress\b|\bregression (?:line|equation)\b")),
          ("probability", re.compile(r"\bprobability (?:that|of)\b|\bwhat is the (?:chance|probability)\b")))
_DESCRIBE = re.compile(r"\bconfidence interval|\bstandard error\b|\bmode of (?!payment|transport|travel|delivery|shipping)|\bskew(?:ness|ed)?\b|\bkurtosis\b|\brange of (?!\d)|\binter ?quartile\b|\biqr\b|"
                       r"\bz[- ]?scores?\b|^describe\b|\b(?:summary|descriptive) stat\w*\b|\b(?:five|5)[- ]number summary\b")
_FOCUS = (("ci", r"confidence interval"), ("standard_error", r"standard error"), ("mode", r"\bmode\b"), ("skewness", r"\bskew"), ("kurtosis", r"kurtosis"),
          ("iqr", r"\biqr\b|inter ?quartile"), ("range", r"\brange\b"))
_ALL = re.compile(r"\b(?:summary|descriptive) stat\w*\b")


def read(q: str, name: str, ds: Dataset) -> tuple[tuple[str, dict] | None, str | None]:
    from app.agents.everyday import columns_in
    kind = next((k for k, p in _TESTS if p.search(q)), None)
    if kind is None and not _DESCRIBE.search(q):
        return None, None
    cols = catalog.columns(ds)
    types = {c["name"]: c["semantic_type"] for c in cols}
    where, _ = subset.only_rows(q, name, ds.profile)
    filtered = where or ""
    said = columns_in(q, cols, {"numeric", "categorical", "boolean"})
    numbers = [c for c in said if types[c] == "numeric" and not re.search(rf"\b{c}\b", filtered)]
    groups = [c for c in said if types[c] != "numeric" and not re.search(rf"\b{c}\b", filtered)]
    all_numbers = [c for c, t in types.items() if t == "numeric"]
    all_groups = [c for c, t in types.items() if t in {"categorical", "boolean"}]
    kept = {"where": where} if where else {}

    if kind is None:
        if not numbers:
            if _ALL.search(q) and not groups:
                return ("describe_numbers", {"dataset": name, **kept}), None
            return (None, None) if re.search(r"^describe\b", q) or not all_numbers else (None, f"Which column? For example `{all_numbers[0]}`.")
        args = {"dataset": name, "column": numbers[0], **kept}
        if focus := next((k for k, p in _FOCUS if re.search(p, q)), None):
            args["focus"] = focus
        if m := re.search(rf"\b(\d\d(?:\.\d+)?) ?(?:%|percent)", q):
            if 50 <= float(m[1]) < 100:
                args["confidence"] = float(m[1]) / 100
        if re.search(r"\bz[- ]?score", q):
            args["z_score"] = True
            if m := re.search(rf"\b(?:of|for|value) {_NUMBER}\b", q):
                args["value"] = float(m[1].replace(",", ""))
                args.pop("where", None)
        return ("describe_numbers", args), None

    args = {"dataset": name, "test": kind}
    if kind == "probability":
        if re.search(r"\bgiven\b|\bif\b", q):
            return None, "I can count the rows that fit one condition, not a conditional probability in one step. Ask for the probability of the condition, and use \"for\" to choose the rows it is based on."
        return (("statistical_test", {**args, "where": where}), None) if where else (None, "Probability of what? Name a condition in the data" + (f", such as \"{all_numbers[0].replace('_', ' ')} above 5\"." if all_numbers else "."))
    if kind == "normality":
        return (("statistical_test", {**args, "column": numbers[0], **kept}), None) if numbers else (None, None) if not re.search(r"normality|shapiro|distribut", q) else (None, "Which number column should I check?")
    if kind == "chi_square":
        return (("statistical_test", {**args, "column": groups[0], "by": groups[1], **kept}), None) if len(groups) == 2 else (
            None, "Which two category columns should I test?" + (f" For example \"chi square test between {all_groups[0]} and {all_groups[1]}\"." if len(all_groups) > 1 else ""))
    if kind == "regression":
        if len(numbers) < 2:
            return None, None  # "regression for churn" trains a model
        y, xs = numbers[0], numbers[1:]
        if m := re.search(r"\bbetween\b", q):
            y, xs = (numbers[-1], numbers[:-1]) if re.search(r"\bbetween\b", q[:m.end()]) else (y, xs)
        return ("statistical_test", {**args, "column": y, "inputs": xs, **kept}), None
    # t-test and ANOVA: a number, and groups. "between card and cash" names two values: they are the groups, not a filter.
    if m := re.fullmatch(r"\(?(\w+) IN \('[^']*'(?:, '[^']*')+\)\)?", filtered) if kind == "t_test" or not groups else None:
        groups = [m[1]]
    example = f"\"{'t test' if kind == 't_test' else 'anova of'} {all_numbers[0].replace('_', ' ')} by {all_groups[0].replace('_', ' ')}\"" if all_numbers and all_groups else None
    if numbers and groups:
        return ("statistical_test", {**args, "column": numbers[0], "by": groups[0], **kept}), None
    if kind == "t_test" and numbers and (m := re.search(rf"\b(?:equal(?:s)?(?: to)?|is|against|from|mean of|mu|=|than|to) (?:=? ?){_NUMBER}\b", q)):
        return ("statistical_test", {**args, "column": numbers[0], "mean": float(m[1].replace(",", ""))}), None
    return None, "Which number column, and which groups?" + (f" For example {example}." if example else "")
