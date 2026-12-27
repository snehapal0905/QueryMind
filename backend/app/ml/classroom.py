"""The tests and measures of a statistics course, laid out the way an answer is written: hypothesis, numbers, conclusion."""
from __future__ import annotations

import numpy as np
import pandas as pd

LEVEL = 0.05


def _r(x: float, n: int = 4) -> float:
    return round(float(x), n)


def _n(v: float) -> str:
    return f"{float(v):,.4g}" if abs(v) < 10_000 else f"{float(v):,.0f}"


def _p(p: float) -> str:
    return "p < 0.0001" if p < 1e-4 else f"p = {p:.4f}"


def _column(df: pd.DataFrame, col: str, least: int = 3) -> pd.Series:
    s = pd.to_numeric(df[col], errors="coerce").astype(float).dropna()
    if len(s) < least:
        raise ValueError(f"{col} needs at least {least} numbers for this; it has {len(s)}.")
    return s


def _conclude(p: float, yes: str, no: str) -> str:
    return f"**Conclusion at the 5% level:** {_p(p)}, so " + (f"we reject the null hypothesis: {yes}" if p < LEVEL else f"we cannot reject the null hypothesis: {no} That is not proof that it is true.")


FOCUS = {"mode": "Mode", "range": "Range", "iqr": "Interquartile range", "skewness": "Skewness", "kurtosis": "Excess kurtosis", "standard_error": "Standard error of the mean",
         "ci": "confidence interval of the mean"}


def describe(df: pd.DataFrame, col: str, confidence: float = 0.95, value: float | None = None, focus: str | None = None) -> dict:
    from scipy import stats
    s = _column(df, col)
    counts = s.value_counts()
    top = sorted(counts.index[counts == counts.iloc[0]]) if counts.iloc[0] > 1 else []
    q1, mid, q3 = (float(s.quantile(p)) for p in (0.25, 0.5, 0.75))
    se, sd = float(s.sem()), float(s.std())
    ci = [float(v) for v in stats.t.interval(confidence, len(s) - 1, s.mean(), se)] if se else [float(s.mean())] * 2
    out = {"column": col, "n": len(s), "missing": int(len(df) - len(s)), "mean": _r(s.mean()), "median": _r(mid), "mode": [_r(v) for v in top[:5]],
           "std": _r(sd), "variance": _r(s.var()), "min": _r(s.min()), "q1": _r(q1), "q3": _r(q3), "max": _r(s.max()), "range": _r(s.max() - s.min()), "iqr": _r(q3 - q1),
           "skewness": _r(s.skew()), "kurtosis": _r(s.kurt()) if len(s) > 3 else None, "standard_error": _r(se, 6), "confidence": confidence, "ci": [_r(v) for v in ci]}
    rows = [("Count", f"{len(s):,}" + (f" ({out['missing']:,} empty)" if out["missing"] else "")), ("Mean", _n(s.mean())), ("Median", _n(mid)),
            ("Mode", ", ".join(_n(v) for v in top[:5]) + (f" and {len(top) - 5} more" if len(top) > 5 else "") if top else "none, no value repeats"),
            ("Standard deviation", _n(sd)), ("Variance", _n(s.var())), ("Minimum, maximum", f"{_n(s.min())}, {_n(s.max())}"), ("Range", _n(s.max() - s.min())),
            ("Q1, Q3", f"{_n(q1)}, {_n(q3)}"), ("Interquartile range", _n(q3 - q1)), ("Skewness", _n(s.skew()))]
    if out["kurtosis"] is not None:
        rows.append(("Excess kurtosis", _n(out["kurtosis"])))
    rows += [("Standard error of the mean", _n(se)), (f"{confidence:.0%} confidence interval of the mean", f"{_n(ci[0])} to {_n(ci[1])}")]
    asked = next((r for r in rows if r[0].endswith(FOCUS[focus])), None) if focus in FOCUS else None
    text = f"The {asked[0][:1].lower()}{asked[0][1:]} of **{col}** is **{asked[1]}**." if asked else f"**{col}**"
    text += "\n\n| Measure | Value |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)
    text += (f"\n\nIf the rows are a random sample, {confidence:.0%} of intervals made this way hold the true mean. "
             "Standard deviation, variance and standard error use n - 1.")
    if value is not None:
        if not sd:
            raise ValueError(f"Every value of {col} is the same, so there is no z-score.")
        z = (value - s.mean()) / sd
        out |= {"value": value, "z": _r(z), "share_below": _r((s < value).mean())}
        text = (f"The z-score of {_n(value)} in **{col}** is **{z:.2f}**: ({_n(value)} - {_n(s.mean())}) / {_n(sd)}. It lies {abs(z):.2f} standard deviations "
                f"{'above' if z > 0 else 'below'} the mean. In your data {(s < value).mean():.1%} of the values are below it.")
    return {**out, "summary": text}


def z_scores(df: pd.DataFrame, col: str) -> dict:
    s = _column(df, col)
    if not s.std():
        raise ValueError(f"Every value of {col} is the same, so there are no z-scores.")
    z = (s - s.mean()) / s.std()
    far = z[z.abs() > 3].sort_values(key=np.abs, ascending=False)
    text = f"A z-score is (value - mean) / standard deviation. For **{col}** that is (value - {_n(s.mean())}) / {_n(s.std())}. {len(far):,} of {len(s):,} values are more than 3 from the mean"
    text += ": " + ", ".join(f"{_n(s[i])} (z = {z[i]:.1f})" for i in far.index[:5]) + "." if len(far) else "."
    return {"column": col, "mean": _r(s.mean()), "std": _r(s.std()), "beyond_3": len(far), "summary": text + f" For one value, ask \"z score of {_n(s.max())} in {col}\"."}


def overview(df: pd.DataFrame, columns: list[str]) -> dict:
    rows = []
    for c in columns[:15]:
        s = pd.to_numeric(df[c], errors="coerce").astype(float).dropna()
        if len(s) > 1:
            rows.append({"column": c, "n": len(s), "mean": _r(s.mean()), "std": _r(s.std()), "min": _r(s.min()), "q1": _r(s.quantile(0.25)),
                         "median": _r(s.median()), "q3": _r(s.quantile(0.75)), "max": _r(s.max())})
    if not rows:
        raise ValueError("There are no number columns to summarise.")
    keys = ["n", "mean", "std", "min", "q1", "median", "q3", "max"]
    return {"columns": rows, "summary": "| Column | Count | Mean | Std dev | Min | Q1 | Median | Q3 | Max |\n|" + "---|" * 9 + "\n"
            + "\n".join(f"| {r['column']} | " + " | ".join(f"{r[k]:,}" if k == "n" else _n(r[k]) for k in keys) + " |" for r in rows)
            + "\n\nFor one column with mode, skewness and a confidence interval, ask \"describe\" and its name."}


def t_test(df: pd.DataFrame, col: str, by: str | None = None, mean: float | None = None) -> dict:
    from scipy import stats
    if by is None:
        if mean is None:
            raise ValueError("A t-test compares two groups, or one mean with a number. Name one of them.")
        s = _column(df, col)
        res = stats.ttest_1samp(s, mean)
        d = abs(s.mean() - mean) / s.std() if s.std() else 0.0
        text = (f"**One-sample t-test:** is the mean of {col} equal to {_n(mean)}?\n\n- Null hypothesis: the mean is {_n(mean)}\n- Sample: n = {len(s):,}, mean {_n(s.mean())}, standard deviation {_n(s.std())}\n"
                f"- t = {res.statistic:.3f}, df = {len(s) - 1:,}, {_p(res.pvalue)}, Cohen's d = {d:.2f}\n\n" + _conclude(res.pvalue, f"the mean differs from {_n(mean)}.", f"the data fit a mean of {_n(mean)}."))
        return {"t": _r(res.statistic), "df": len(s) - 1, "p": float(res.pvalue), "effect_size": _r(d), "summary": text}
    d = pd.DataFrame({"v": pd.to_numeric(df[col], errors="coerce").astype(float), "g": df[by]}).dropna()
    names = list(d["g"].value_counts().index)
    if len(names) != 2:
        raise ValueError(f"A t-test compares two groups, and {by} has {len(names)}. Name two of them (for example \"t test {col} between {' and '.join(map(str, names[:2]))}\"), or ask for an ANOVA."
                         if len(names) > 2 else f"A t-test needs two groups, and {by} has {len(names)} here.")
    a, b = (d.loc[d["g"] == g, "v"] for g in names)
    if min(len(a), len(b)) < 2:
        raise ValueError("Each group needs at least 2 rows.")
    res = stats.ttest_ind(a, b, equal_var=False)
    if not np.isfinite(res.statistic):
        raise ValueError(f"{col} does not vary inside the groups, so there is no t-test.")
    ci, pooled = res.confidence_interval(), np.sqrt((a.var() + b.var()) / 2)
    size = abs(a.mean() - b.mean()) / pooled
    text = (f"**Two-sample t-test (Welch):** {col}, {names[0]} against {names[1]}\n\n- Null hypothesis: the mean is the same in both groups\n"
            + "".join(f"- {g}: n = {len(x):,}, mean {_n(x.mean())}, standard deviation {_n(x.std())}\n" for g, x in zip(names, (a, b)))
            + f"- Difference {_n(a.mean() - b.mean())}, 95% interval {_n(ci.low)} to {_n(ci.high)}\n- t = {res.statistic:.3f}, df = {res.df:,.1f}, {_p(res.pvalue)}, Cohen's d = {size:.2f}\n\n"
            + _conclude(res.pvalue, f"the mean of {col} differs." + (" The difference is very small, though." if size < 0.2 else ""), "no difference was shown.")
            + "\n\nWelch's version does not assume equal variances. The rows must be independent.")
    return {"t": _r(res.statistic), "df": _r(res.df, 2), "p": float(res.pvalue), "effect_size": _r(size), "ci95": [_r(ci.low), _r(ci.high)], "summary": text}


def anova(df: pd.DataFrame, col: str, by: str) -> dict:
    from scipy import stats
    d = pd.DataFrame({"v": pd.to_numeric(df[col], errors="coerce").astype(float), "g": df[by]}).dropna()
    d = d[d["g"].map(d["g"].value_counts()) >= 2]
    groups = {str(g): x for g, x in d.groupby("g", observed=True)["v"]}
    if not 2 <= len(groups) <= 50:
        raise ValueError(f"An ANOVA needs 2 to 50 groups with at least 2 rows each; {by} has {len(groups)}.")
    f, p = stats.f_oneway(*groups.values())
    if not np.isfinite(f):
        raise ValueError(f"{col} does not vary inside the groups, so there is no ANOVA.")
    total, inside = ((d["v"] - d["v"].mean()) ** 2).sum(), sum(((x - x.mean()) ** 2).sum() for x in groups.values())
    between, k, n = total - inside, len(groups), len(d)
    eta = between / total
    order = sorted(groups, key=lambda g: -groups[g].mean())
    text = (f"**One-way ANOVA:** {col} by {by}\n\n- Null hypothesis: the mean is the same in all {k} groups\n- Means: " + ", ".join(f"{g} {_n(groups[g].mean())}" for g in order[:8]) + (", …" if k > 8 else "")
            + f"\n\n| Source | Sum of squares | df | Mean square | F |\n|---|---|---|---|---|\n| Between groups | {_n(between)} | {k - 1} | {_n(between / (k - 1))} | {f:.3f} |\n"
            f"| Within groups | {_n(inside)} | {n - k:,} | {_n(inside / (n - k))} | |\n\n{_p(p)}, eta squared = {eta:.3f} (the share of the variation that the groups explain)\n\n"
            + _conclude(p, "at least one group differs. ANOVA does not say which.", "no difference was shown."))
    if stats.levene(*groups.values()).pvalue < LEVEL:
        text += "\n\nThe spread differs between the groups (Levene's test), which ANOVA assumes it does not. With groups of very different size, read the p-value with care."
    return {"f": _r(f), "df": [k - 1, n - k], "p": float(p), "eta_squared": _r(eta), "means": {g: _r(groups[g].mean()) for g in order}, "summary": text}


def chi_square(df: pd.DataFrame, a: str, b: str) -> dict:
    from scipy import stats
    t = pd.crosstab(df[a], df[b])
    if min(t.shape) < 2 or max(t.shape) > 20:
        raise ValueError(f"A chi-square test needs 2 to 20 values in each column; {a} has {t.shape[0]} and {b} has {t.shape[1]}.")
    res = stats.chi2_contingency(t)
    v = float(np.sqrt(res.statistic / (t.to_numpy().sum() * (min(t.shape) - 1))))
    text = f"**Chi-square test of independence:** {a} and {b}\n\n- Null hypothesis: {a} and {b} have nothing to do with each other\n"
    if t.size <= 36:
        exp_ = pd.DataFrame(res.expected_freq, index=t.index, columns=t.columns)
        text += (f"\nObserved counts, with expected counts in brackets:\n\n| {a} | " + " | ".join(map(str, t.columns)) + " |\n|" + "---|" * (t.shape[1] + 1) + "\n"
                 + "\n".join(f"| {i} | " + " | ".join(f"{t.loc[i, c]:,} ({exp_.loc[i, c]:,.1f})" for c in t.columns) + " |" for i in t.index) + "\n")
    text += (f"\nχ² = {res.statistic:.3f}, df = {res.dof}, {_p(res.pvalue)}, Cramér's V = {v:.2f}" + (" (Yates' correction applied)" if res.dof == 1 else "") + "\n\n"
             + _conclude(res.pvalue, "the two are related." + (" The link is very weak, though." if v < 0.1 else ""), "no link was shown."))
    if (res.expected_freq < 5).mean() > 0.2:
        text += "\n\nMore than 20% of the expected counts are below 5, so the p-value is only approximate."
    return {"chi2": _r(res.statistic), "df": int(res.dof), "p": float(res.pvalue), "cramers_v": _r(v), "summary": text}


def normality(df: pd.DataFrame, col: str) -> dict:
    from scipy import stats
    s = _column(df, col, 8)
    if s.nunique() < 3:
        raise ValueError(f"{col} has only {s.nunique()} different values, so it cannot be normal.")
    few = len(s) <= 5000
    res = stats.shapiro(s) if few else stats.normaltest(s)
    skew, kurt = float(s.skew()), float(s.kurt())
    normal = res.pvalue >= LEVEL
    text = (f"**{'Shapiro-Wilk' if few else 'D’Agostino-Pearson'} test:** is {col} normally distributed?\n\n- Null hypothesis: the values come from a normal distribution\n- n = {len(s):,}, skewness {skew:.2f}, excess kurtosis {kurt:.2f} (both are 0 for a normal distribution)\n"
            f"- Statistic {res.statistic:.4f}, {_p(res.pvalue)}\n\n" + _conclude(res.pvalue, f"{col} is not normal.", f"{col} fits a normal distribution."))
    if not normal and abs(skew) < 0.5 and abs(kurt) < 1:
        text += "\n\nThe shape is close to normal all the same. With many rows, this test finds even tiny departures."
    if s.nunique() <= 20:
        text += f"\n\n{col} has only {s.nunique()} different values. A normal distribution is continuous, so it can be a rough picture at best."
    return {"statistic": _r(res.statistic), "p": float(res.pvalue), "normal": bool(normal), "skewness": _r(skew), "kurtosis": _r(kurt),
            "summary": text + ("\n\nFor means of large samples this matters little: the t-test and ANOVA still work." if len(s) >= 30 and not normal else "")}


def regression(df: pd.DataFrame, y: str, xs: list[str]) -> dict:
    import statsmodels.api as sm
    xs = [x for x in xs if x != y]
    d = df[[y, *xs]].apply(pd.to_numeric, errors="coerce").astype(float).dropna()
    flat = [c for c in (y, *xs) if d[c].nunique() < 2]
    if not xs or flat or len(d) < len(xs) + 3:
        raise ValueError(f"{flat[0]} has only one value, so no line can be fitted." if flat else f"A regression needs a number to explain, one or more number inputs, and at least {len(xs) + 3} complete rows.")
    fit = sm.OLS(d[y].to_numpy(), np.column_stack([np.ones(len(d)), d[xs].to_numpy()])).fit()
    ci = fit.conf_int()
    coef = [{"name": n, "value": _r(fit.params[i], 6), "se": _r(fit.bse[i], 6), "t": _r(fit.tvalues[i], 3), "p": float(fit.pvalues[i]), "ci95": [_r(ci[i][0], 6), _r(ci[i][1], 6)]}
            for i, n in enumerate(["intercept", *xs])]
    line = f"{y} = {_n(fit.params[0])}" + "".join(f" {'+' if v >= 0 else '-'} {_n(abs(v))} × {x}" for x, v in zip(xs, fit.params[1:]))
    text = (f"**Linear regression** on {len(d):,} rows\n\n{line}\n\n| Term | Coefficient | Std error | t | p | 95% interval |\n|---|---|---|---|---|---|\n"
            + "\n".join(f"| {c['name']} | {_n(c['value'])} | {_n(c['se'])} | {c['t']:.2f} | {_p(c['p'])[2:].strip().removeprefix('= ')} | {_n(c['ci95'][0])} to {_n(c['ci95'][1])} |" for c in coef)
            + f"\n\nR² = {fit.rsquared:.3f}: the line explains {fit.rsquared:.1%} of the variation in {y}. Adjusted R² = {fit.rsquared_adj:.3f}, F = {fit.fvalue:.2f}, {_p(fit.f_pvalue)}.\n\n")
    for c in coef[1:]:
        span = d[c["name"]].max() - d[c["name"]].min()
        step = 1 if span >= 2 else 0.1 if span >= 0.2 else 0.01  # "one more" means nothing for a share between 0 and 0.5
        text += (f"- Each extra {step} in {c['name']} goes with {_n(abs(c['value']) * step)} {'more' if c['value'] > 0 else 'less'} {y}" + (", with the other inputs held still" if len(xs) > 1 else "") + ".\n" if c["p"] < LEVEL else
                 f"- {c['name']}: no straight-line link was shown ({_p(c['p'])}).\n")
    if len(xs) > 1 and np.abs(np.corrcoef(d[xs].to_numpy().T) - np.eye(len(xs))).max() > 0.8:
        text += "\nTwo inputs move closely together, so their separate coefficients are not reliable.\n"
    return {"equation": line, "coefficients": coef, "r2": _r(fit.rsquared), "adjusted_r2": _r(fit.rsquared_adj), "rows": len(d),
            "summary": text + "\nThis shows how they go together, not that one causes the other. It assumes a straight line."}


def probability(matching: int, rows: int, event: str) -> dict:
    p = matching / rows
    return {"matching": matching, "rows": rows, "probability": _r(p, 6),
            "summary": f"In your data, {matching:,} of {rows:,} rows have {event}. If you pick a row at random, the probability is **{p:.4f}** ({p:.2%})."}
