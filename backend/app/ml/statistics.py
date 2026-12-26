"""Hypothesis tests and data-quality checks, with the assumption checks done for you."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _r(x, n=4):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def correlate(df: pd.DataFrame, a: str, b: str) -> dict:
    """Spearman correlation: works for curved but steady patterns and is not thrown off by outliers."""
    from scipy import stats
    if a == b:
        raise ValueError("Pick two different columns.")
    d = df[[a, b]].dropna().astype(float)
    if len(d) < 10 or d[a].nunique() < 2 or d[b].nunique() < 2:
        raise ValueError("There is not enough varied data in these columns to compare them.")
    res, straight = stats.spearmanr(d[a], d[b]), float(d[a].corr(d[b]))
    r, p = float(res.statistic), float(res.pvalue)
    size = "no meaningful" if abs(r) < 0.1 else "a weak" if abs(r) < 0.3 else "a moderate" if abs(r) < 0.5 else "a strong"
    way = "" if abs(r) < 0.1 else f" {'positive' if r > 0 else 'negative'}"
    level = pd.qcut(d[a], 5, duplicates="drop") if d[a].nunique() > 6 else d[a]
    means = d.groupby(level, observed=True)[b].mean()
    label = lambda k: f"{max(k.left, d[a].min()):.4g} to {k.right:.4g}" if hasattr(k, "left") else f"{k:g}"  # noqa: E731
    names = a.replace("_", " "), b.replace("_", " ")
    return {"test": "Spearman correlation", "correlation": _r(r), "pearson": _r(straight), "p_value": p, "n": len(d),
            "by_level": [{"x": label(k), "y": _r(float(v))} for k, v in means.items()],
            "verdict": f"There is {size}{way} relationship between {names[0]} and {names[1]} (correlation {r:.2f}, p {'< 0.0001' if p < 1e-4 else f'= {p:.4f}'}, {len(d):,} rows)."
                       + ("" if abs(r) < 0.1 else f" When {names[0]} is higher, {names[1]} tends to be {'higher' if r > 0 else 'lower'}."),
            "notes": ["Correlation does not show that one causes the other."]
            + ([f"The straight-line (Pearson) correlation is {straight:.2f}. The two differ, so the pattern is curved or a few extreme values matter."] if abs(r - straight) > 0.2 else [])}


def compare_groups(df: pd.DataFrame, value: str, group: str, max_groups: int = 12) -> dict:
    """Is `value` different between the groups of `group`? Picks a suitable test and effect size.

    numeric value : Welch t-test (2 groups) or Welch-style check + Kruskal-Wallis (3+), with Cohen's d / epsilon²
    category value: chi-square test of independence, with Cramér's V
    """
    from scipy import stats  # slow to import, only needed here
    if value == group:
        raise ValueError("Pick two different columns.")
    d = df[[value, group]].dropna()
    keep = d[group].value_counts().head(max_groups).index
    dropped = int(d[group].nunique() - len(keep))
    d = d[d[group].isin(keep)]
    if d[group].nunique() < 2:
        raise ValueError(f"'{group}' needs at least two groups with data.")
    numeric = pd.api.types.is_numeric_dtype(d[value]) and d[value].nunique() > 2
    notes = [f"Only the {max_groups} largest groups were compared; {dropped} were left out."] if dropped else []
    if numeric:
        d[value] = d[value].astype(float)
        parts = {str(k): v.to_numpy() for k, v in d.groupby(group, observed=True)[value]}
        small = [k for k, v in parts.items() if len(v) < 3]
        parts = {k: v for k, v in parts.items() if len(v) >= 3}
        if small:
            notes.append(f"Groups with fewer than 3 rows were left out: {', '.join(small)}.")
        if len(parts) < 2:
            raise ValueError("Not enough rows per group to compare.")
        rows = [{"group": k, "n": len(v), "mean": _r(v.mean()), "median": _r(np.median(v)), "std": _r(v.std(ddof=1))}
                for k, v in parts.items()]
        if len(parts) == 2:
            a, b = parts.values()
            res = stats.ttest_ind(a, b, equal_var=False)
            pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
            effect = abs(a.mean() - b.mean()) / pooled if pooled else 0.0
            ci = res.confidence_interval()
            test, name, cuts = "Welch t-test", "Cohen's d", (0.2, 0.5, 0.8)
            extra = {"mean_difference": _r(a.mean() - b.mean()), "ci95": [_r(ci.low), _r(ci.high)],
                     "difference_is": f"{list(parts)[0]} minus {list(parts)[1]}"}
        else:
            res = stats.kruskal(*parts.values())
            n = sum(map(len, parts.values()))
            effect = max(0.0, (res.statistic - len(parts) + 1) / (n - len(parts)))
            test, name, cuts, extra = "Kruskal-Wallis test", "epsilon squared", (0.01, 0.06, 0.14), {}
        stat, p = float(res.statistic), float(res.pvalue)
    else:
        table = pd.crosstab(d[group], d[value])
        if table.shape[1] < 2:
            raise ValueError(f"'{value}' has only one value, so there is nothing to compare.")
        if table.shape[1] > 20:
            raise ValueError(f"'{value}' has too many distinct values to compare as categories.")
        res = stats.chi2_contingency(table)
        stat, p = float(res.statistic), float(res.pvalue)
        effect = np.sqrt(stat / (table.to_numpy().sum() * (min(table.shape) - 1)))
        test, name, cuts, extra = "Chi-square test", "Cramér's V", (0.1, 0.3, 0.5), {}
        if (res.expected_freq < 5).mean() > 0.2:
            notes.append("Many expected counts are below 5, so the p-value is approximate.")
        share = table.div(table.sum(axis=1), axis=0)
        rows = [{"group": str(g), "n": int(table.loc[g].sum()),
                 **{f"share_{c}": _r(share.loc[g, c]) for c in table.columns}} for g in table.index]
    size = "negligible" if effect < cuts[0] else "small" if effect < cuts[1] else "medium" if effect < cuts[2] else "large"
    sig = p < 0.05
    verdict = (f"{value} differs between {group} groups (p {'< 0.0001' if p < 1e-4 else f'= {p:.4f}'}), "
               f"with a {size} effect." if sig else
               f"No statistically significant difference in {value} between {group} groups (p = {p:.4f}).")
    if sig and size == "negligible":
        verdict += " The difference is real but too small to matter much in practice."
    notes.append("This shows association, not cause.")
    return {"test": test, "value": value, "group": group, "statistic": _r(stat), "p_value": p, "significant": sig,
            "effect_size": _r(effect), "effect_name": name, "effect_label": size, "groups": rows,
            "verdict": verdict, "notes": notes, **extra}


def quality_report(df: pd.DataFrame, profile: dict) -> dict:
    """Concrete problems worth fixing before analysis, worst first, with a 0-100 score."""
    issues = []
    n = len(df)

    def add(severity, column, problem, fix):
        issues.append({"severity": severity, "column": column, "problem": problem, "suggested_fix": fix})

    dup = int(df.duplicated().sum())
    if dup:
        add("high" if dup / n > 0.05 else "medium", None, f"{dup:,} exact duplicate rows ({dup / n:.1%})", "drop_duplicates")
    for c in profile["column_profiles"]:
        name, s = c["name"], df[c["name"]]
        if c["missing_pct"] >= 5:
            add("high" if c["missing_pct"] > 40 else "medium", name, f"{c['missing_pct']}% missing values",
                "drop the column" if c["missing_pct"] > 80 else "fill_missing")
        if c["unique"] <= 1:
            add("low", name, "Only one distinct value, so it carries no information", "drop the column")
        if c["semantic_type"] == "numeric":
            v = s.dropna().astype(float)
            q1, q3 = v.quantile([0.25, 0.75]) if len(v) else (0, 0)
            far = ((v < q1 - 3 * (q3 - q1)) | (v > q3 + 3 * (q3 - q1))).mean() if q3 > q1 else 0
            if far > 0.001:
                add("low", name, f"{far:.2%} of values are extreme outliers (beyond 3 × IQR)", "review, or clip_outliers")
            if (v < 0).any() and (v >= 0).mean() > 0.98 and any(
                    k in name.lower() for k in ("price", "qty", "quantity", "age", "amount", "count")):
                add("medium", name, f"{int((v < 0).sum())} negative values in a column that is normally positive", "review")
        elif s.dtype == object or pd.api.types.is_string_dtype(s):
            t = s.dropna().astype(str)
            if (t != t.str.strip()).any():
                add("medium", name, "Values with leading or trailing spaces", "trim_text")
            norm = t.str.strip().str.lower()
            if c["semantic_type"] in {"categorical", "boolean"} and norm.nunique() < t.str.strip().nunique():
                add("medium", name, "Same category written with different capital letters", "normalize_case")
            if len(t) and c["semantic_type"] not in {"identifier"} and pd.to_numeric(
                    t.head(2000).str.replace(r"[,$€£₹%\s]", "", regex=True), errors="coerce").notna().mean() > 0.95:
                add("medium", name, "Numbers stored as text", "parse_numbers")
    weight = {"high": 15, "medium": 6, "low": 2}
    issues.sort(key=lambda i: -weight[i["severity"]])
    return {"score": max(0, 100 - sum(weight[i["severity"]] for i in issues)), "rows": n, "issues": issues}


CLEAN_STEPS = ("drop_duplicates", "trim_text", "normalize_case", "parse_numbers", "fill_missing", "clip_outliers")


def clean(df: pd.DataFrame, steps: list[str], columns: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Apply named steps in a fixed, safe order. Returns a new frame and a log of what changed."""
    bad = [s for s in steps if s not in CLEAN_STEPS]
    if bad:
        raise ValueError(f"Unknown step(s): {', '.join(bad)}. Use: {', '.join(CLEAN_STEPS)}.")
    unknown = [c for c in columns or [] if c not in df.columns]
    if unknown:
        raise ValueError(f"Unknown column(s): {', '.join(unknown)}.")
    out, log = df.copy(), []
    cols = columns or list(df.columns)
    is_text = lambda c: out[c].dtype == object or pd.api.types.is_string_dtype(out[c])  # noqa: E731
    for step in [s for s in ("trim_text", "normalize_case", "parse_numbers", "drop_duplicates", "fill_missing",
                             "clip_outliers") if s in steps]:
        if step == "drop_duplicates":
            before = len(out)
            out = out.drop_duplicates().reset_index(drop=True)
            if before > len(out):
                log.append(f"Removed {before - len(out):,} duplicate rows")
            continue
        for c in cols:
            if step in {"trim_text", "normalize_case", "parse_numbers"} and is_text(c):
                t = out[c].astype(object)
                mask = t.map(lambda v: isinstance(v, str))
                if step == "trim_text":
                    new = t.where(~mask, t[mask].str.strip())
                elif step == "normalize_case":
                    if t[mask].nunique() > 50:
                        continue
                    # Each spelling becomes the most common spelling of the same word.
                    counts = t[mask].value_counts()
                    best = {}
                    for v in counts.index:
                        best.setdefault(v.strip().lower(), v)
                    new = t.where(~mask, t[mask].map(lambda v: best[v.strip().lower()]))
                else:
                    num = pd.to_numeric(t[mask].str.replace(r"[,$€£₹%\s]", "", regex=True), errors="coerce")
                    if not mask.any() or num.notna().mean() <= 0.95:
                        continue
                    out[c] = num.reindex(out.index)
                    log.append(f"{c}: converted text to numbers ({int(num.isna().sum())} values could not be read)")
                    continue
                changed = int((new[mask] != t[mask]).sum())
                if changed:
                    out[c] = new
                    log.append(f"{c}: {step.replace('_', ' ')} changed {changed:,} values")
            elif step == "fill_missing" and out[c].isna().any():
                k = int(out[c].isna().sum())
                if pd.api.types.is_bool_dtype(out[c]) or not pd.api.types.is_numeric_dtype(out[c]):
                    mode = out[c].mode()
                    if pd.api.types.is_datetime64_any_dtype(out[c]) or mode.empty:
                        log.append(f"{c}: left {k:,} missing values (no safe default)")
                        continue
                    fill, how = mode.iloc[0], "most common value"
                else:
                    fill, how = out[c].median(), "median"
                    if pd.isna(fill):
                        continue
                    if pd.api.types.is_integer_dtype(out[c]):
                        out[c] = out[c].astype("Float64")
                out[c] = out[c].fillna(fill)
                log.append(f"{c}: filled {k:,} missing values with the {how} ({fill})")
            elif step == "clip_outliers" and pd.api.types.is_numeric_dtype(out[c]) and out[c].nunique() > 10 \
                    and not c.lower().endswith("id"):
                v = out[c].astype(float)
                q1, q3 = v.quantile([0.25, 0.75])
                lo, hi = q1 - 3 * (q3 - q1), q3 + 3 * (q3 - q1)
                k = int(((v < lo) | (v > hi)).sum())
                if q3 > q1 and k:
                    out[c] = v.clip(lo, hi)
                    log.append(f"{c}: limited {k:,} extreme values to {lo:.4g} … {hi:.4g}")
    return out, log or ["Nothing needed changing"]
