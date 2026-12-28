"""The Python code for an answer, for someone who has to show how it was done. Simple questions become plain pandas;
the rest runs the same SQL on the DataFrame with DuckDB."""
from __future__ import annotations

import re

import sqlglot
from sqlglot import exp


class _Unsupported(Exception):
    pass


_AGG = {exp.Sum: "sum", exp.Avg: "mean", exp.Median: "median", exp.Min: "min", exp.Max: "max", exp.Stddev: "std", exp.Variance: "var"}
_OPS = {exp.EQ: "==", exp.GT: ">", exp.GTE: ">=", exp.LT: "<", exp.LTE: "<="}
_MATH = {exp.Add: "+", exp.Sub: "-", exp.Mul: "*", exp.Div: "/"}
_PERIOD = {"DAY": "D", "WEEK": "W", "MONTH": "M", "QUARTER": "Q", "YEAR": "Y"}


def read_line(file: str, profile: dict) -> str:
    names = profile.get("original_names") or {}
    dates = [names.get(c["name"], c["name"]) for c in profile["column_profiles"] if c["semantic_type"] == "datetime"]
    kind = file.rsplit(".", 1)[-1].lower()
    if kind == "parquet":
        return f"df = pd.read_parquet({file!r})"
    call = "read_excel" if kind in {"xlsx", "xls", "xlsm"} else "read_csv"
    return f"df = pd.{call}({file!r}" + (f", parse_dates={dates!r}" if dates else "") + ")" \
        + (f"\ndf = df.rename(columns={ {old: new for new, old in names.items()}!r})" if names else "")


def _header(file: str, profile: dict, imports: list[str]) -> list[str]:
    lines = [*imports, "", read_line(file, profile)]
    if profile.get("read_notes"):
        lines.insert(-1, "# QueryMind also tidied this file when it was loaded. To get the same numbers, export the table from QueryMind and read that.")
    return lines


def _row(e: exp.Expression) -> str:
    """One value or one True/False per row."""
    if isinstance(e, exp.Paren):
        return f"({_row(e.this)})"
    if isinstance(e, exp.Column):
        return f"rows[{e.name!r}]"
    if isinstance(e, exp.Literal):
        return repr(e.this) if e.is_string else e.this
    if isinstance(e, exp.Neg):
        return f"-{_row(e.this)}"
    if type(e) in _MATH:
        return f"{_row(e.this)} {_MATH[type(e)]} {_row(e.expression)}"
    if isinstance(e, exp.Cast):
        if e.to.this == exp.DataType.Type.DATE and isinstance(e.this, exp.Literal):
            return repr(e.this.this)
        if e.to.this in {exp.DataType.Type.VARCHAR, exp.DataType.Type.TEXT}:
            return f"{_row(e.this)}.astype(str)"
        raise _Unsupported
    if isinstance(e, exp.Lower):
        return f"{_row(e.this)}.str.lower()"
    if isinstance(e, (exp.And, exp.Or)):
        return f"({_row(e.this)}) {'&' if isinstance(e, exp.And) else '|'} ({_row(e.expression)})"
    if type(e) in _OPS:
        return f"{_row(e.this)} {_OPS[type(e)]} {_row(e.expression)}"
    if isinstance(e, exp.NEQ):
        column = next(e.this.find_all(exp.Column), None)
        if column is None:
            raise _Unsupported
        return f"({_row(e.this)} != {_row(e.expression)}) & rows[{column.name!r}].notna()"
    if isinstance(e, exp.In) and e.expressions and all(isinstance(x, exp.Literal) for x in e.expressions):
        return f"{_row(e.this)}.isin([{', '.join(_row(x) for x in e.expressions)}])"
    if isinstance(e, exp.Between):
        return f"{_row(e.this)}.between({_row(e.args['low'])}, {_row(e.args['high'])})"
    if isinstance(e, exp.Not):
        if isinstance(e.this, exp.Is) and isinstance(e.this.expression, exp.Null):
            return f"{_row(e.this.this)}.notna()"
        if isinstance(e.this, exp.In) and isinstance(e.this.this, exp.Column):
            return f"~{_row(e.this)} & {_row(e.this.this)}.notna()"
    if isinstance(e, exp.Is) and isinstance(e.expression, exp.Null):
        return f"{_row(e.this)}.isna()"
    if isinstance(e, exp.Case) and not e.this and len(e.args["ifs"]) == 1 and isinstance(e.args.get("default"), exp.Literal):
        yes, no, test = e.args["ifs"][0].args["true"], e.args["default"], _row(e.args["ifs"][0].this)
        if not yes.is_string and float(yes.this) == 1 and float(no.this) == 0:
            return f"({test}).astype(float)"
        if yes.is_string and no.is_string:
            return f"({test}).map({{True: {yes.this!r}, False: {no.this!r}}})"
    if isinstance(e, (exp.TimestampTrunc, exp.DateTrunc)) and (unit := str(e.args["unit"].name).upper()) in _PERIOD:
        return f"{_row(e.this)}.dt.to_period({_PERIOD[unit]!r}).dt.start_time"
    if isinstance(e, exp.Dayname) if hasattr(exp, "Dayname") else False:
        return f"{_row(e.this)}.dt.day_name()"
    if isinstance(e, exp.Anonymous) and e.name.lower() == "dayname":
        return f"{_row(e.expressions[0])}.dt.day_name()"
    if isinstance(e, exp.DayOfWeek):
        return f"(({_row(e.this)}.dt.dayofweek + 1) % 7)"
    raise _Unsupported


def _simple(tree: exp.Expression) -> list[str]:
    """A query with labels, aggregates and one filter, as pandas."""
    if not isinstance(tree, exp.Select) or not isinstance(tree.args["from_"].this, exp.Table) or any(tree.args.get(k) for k in ("having", "qualify", "joins", "distinct", "with_", "offset")) \
            or list(tree.find_all(exp.Window)) or len(list(tree.find_all(exp.Select))) > 1:
        raise _Unsupported
    lines = ["rows = df"]
    if where := tree.args.get("where"):
        parts = list(where.this.flatten()) if isinstance(where.this, exp.And) else [where.this]
        for part in parts:
            lines.append(f"rows = rows[{_row(part.this if isinstance(part, exp.Paren) else part)}]")
    labels, values, prepare, finish = [], {}, [], []
    for e in tree.expressions:
        name, inner = e.alias_or_name, e.this if isinstance(e, exp.Alias) else e
        if not list(inner.find_all(exp.AggFunc)):
            if not isinstance(inner, exp.Column) or inner.name != name:
                prepare.append(f"{name}={_row(inner)}")
            labels.append(name)
            continue
        digits = None
        if isinstance(inner, exp.Round):
            digits, inner = inner.args.get("decimals"), inner.this
        calculation = inner.copy()
        root = exp.Paren(this=calculation)
        found = [a for a in root.find_all(exp.AggFunc) if not isinstance(a, exp.Filter)]
        for agg in found:
            whole = agg.parent if isinstance(agg.parent, exp.Filter) else agg
            only = _row(whole.expression.this) if whole is not agg else None
            if isinstance(agg, exp.Count):
                star = isinstance(agg.this, exp.Star)
                distinct = isinstance(agg.this, exp.Distinct)
                what = agg.this.expressions[0] if distinct else agg.this
                how = "sum" if star else "nunique" if distinct else "count"
                source = (f"({only}).astype(int)" if only else "1") if star else _row(what)
            elif type(agg) in _AGG:
                star, how, source = False, _AGG[type(agg)], _row(agg.this)
            else:
                raise _Unsupported
            if only and not star:
                source = f"({source}).where({only})"
            alone = whole.parent is root
            plain = name if alone else f"{name}_{'abcdef'[len([k for k in values if k.startswith(name + '_')])]}" if len(found) <= 6 else None
            if plain is None:
                raise _Unsupported
            key = f"{plain}_values" if re.fullmatch(r"rows\['\w+'\]", source) is None else source[6:-2]
            if key.endswith("_values"):
                prepare.append(f"{key}={source}")
            values[plain] = (key, how)
            whole.replace(exp.column(plain))
        if not (isinstance(root.this, exp.Column) and root.this.name == name):
            finish.append(f"result[{name!r}] = {_row(root.this).replace('rows[', 'result[')}")
        if digits is not None:
            finish.append(f"result[{name!r}] = result[{name!r}].astype(float).round({digits.this})")
    if prepare:
        lines.append("rows = rows.assign(\n" + "".join(f"    {p},\n" for p in prepare) + ")")
    aggs = "".join(f"    {n}=({k!r}, {h!r}),\n" for n, (k, h) in values.items())
    if labels:
        lines.append(f"result = rows.groupby({labels!r}, as_index=False).agg(\n{aggs})")
    else:
        lines.append("result = pd.DataFrame({" + ", ".join(f"{n!r}: [rows[{k!r}].{h}()]" for n, (k, h) in values.items()) + "})")
    lines += finish
    if order := tree.args.get("order"):
        by, up = [], []
        for o in order.expressions:
            target = tree.expressions[int(o.this.this) - 1].alias_or_name if isinstance(o.this, exp.Literal) else o.this.name
            if not target:
                raise _Unsupported
            by.append(target)
            up.append(not o.args.get("desc"))
        lines.append(f"result = result.sort_values({by!r}, ascending={up!r})")
    names = [e.alias_or_name for e in tree.expressions]
    limit = f".head({tree.args['limit'].expression.this})" if tree.args.get("limit") else ""
    lines.append(f"result = result[{names!r}]{limit}.reset_index(drop=True)")
    return lines


def _chart(tree: exp.Expression) -> list[str]:
    names = [e.alias_or_name for e in tree.expressions] if isinstance(tree, exp.Select) else []
    if len(names) < 2 or not tree.args.get("group"):
        return []
    count = sum(bool(list(e.find_all(exp.AggFunc))) for e in tree.expressions)
    labels, values = names[:len(names) - count], names[len(names) - count:]
    if not values or len(labels) not in {1, 2}:
        return []
    kind = "line" if labels[0] in {"day", "week", "month", "quarter", "year"} else "bar"
    if len(labels) == 2:
        draw = f"result.pivot(index={labels[0]!r}, columns={labels[1]!r}, values={values[0]!r}).plot(kind={kind!r})"
    else:
        shown = [v for v in values if v not in {"change", "difference"}]
        draw = f"result.plot(x={labels[0]!r}, y={shown!r}, kind={kind!r})"
    return ["", "# Chart", "import matplotlib.pyplot as plt", draw, "plt.tight_layout()", "plt.show()"]


def from_sql(sql: str, table: str, file: str, profile: dict) -> str:
    tree = sqlglot.parse_one(sql, read="duckdb")
    try:
        lines = [*_header(file, profile, ["import pandas as pd"]), "", *_simple(tree), "print(result)"]
    except (_Unsupported, AttributeError, KeyError):
        lines = [*_header(file, profile, ["import duckdb", "import pandas as pd"]).copy(), f"{table} = df" if table != "df" else "", "",
                 "# This question needs several steps, so it is clearer in SQL. DuckDB reads the DataFrame by its name.", f'result = duckdb.sql("""\n{sql}\n""").df()', "print(result)"]
    return "\n".join(lines + _chart(tree)) + "\n"


def _sql_filter(where: str | None, table: str) -> list[str]:
    if not where:
        return ["rows = df"]
    try:
        return [f"rows = df", f"rows = rows[{_row(sqlglot.parse_one(where, read='duckdb'))}]"]
    except (_Unsupported, AttributeError):
        return [f'rows = duckdb.sql("""SELECT * FROM df WHERE {where}""").df()']


def from_tool(tool: str, args: dict, file: str, profile: dict) -> str | None:
    """Code for statistics and plots. None for a tool whose method does not fit in a few lines."""
    col, by, where = args.get("column"), args.get("by"), args.get("where")
    body: list[str] = []
    if tool == "statistical_test":
        kind = args["test"]
        body = {
            "t_test": [f"names = rows[{by!r}].value_counts().index[:2]", f"a, b = (rows.loc[rows[{by!r}] == n, {col!r}].dropna() for n in names)", "result = stats.ttest_ind(a, b, equal_var=False)  # Welch's t-test"]
            if by else [f"result = stats.ttest_1samp(rows[{col!r}].dropna(), {args.get('mean')})"],
            "anova": [f"groups = [g[{col!r}].dropna() for _, g in rows.groupby({by!r})]", "result = stats.f_oneway(*groups)"],
            "chi_square": [f"table = pd.crosstab(rows[{col!r}], rows[{by!r}])", "print(table)", "result = stats.chi2_contingency(table)"],
            "normality": [f"values = rows[{col!r}].dropna()", "result = stats.shapiro(values) if len(values) <= 5000 else stats.normaltest(values)"],
            "regression": ["import statsmodels.api as sm", f"d = rows[{[col, *(args.get('inputs') or [])]!r}].dropna()", f"model = sm.OLS(d[{col!r}], sm.add_constant(d[{args.get('inputs')!r}])).fit()", "result = model.summary()"],
        }.get(kind, [])
        if not body:
            return None
        body.append("print(result)")
    elif tool == "describe_numbers":
        body = ["print(rows.describe())"] if not col else [f"values = rows[{col!r}].dropna()", "print(values.describe())", 'print("mode", values.mode().tolist(), "skewness", values.skew())',
                                                            f"print(stats.t.interval({args.get('confidence', 0.95)}, len(values) - 1, loc=values.mean(), scale=values.sem()))"]
        if col and args.get("z_score"):
            body.append("print(((values - values.mean()) / values.std()).describe())  # z-scores")
    elif tool == "plot":
        x, y = args.get("x"), args.get("y")
        group = args.get("by") or args.get("group")
        body = {"histogram": [f"rows[{x!r}].plot(kind='hist', bins=30)"], "scatter": [f"rows.plot(kind='scatter', x={x!r}, y={y!r}, alpha=0.4)"],
                "box": [f"rows.boxplot(column={x!r}" + (f", by={group!r}" if group else "") + ")"],
                "correlation": ["table = rows.corr(numeric_only=True).round(2)", "print(table)", "plt.imshow(table, cmap='RdBu', vmin=-1, vmax=1)", "plt.xticks(range(len(table)), table.columns, rotation=45)",
                                "plt.yticks(range(len(table)), table.columns)", "plt.colorbar()"]}[args["kind"]] + ["plt.show()"]
    if not body:
        return None
    text = "\n".join(body)
    picked = _sql_filter(where, "df")
    imports = (["import duckdb"] if "duckdb" in picked[-1] else []) + (["import matplotlib.pyplot as plt"] if "plt." in text else []) + ["import pandas as pd"] + (["from scipy import stats"] if "stats." in text else [])
    return "\n".join([*_header(file, profile, imports), "", *picked, *body]) + "\n"
