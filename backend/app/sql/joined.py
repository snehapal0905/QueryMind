"""Questions that need several files ("revenue by category" over orders and products), for the built-in rules.

One table is the base: the one with a row per event (orders). Tables whose key is unique (customers, products) are attached to
it, also through each other. A lookup never adds rows, so totals cannot be inflated. The ordinary rules then see one wide table.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import sqlglot
from sqlalchemy.orm import Session
from sqlglot import exp

from app.rag.chunking import infer_metrics
from app.services import catalog
from app.sql.generator import rule_based_sql

WIDE = "joined_rows"
_MIN_MATCH = 0.9  # share of keys that must be found, or the same column name is probably a coincidence
_links: dict[tuple, list[dict]] = {}


@dataclass
class Star:
    """A base table with its lookups. `origin` says where each column of the wide table comes from."""
    base: str
    joins: list[tuple[str, str, str, str]] = field(default_factory=list)  # (lookup, its key, table it hangs on, key there)
    origin: dict[str, tuple[str, str]] = field(default_factory=dict)  # wide name -> (table, column)
    profile: dict = field(default_factory=dict)
    clashes: set[str] = field(default_factory=set)  # name columns that repeat within their own table

    def needed(self, columns: set[str]) -> list[tuple[str, str, str, str]]:
        """The joins that these columns need, in order."""
        want = {self.origin[c][0] for c in columns if c in self.origin}
        for table, _, parent, _ in reversed(self.joins):
            if table in want:
                want.add(parent)
        return [j for j in self.joins if j[0] in want]

    def source(self, columns: set[str]) -> str:
        cols = ", ".join(f'{self.origin[c][0]}."{self.origin[c][1]}" AS "{c}"' for c in self.origin if c in columns) or "1 AS one"
        joins = "".join(f' LEFT JOIN {t} ON {p}."{pk}" = {t}."{k}"' for t, k, p, pk in self.needed(columns))
        return f"SELECT {cols} FROM {self.base}{joins}"


def _singular(table: str) -> str:
    return re.sub(r"ies$", "y", table) if table.endswith("ies") else table.rstrip("s")


def _thing(key: str, table: str) -> str:
    """What a row of a lookup is: product_id -> product."""
    return re.sub(r"_?(?:id|key|code|no|number)$", "", key.lower()) or _singular(table).lower()


def stars(db: Session) -> list[Star]:
    """Every table that others can be attached to, the one with most lookups first."""
    cat = catalog.tables(db)
    key = tuple(sorted((n, d.id, d.file_path, d.rows, str(d.created_at)) for n, d in cat.items()))
    links = _links.get(key)
    if links is None:
        links = catalog.relationships(db) if len(cat) > 1 else []
        if len(_links) >= 50:  # one entry per set of files; people on a shared server have different ones
            _links.clear()
        _links[key] = links
    up: dict[str, list[tuple[str, str, str]]] = {}  # table -> (lookup, lookup key, own key)
    for r in links:
        (a, ka), (b, kb) = r["left"].split(".", 1), r["right"].split(".", 1)
        if r["value_overlap"] < _MIN_MATCH:
            continue
        if r["kind"] == "many-to-one":
            up.setdefault(a, []).append((b, kb, ka))
        elif r["kind"] == "one-to-many":
            up.setdefault(b, []).append((a, ka, kb))
    out = []
    for base in up:
        s = Star(base)
        seen, queue = {base}, [base]
        while queue:
            here = queue.pop(0)
            for lookup, k, own in up.get(here, []):
                if lookup not in seen:
                    seen.add(lookup)
                    queue.append(lookup)
                    s.joins.append((lookup, k, here, own))
        profiles = []
        for table in [base, *(j[0] for j in s.joins)]:
            join_key = next((j[1] for j in s.joins if j[0] == table), None)
            for c in catalog.columns(cat[table]):
                if c["name"] == join_key:
                    continue
                name = c["name"]
                if table != base and (name in s.origin or name.lower() == "name"):
                    name = f"{_thing(join_key, table)}_{name}"
                if name in s.origin or not re.fullmatch(r"\w+", name):
                    continue
                s.origin[name] = (table, c["name"])
                if table != base and name.lower().endswith("name") and c.get("unique", 0) < cat[table].rows:
                    s.clashes.add(name)
                profiles.append({**c, "name": name})
        s.profile = {**(cat[base].profile or {}), "rows": cat[base].rows, "column_profiles": profiles}
        out.append(s)
    return sorted(out, key=lambda s: (-len(s.joins), -cat[s.base].rows))


def _once_per_owner(tree: exp.Select, star: Star) -> exp.Select | None:
    """An average of customers' ages must count each customer once, not once per order. None when that cannot be arranged."""
    aggregates = [a for a in tree.find_all(exp.AggFunc) if not isinstance(a, (exp.Max, exp.Min, exp.Count))]
    owners = set()
    for a in aggregates:
        tables = {star.origin[c.name][0] for c in a.find_all(exp.Column) if c.name in star.origin}
        if star.base in tables or not tables:
            continue
        if len(tables) > 1:
            return None
        owners |= tables
    if not owners:
        return tree
    if len(owners) > 1 or len(aggregates) != 1 or len(list(tree.find_all(exp.Select))) != 1:
        return None
    group = tree.args.get("group")
    if group and any(not isinstance(g, exp.Column) for g in group.expressions):
        return None  # by month: the same customer belongs to several
    _, key, parent, own = next(j for j in star.joins if j[0] in owners)
    owner_key = next((n for n, o in star.origin.items() if o == (parent, own)), None)
    if owner_key is None:
        return None
    where = tree.args.get("where")
    keep = dict.fromkeys([owner_key, *(c.name for c in aggregates[0].find_all(exp.Column)), *(g.name for g in (group.expressions if group else []))])
    inner = exp.select(*(exp.column(c) for c in keep)).distinct().from_(WIDE)
    if where:
        inner = inner.where(where.this.copy())
        tree.set("where", None)
    tree.set("from_", exp.From(this=inner.subquery("once_each")))
    return tree


def joined_sql(question: str, star: Star) -> dict | None:
    """Like rule_based_sql, over the wide table. None when it is not fully understood or one table would do."""
    out = rule_based_sql(question, WIDE, star.profile)
    if [n for n in out["notes"] if not n.startswith("I read ")]:
        return None
    tree = sqlglot.parse_one(out["sql"], read="duckdb")
    if not isinstance(tree, exp.Select):
        return None
    counts = list(tree.find_all(exp.Count))
    if counts:  # rows of the base are not what "how many products" asks for
        for table, key, parent, own in star.joins:
            noun = _thing(key, table)
            if re.search(rf"\b(?:how many|number of|count of)\s+(?:(?:different|unique|distinct)\s+)?{re.escape(noun)}s?\b", question.lower()):
                name = next((n for n, o in star.origin.items() if o == (parent, own)), None)
                if name:
                    for c in counts:
                        c.replace(exp.Count(this=exp.Distinct(expressions=[exp.column(name)])))
                    if isinstance(tree.expressions[-1], exp.Alias) and tree.expressions[-1].alias in {"row_count", "orders"} and not tree.args.get("group"):
                        out["explanation"] = out["explanation"].replace(tree.expressions[-1].alias.replace("_", " "), f"different {noun}s", 1)
                        tree.expressions[-1].set("alias", exp.to_identifier(f"{noun}s"))
                    break
        else:
            base = _singular(star.base).lower()
            if any(isinstance(c.this, exp.Star) for c in counts) and not re.search(rf"\b(?:{re.escape(base)}s?|rows|records)\b", question.lower()):
                return None
    tree = _once_per_owner(tree, star)
    if tree is None:
        return None
    used = {c.name for c in tree.find_all(exp.Column) if c.name in star.origin}
    joins = star.needed(used)
    if not joins:
        return None
    notes = [f"Some {_singular(star.origin[c][0])} names repeat, and those are added together." for c in sorted(used & star.clashes)]
    tree = tree.with_(WIDE, as_=sqlglot.parse_one(star.source(used), read="duckdb"))
    return {**out, "sql": tree.sql(dialect="duckdb", pretty=True), "notes": out["notes"] + notes, "tables": [star.base, *(j[0] for j in joins)], "joins": joins,
            "explanation": f"Joins {star.base} with {' and '.join(j[0] for j in joins)}. {out['explanation']}"}


def lacks(question: str, table: str, profile: dict) -> bool:
    """The question is about things this table does not have: "orders by city" asked of the customers table."""
    known = {w.rstrip("s") for c in profile.get("column_profiles", []) for w in re.findall(r"[a-z]+", c["name"].lower())} | {_singular(w) for w in table.lower().split("_")}
    known |= {w.rstrip("s") for m in infer_metrics(table, profile.get("column_profiles", [])) for w in m["name"].split("_")}
    return any(w not in known for w in re.findall(r"\b(order|quantity|unit|product|customer|sale|revenue)s?\b", question.lower()))


def unmatched(db: Session, joins: list[tuple[str, str, str, str]], base: str, rows: int) -> list[str] | None:
    """Rows of the base without a partner drop out of totals and groups, so they are counted and said.
    None when most have none: then the shared column name is a coincidence."""
    out, chain = [], ""
    for table, key, parent, own in joins:
        chain += f' LEFT JOIN {table} ON {parent}."{own}" = {table}."{key}"'
        res = catalog.execute(db, f'SELECT COUNT(*) FROM {base}{chain} WHERE {table}."{key}" IS NULL', audit=False)
        if res["ok"] and (n := res["result"]["rows"][0][0]):
            if n > rows / 2:
                return None
            out.append(f"{n:,} rows of {base} have no match in {table}, so they are missing from this answer.")
    return out


def answer(db: Session, question: str, open_table: str | None = None) -> dict | None:
    """The question over joined tables, already run, or None."""
    for star in sorted(stars(db), key=lambda s: s.base != open_table):
        if not (out := joined_sql(question, star)) or (lost := unmatched(db, out["joins"], star.base, star.profile["rows"])) is None:
            continue
        res = catalog.execute(db, out["sql"], question)
        if res["ok"]:
            return {**out, "sql": res["sql"], "result": res["result"], "notes": out["notes"] + lost, "star": star}
    return None
