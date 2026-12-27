"""A complete first analysis of one dataset as a single HTML file.

The file needs no internet, no server and no login: charts are inline SVG and everything from the
data is escaped. It is written by rules from executed queries, so it is the same every time.
"""
from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path

import pandas as pd
from sqlalchemy.orm import Session

from app.ml import change, statistics
from app.services import catalog, dashboards, explore

esc = lambda t: html.escape(str(t), quote=True)  # noqa: E731


def _short(v: float, percent: bool = False) -> str:
    if percent:
        return f"{100 * v:.1f}%"
    a = abs(v)
    if a >= 1e9:
        return f"{v / 1e9:.1f}B".replace(".0B", "B")
    if a >= 1e6:
        return f"{v / 1e6:.1f}M".replace(".0M", "M")
    if a >= 1e4:
        return f"{v / 1e3:.1f}K".replace(".0K", "K")
    return f"{v:,.0f}" if a >= 1000 or float(v).is_integer() else f"{v:.3g}"


def _ticks(lo: float, hi: float) -> list[float]:
    if hi == lo:
        hi = lo + 1
    step = explore._step(lo, lo + (hi - lo) * 1.5)
    first = int(lo // step)
    out = [first * step]
    while out[-1] < hi - 1e-9 * abs(hi):
        out.append(out[-1] + step)
    return out


def _hbar(t: dict) -> str:
    data = [d for d in t["data"] if d["y"] is not None]
    top, low = max([d["y"] for d in data] + [0]), min([d["y"] for d in data] + [0])
    left, right, row = 130, 60, 30
    w, h = 460, row * len(data) + 8
    span = (top - low) or 1
    pos = lambda v: left + (v - low) / span * (w - left - right)  # noqa: E731
    parts = []
    for i, d in enumerate(data):
        y, x0, x1 = i * row + 8, pos(min(0, d["y"])), pos(max(0, d["y"]))
        name = d["x"] if len(d["x"]) <= 18 else d["x"][:17] + "…"
        value = _short(d["y"], t["percent"])
        r = min(4, (x1 - x0) / 2)
        bar = (f"M{x0:.1f} {y}H{x1 - r:.1f}q{r} 0 {r} {r}v{18 - 2 * r}q0 {r} {-r} {r}H{x0:.1f}z" if d["y"] >= 0
               else f"M{x1:.1f} {y}H{x0 + r:.1f}q{-r} 0 {-r} {r}v{18 - 2 * r}q0 {r} {r} {r}H{x1:.1f}z")
        parts.append(f'<g class="m" data-tip="{esc(d["x"])}: {value}"><rect x="0" y="{y - 6}" width="{w}" height="{row}" fill="transparent"/>'
                     f'<text x="{pos(0) - 10 if low == 0 else left - 10:.1f}" y="{y + 13}" text-anchor="end" class="k">{esc(name)}</text>'
                     f'<path d="{bar}" class="s"/><text x="{x1 + 8:.1f}" y="{y + 13}" class="v">{value}</text></g>')
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(t["title"])}">{"".join(parts)}</svg>'


def _columns(t: dict) -> str:
    data = [d for d in t["data"] if d["y"] is not None]
    ticks = _ticks(min([d["y"] for d in data] + [0]), max(d["y"] for d in data))
    w, h, left, bottom = 460, 220, 52, 34
    lo, hi = ticks[0], ticks[-1]
    pos = lambda v: 10 + (hi - v) / (hi - lo) * (h - bottom - 10)  # noqa: E731
    slot = (w - left) / len(data)
    bw = min(24, slot * 0.7)
    parts = [f'<line x1="{left}" x2="{w}" y1="{pos(v):.1f}" y2="{pos(v):.1f}" class="{"b" if v == 0 else "g"}"/>'
             f'<text x="{left - 8}" y="{pos(v) + 4:.1f}" text-anchor="end" class="k">{_short(v, t["percent"])}</text>' for v in ticks]
    every = -(-len(data) // 9)
    for i, d in enumerate(data):
        x, y0, y1 = left + slot * i + (slot - bw) / 2, pos(0), pos(d["y"])
        r = min(4, abs(y0 - y1))
        s = 1 if d["y"] >= 0 else -1
        bar = f"M{x:.1f} {y0:.1f}V{y1 + s * r:.1f}q0 {-s * r} {r} {-s * r}h{bw - 2 * r:.1f}q{r} 0 {r} {s * r}V{y0:.1f}z"
        label = f'<text x="{x + bw / 2:.1f}" y="{h - 14}" text-anchor="middle" class="k">{esc(d["x"][:13])}</text>' if i % every == 0 else ""
        parts.append(f'<g class="m" data-tip="{esc(d["x"])}: {_short(d["y"], t["percent"])}">'
                     f'<rect x="{left + slot * i:.1f}" y="0" width="{slot:.1f}" height="{h - bottom}" fill="transparent"/><path d="{bar}" class="s"/>{label}</g>')
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(t["title"])}">{"".join(parts)}</svg>'


def _line(t: dict) -> str:
    data = [d for d in t["data"] if d["y"] is not None]
    low, high = min(d["y"] for d in data), max(d["y"] for d in data)
    ticks = _ticks(0 if low >= 0 else low, high)  # from zero, so a small wobble does not look like a crash
    w, h, left, bottom, right = 960, 280, 60, 30, 64
    lo, hi = ticks[0], ticks[-1]
    y = lambda v: 10 + (hi - v) / (hi - lo) * (h - bottom - 10)  # noqa: E731
    x = lambda i: left + i * (w - left - right) / max(len(data) - 1, 1)  # noqa: E731
    parts = [f'<line x1="{left}" x2="{w - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="{"b" if v == 0 else "g"}"/>'
             f'<text x="{left - 8}" y="{y(v) + 4:.1f}" text-anchor="end" class="k">{_short(v, t["percent"])}</text>' for v in ticks]
    parts.append('<polyline class="l" points="' + " ".join(f"{x(i):.1f},{y(d['y']):.1f}" for i, d in enumerate(data)) + '"/>')
    slot, every = (w - left - right) / max(len(data) - 1, 1), -(-len(data) // 9)
    monthly = all(d["x"].endswith("-01") for d in data)
    for i, d in enumerate(data):
        name = d["x"][:7] if monthly else d["x"]
        last = i == len(data) - 1
        parts.append(f'<g class="m p" data-tip="{esc(name)}: {_short(d["y"], t["percent"])}">'
                     f'<rect x="{x(i) - slot / 2:.1f}" y="0" width="{slot:.1f}" height="{h - bottom}" fill="transparent"/>'
                     f'<circle cx="{x(i):.1f}" cy="{y(d["y"]):.1f}" r="4.5" class="{"d on" if last else "d"}"/></g>')
        if i % every == 0:
            parts.append(f'<text x="{x(i):.1f}" y="{h - 8}" text-anchor="middle" class="k">{esc(name)}</text>')
    parts.append(f'<text x="{x(len(data) - 1) + 10:.1f}" y="{y(data[-1]["y"]) + 4:.1f}" class="v">{_short(data[-1]["y"], t["percent"])}</text>')
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(t["title"])}">{"".join(parts)}</svg>'


def _table(columns: list[str], rows: list[list], limit: int = 60) -> str:
    cell = lambda v: "–" if v is None else f"{v:,.4g}" if isinstance(v, float) and abs(v) < 1000 else f"{v:,.0f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else esc(str(v)[:80])  # noqa: E731
    head = "".join(f"<th>{esc(c)}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in r) + "</tr>" for r in rows[:limit])
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _chart(t: dict, note: str = "") -> str:
    if t.get("error") or not t.get("data") or all(d["y"] is None for d in t["data"]):
        return ""
    draw = {"line": _line, "hbar": _hbar, "bar": _columns}[t["kind"]]
    return (f'<figure class="{"wide" if t["kind"] == "line" else ""}"><figcaption>{esc(t["title"])}</figcaption><div class="plot">{draw(t)}</div>'
            + (f'<p class="note">{esc(note)}</p>' if note else "")
            + f'<details><summary>Numbers and query</summary>{_table(t["columns"], t["rows"])}<pre>{esc(t["sql"])}</pre></details></figure>')


def _small(t: dict) -> list[str]:
    """Groups with too few rows to trust their average."""
    if t["columns"][-1] != "n_rows":
        return []
    return [d["x"] for d, r in zip(t["data"], t["rows"]) if r[-1] < 30]


def _sentence(t: dict) -> str:
    """Highest and lowest group, ignoring groups too small to trust."""
    counts = [r[-1] for r in t["rows"]] if t["columns"][-1] == "n_rows" else [None] * len(t["rows"])
    enough = max(10, min(30, 0.02 * sum(c or 0 for c in counts)))
    data = sorted(((d["y"], d["x"]) for d, c in zip(t["data"], counts) if d["y"] is not None and (c is None or c >= enough)))
    if len(data) < 2:
        return ""
    (lo, lo_x), (hi, hi_x) = data[0], data[-1]
    small = sum(c is not None and c < enough for c in counts)
    return (f"Highest: {hi_x} ({_short(hi, t['percent'])}). Lowest: {lo_x} ({_short(lo, t['percent'])})."
            + (f" Groups under {enough:.0f} rows are left out." if small else ""))


def analyse(db: Session, ref: str, focus: str | None = None) -> dict:
    """All the facts of a report, before any layout. The project pack uses them too."""
    table, ds, m, ranked, tiles = explore.automatic(db, ref, focus)
    done = [dashboards.run_tile(db, t) for t in tiles]
    columns, by_column = catalog.columns(ds), {f["column"]: f for f in ranked}
    df = pd.read_parquet(ds.file_path)
    quality = statistics.quality_report(df, ds.profile)
    rate = explore.is_rate(m)
    findings, changed = [], None
    numbers = [t for t in done if t["kind"] == "number" and t.get("value") is not None]
    if numbers:
        findings.append(f"{m.label.capitalize()} is {change.number(numbers[0]['value'], rate)} over {ds.rows:,} rows.")
    if explore.grain(columns):
        try:
            changed = change.explain(Path(ds.file_path), table, columns, m.name)
            findings.append(changed["verdict"])
        except ValueError:
            pass  # too little data for two periods
    clear = [f for f in ranked if f["clear"]]
    what = m.label if m.average or m.expr == "1" else f"{m.label} per row"
    for t in done:
        name = next((f["column"] for f in clear if t["title"].endswith(f" by {f['column'].replace('_', ' ')}")), None)
        if name and t.get("data") and len(findings) < 6:
            findings.append(f"{what.capitalize()} differs by {name.replace('_', ' ')} ({by_column[name]['effect_label']} effect). "
                            + (_sentence(t) if m.average else ""))
    if ranked and not clear:
        findings.append(f"{what.capitalize()} does not differ clearly between the values of any column "
                        f"({len(ranked)} tested), so differences in the charts below may be chance.")
    bad = [i for i in quality["issues"] if i["severity"] != "low"]
    if bad:
        findings.append(f"Data quality: {len(bad)} problem{'s' if len(bad) > 1 else ''} to look at first, starting with "
                        + (f"{bad[0]['column']}: " if bad[0]["column"] else "") + bad[0]["problem"] + ".")

    notes = {}
    for t in done:
        if t["kind"] == "number":
            continue
        f = next((f for f in ranked if t["title"].endswith(f" by {f['column'].replace('_', ' ')}")), None)
        note = ""
        if f:
            p = "p < 0.001" if f["p_adjusted"] < 0.001 else f"p = {f['p_adjusted']:.3f}"
            note = (f"{what.capitalize()} differs ({f['effect_label']} effect, {p})." if f["clear"] else
                    f"{what.capitalize()}: no meaningful difference ({f['effect_label']} effect, {p}).")
        if m.average and t.get("data") and ds.rows >= 300 and (few := _small(t)):
            note += f" Fewer than 30 rows, so read with care: {', '.join(few[:6])}."
        notes[t["title"]] = note.strip()
    return {"table": table, "ds": ds, "measure": m, "ranked": ranked, "tiles": done, "findings": findings, "changed": changed,
            "quality": quality, "notes": notes, "duplicates_of_measure": explore.duplicates(df, columns, m, Path(ds.file_path), table)}


def build(db: Session, ref: str, focus: str | None = None) -> tuple[str, str]:
    """Returns (file name, html)."""
    a = analyse(db, ref, focus)
    return f"{Path(a['ds'].file_name).stem}_report.html", page(a)


def page(a: dict) -> str:
    ds, m, done, findings, changed, quality = (a[k] for k in ("ds", "measure", "tiles", "findings", "changed", "quality"))
    numbers = [t for t in done if t["kind"] == "number" and t.get("value") is not None]
    charts = [_chart(t, a["notes"].get(t["title"], "")) for t in done if t["kind"] != "number"]
    cards = "".join(f'<div class="card"><div class="lab">{esc(t["title"])}</div><div class="num">{change.number(t["value"], t["percent"])}</div></div>' for t in numbers)
    sections = [f'<section><h2>Main findings</h2><ul class="find">{"".join(f"<li>{esc(x)}</li>" for x in findings)}</ul></section>',
                f'<section><h2>Charts</h2><div class="grid">{"".join(charts)}</div></section>']
    if changed and changed["explained_by"]:
        f = changed["explained_by"][0]
        sections.append(f"<section><h2>Where the change from {esc(changed['a'])} to {esc(changed['b'])} happened</h2>"
                        + _table([f["column"], changed["a"], changed["b"], "Change", "Share of change %"],
                                 [[p["value"], p[changed["a"]], p[changed["b"]], p["change"], p["share_of_change_pct"]] for p in f["parts"]])
                        + f'<p class="note">{esc(" ".join(changed["notes"]))}</p></section>')
    strong = [c for c in ds.profile.get("correlations", []) if abs(c["r"]) >= 0.3][:8]
    if strong:
        sections.append("<section><h2>Numbers that move together</h2>" + _table(["Column", "Column", "Correlation"], [[c["a"], c["b"], c["r"]] for c in strong]) + "</section>")
    sections.append(f"<section><h2>Data quality: {quality['score']}/100</h2>" + (_table(
        ["Severity", "Column", "Problem", "Suggested fix"], [[i["severity"], i["column"] or "(whole table)", i["problem"], i["suggested_fix"].replace("_", " ")]
                                                           for i in quality["issues"]]) if quality["issues"] else "<p>No problems found.</p>") + "</section>")
    sections.append("<section><h2>How to read this</h2><p>Every number comes from a query that ran on the data; open “Numbers and query” under a chart to see it. "
                    "Differences were tested and corrected for the number of columns tried. They show association, not cause.</p></section>")
    title = f"{ds.file_name}: first analysis"
    return _PAGE.replace("{{title}}", esc(title)).replace("{{sub}}", esc(
        f"{ds.rows:,} rows, {ds.columns} columns · focus: {m.label} · made with QueryMind on {datetime.now():%d %B %Y}")).replace(
        "{{body}}", f'<div class="cards">{cards}</div>' + "".join(sections))


_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>{{title}}</title><style>
:root{color-scheme:light dark;--page:#f9f9f9;--card:#fff;--ink:#191919;--soft:#666;--grid:#e7e7e7;--base:#c2c2c2;--edge:rgba(11,11,11,.1);--s:#257de0}
@media (prefers-color-scheme:dark){:root{--page:#0b0b0b;--card:#191919;--ink:#efefef;--soft:#9c9c9c;--grid:#303030;--base:#474747;--edge:rgba(255,255,255,.1);--s:#338ced}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1080px;margin:0 auto;padding:40px 20px 64px}h1{font-size:30px;line-height:1.2;margin:0;overflow-wrap:anywhere}h2{font-size:20px;margin:40px 0 12px}
.sub,.note,.lab{color:var(--soft);font-size:14px}.sub{margin:6px 0 24px}.note{margin:8px 0 0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.card,figure{background:var(--card);border:1px solid var(--edge);border-radius:12px;padding:16px}.num{font-size:28px;font-weight:600}
.find{margin:0;padding-left:20px;max-width:75ch}.find li{margin:8px 0}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;align-items:start}.wide{grid-column:1/-1}figure{margin:0;min-width:0}
figcaption{font-weight:600;margin-bottom:12px}svg{display:block;width:100%;height:auto}
svg text{font-size:13px;fill:var(--soft)}svg .v{fill:var(--ink)}.s{fill:var(--s)}.g{stroke:var(--grid)}.b{stroke:var(--base)}
.l{fill:none;stroke:var(--s);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}.d{fill:var(--s);stroke:var(--card);stroke-width:2;opacity:0}.d.on,.p:hover .d{opacity:1}
.m:hover .s{opacity:.8}details{margin-top:12px;font-size:14px}summary{cursor:pointer;color:var(--soft)}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}
.scroll{overflow-x:auto;margin-top:8px}table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 14px 6px 0;border-bottom:1px solid var(--grid)}th{color:var(--soft);font-weight:500}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--page);padding:4px 8px;border-radius:6px;font-size:13px;display:none;z-index:9}
@media (max-width:760px){.grid{grid-template-columns:minmax(0,1fr)}h1{font-size:24px}svg text{font-size:14px}.plot{overflow-x:auto}.wide svg{min-width:640px}}
@media print{details{display:none}figure,.card{break-inside:avoid}}
</style></head><body><main><h1>{{title}}</h1><p class="sub">{{sub}}</p>{{body}}</main><div id="tip"></div><script>
const tip=document.getElementById('tip');document.addEventListener('pointermove',e=>{const m=e.target.closest('.m');
if(!m){tip.style.display='none';return}tip.textContent=m.dataset.tip;tip.style.display='block';
tip.style.left=Math.min(e.clientX+12,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=(e.clientY-34)+'px'});
</script></body></html>"""
