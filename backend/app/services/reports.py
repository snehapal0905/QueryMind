"""Downloadable reports for an agent run: Markdown, PDF (ReportLab) and CSV (SQL rows)."""
from __future__ import annotations

import csv
import io

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle

from app.database.models import AgentRun, Dataset


def _sql_final(run: AgentRun) -> dict | None:
    return ((run.result or {}).get("sql") or {}).get("final")


def markdown(run: AgentRun, ds: Dataset) -> str:
    res = run.result or {}
    ins = res.get("insights") or {}
    lines = [f"# QueryMind analysis report", "", f"**Question:** {run.question}  ",
             f"**Dataset:** {ds.file_name} ({ds.rows:,} rows × {ds.columns} columns)  ",
             f"**Run:** #{run.id} · {run.started_at:%Y-%m-%d %H:%M} UTC · {run.status} · {run.duration_ms/1000:.1f}s", "",
             "## Summary", "", ins.get("summary", ""), "",
             *[f"> Note: {n}\n" for n in ins.get("notes") or []], "## Findings", ""]
    lines += [f"- {f['finding']}  \n  _Evidence: {f.get('evidence', '')}_" for f in ins.get("findings", [])]
    if ins.get("recommendations"):
        lines += ["", "## Recommendations", ""] + [f"- {r}" for r in ins["recommendations"]]
    if ins.get("limitations"):
        lines += ["", "## Limitations", ""] + [f"- {r}" for r in ins["limitations"]]
    final = _sql_final(run)
    if final:
        r = final["result"]
        lines += ["", "## SQL", "", "```sql", final["sql"], "```", "",
                  "| " + " | ".join(r["columns"]) + " |", "|" + "---|" * len(r["columns"])]
        lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in r["rows"][:25]]
    ml = res.get("ml_results") or {}
    if "prediction" in ml:
        p = ml["prediction"]
        lines += ["", f"## Model comparison — {p['target']} ({p['task']})", "", p["selection_reason"], "",
                  "| Model | CV score | " + " | ".join(p["best_metrics"]) + " |",
                  "|---|---|" + "---|" * len(p["best_metrics"])]
        lines += [f"| {m['model']} | {m['cv_score']} | " + " | ".join(str(m['test_metrics'].get(k)) for k in p["best_metrics"]) + " |"
                  for m in p["models"]]
    lines += ["", "## Agent trace", ""] + [f"{i}. **{t['agent']}** — {t['summary']} ({t['ms']} ms)"
                                            for i, t in enumerate(run.trace or [], 1)]
    review = res.get("review") or {}
    lines += ["", f"_Grounding check: {'passed' if review.get('grounded') else 'see trace'}. "
                  "All numbers come from executed SQL or trained models._"]
    return "\n".join(lines)


def pdf(run: AgentRun, ds: Dataset) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            title=f"QueryMind report #{run.id}")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=colors.HexColor("#4338ca"), alignment=0)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=colors.HexColor("#1e1b4b"))
    body, small = ss["BodyText"], ParagraphStyle("s", parent=ss["BodyText"], fontSize=8, textColor=colors.grey)
    esc = lambda t: str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")  # noqa: E731
    res = run.result or {}
    ins = res.get("insights") or {}
    story = [Paragraph("QueryMind AI — Analysis Report", h1),
             Paragraph(f"<b>Question:</b> {esc(run.question)}", body),
             Paragraph(f"<b>Dataset:</b> {esc(ds.file_name)} · {ds.rows:,} rows × {ds.columns} columns · run #{run.id}", body),
             Spacer(1, 6), Paragraph("Summary", h2), Paragraph(esc(ins.get("summary", "")), body),
             *[Paragraph(f"<i>Note: {esc(n)}</i>", body) for n in ins.get("notes") or []],
             Paragraph("Findings", h2)]
    for f in ins.get("findings", []):
        story.append(Paragraph(f"• {esc(f['finding'])}", body))
        story.append(Paragraph(f"Evidence: {esc(f.get('evidence', ''))}", small))
    for title, items in (("Recommendations", ins.get("recommendations")), ("Limitations", ins.get("limitations"))):
        if items:
            story.append(Paragraph(title, h2))
            story += [Paragraph(f"• {esc(i)}", body) for i in items]
    final = _sql_final(run)
    if final:
        r = final["result"]
        story += [Paragraph("SQL", h2), Preformatted(final["sql"], ParagraphStyle("code", fontName="Courier", fontSize=8))]
        data = [r["columns"]] + [[str(v)[:30] for v in row] for row in r["rows"][:20]]
        t = Table(data, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2ff")),
                               ("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey)]))
        story += [Spacer(1, 4), t]
    story += [Paragraph("Agent trace", h2)]
    story += [Paragraph(f"{i}. <b>{esc(t['agent'])}</b> — {esc(t['summary'])}", small) for i, t in enumerate(run.trace or [], 1)]
    doc.build(story)
    return buf.getvalue()


def csv_bytes(run: AgentRun) -> bytes:
    final = _sql_final(run)
    out = io.StringIO()
    w = csv.writer(out)
    if final:
        w.writerow(final["result"]["columns"])
        w.writerows(final["result"]["rows"])
    else:
        w.writerow(["finding", "evidence"])
        for f in ((run.result or {}).get("insights") or {}).get("findings", []):
            w.writerow([f["finding"], f.get("evidence", "")])
    return out.getvalue().encode("utf-8")
