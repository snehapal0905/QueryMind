"""Score the built-in mode (or a model) on everyday questions. See make_accuracy_set.py.

    python eval/run_accuracy.py --set dev                # shows every failure
    python eval/run_accuracy.py --set locked             # shows only the totals

right      : the correct value is stated, and for "which ..." it is the first one named.
warned     : not right, but the answer says that something was not understood. A spelling note alone does not count.
misleading : not right, and nothing warns the person. The number to bring down.
cautious   : how many of the right answers also carry a warning. Must stay low, or warnings stop meaning anything.
"""
import argparse
import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--set", default="dev", choices=["dev", "dev2", "dev3", "locked"])
p.add_argument("--model", default="builtin")
p.add_argument("--only", default="")
p.add_argument("--all", action="store_true", help="dev: show right answers too")
args = p.parse_args()
os.environ.update(STORAGE_DIR=tempfile.mkdtemp(prefix="qm_eval_"), EMBEDDING_BACKEND="hashing", DATABASE_URL="",
                  LLM_PROVIDER="none" if args.model == "builtin" else args.model.split(":")[0])
sys.path.insert(0, str(ROOT / "backend"))
sys.stdout.reconfigure(encoding="utf-8")

from app.agents import autopilot  # noqa: E402
from app.database import SessionLocal, init_db  # noqa: E402
from app.database.models import AgentSession  # noqa: E402
from app.services import catalog  # noqa: E402
from app.services.datasets import ingest_file  # noqa: E402

WARN = re.compile(r"(?m)^> (?!I read )|could not|couldn't|cannot|no column|does not have|doesn't have|not in (?:this|your) data", re.I)


def number_in(gold: float, text: str) -> bool:
    digits = len(str(gold).split(".")[1]) if not float(gold).is_integer() else 0
    slack = 0.51 * 10 ** -digits
    for raw in re.findall(r"(?<![\w.-])-?\d[\d,]*(?:\.\d+)?", text):
        n = float(raw.replace(",", ""))
        if abs(n - gold) <= slack or (0 < n <= 1 and abs(100 * n - gold) <= slack) or (0 < gold <= 1 and abs(n / 100 - gold) <= slack):
            return True
    return False


def first_named(gold: str, others: list[str], text: str) -> bool:
    at = {v: m.start() for v in {gold, *others} if (m := re.search(rf"(?<!\w){re.escape(v)}(?!\w)", text, re.I))}
    return gold in at and at[gold] == min(at.values())


init_db()
db = SessionLocal()
for f in (ROOT / "datasets/sample_data/retail_sales.csv", ROOT / "datasets/sample_data/customer_churn.csv", ROOT / "eval/data/student_marks.csv"):
    ingest_file(db, f, f.name, index=False)
renamed = {'"Student Name"': "student_name", '"Maths Marks"': "maths_marks", '"Science Marks"': "science_marks",
           '"English Marks"': "english_marks", '"Attendance %"': None}
student_cols = [c["name"] for c in catalog.columns(catalog.tables(db)["student_marks"])]
renamed['"Attendance %"'] = next(c for c in student_cols if c.lower().startswith("attendance"))

tally, by_kind, cautious = Counter(), {}, 0
for q in json.loads((ROOT / f"eval/accuracy_{args.set}.json").read_text(encoding="utf-8")):
    if args.only and q["id"] not in args.only.split(","):
        continue
    gold, sql = None, q["gold"]
    if sql:
        for old, new in renamed.items():
            sql = sql if old.strip('"') in student_cols else sql.replace(old, new)
        res = catalog.execute(db, sql)
        if not res.get("result"):
            sys.exit(f"gold query for {q['id']} failed: {res}")
        gold = res["result"]["rows"][0][0]
    session = AgentSession(title=q["id"], events=[])
    db.add(session)
    db.commit()
    events = list(autopilot.send(db, session, q["question"], args.model))
    final = next((e for e in reversed(events) if e["type"] in {"message", "error"}), {"text": ""})
    text = final["text"]
    shown = re.split(r"(?m)^> |\n\n\*", text)[0]
    warned = bool(WARN.search(text)) or bool(final.get("unsupported")) or final["type"] == "error"
    ran = next((e["result"].get("sql") or e["name"] for e in reversed(events) if e["type"] == "tool_result" and isinstance(e.get("result"), dict)), "")
    if gold is None:
        right = warned
    elif isinstance(gold, str):
        others = []
        if m := re.match(r'SELECT ("?[\w ]+"?) FROM (\w+)', sql):
            others = [str(r[0]) for r in catalog.execute(db, f"SELECT DISTINCT {m[1]} FROM {m[2]} WHERE {m[1]} IS NOT NULL")["result"]["rows"]]
        # Keeping only the rows with the right value names it without having compared anything.
        assumed = re.search(rf"WHERE[^;]*= '{re.escape(gold)}'", str(ran), re.I | re.S) is not None
        right = first_named(gold, others, shown) and not assumed
    else:
        right = number_in(float(gold), shown)
    verdict = "right" if right else "warned" if warned else "misleading"
    tally[verdict] += 1
    cautious += right and warned and gold is not None
    by_kind.setdefault(q["kind"], Counter())[verdict] += 1
    if args.set != "locked" and (args.all or not right or warned and gold is not None):
        print(f"[{q['id']} {verdict}] {q['question']}\n   gold: {gold}\n   said: {text[:700]!r}\n   ran:  {' '.join(str(ran).split())[:300]}")
print(json.dumps({"set": args.set, "model": args.model, **tally, "total": sum(tally.values()), "cautious": cautious,
                  "by_kind": {k: dict(v) for k, v in by_kind.items()}}))
