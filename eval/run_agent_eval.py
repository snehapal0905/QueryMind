"""Score the open-ended agent on questions with gold SQL answers.

    python eval/run_agent_eval.py --model ollama:qwen3.5:2b
    python eval/run_agent_eval.py --model builtin

An answer passes when its text contains every gold value (numbers up to the rounding used in the
gold query, words case-insensitively). `flagged` counts wrong answers the number check marked, so
wrong-and-unflagged is the number that matters most for trust.
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--model", default="builtin")
p.add_argument("--only", default="", help="comma-separated question ids")
p.add_argument("--questions", default="agent_questions.json", help="file in eval/")
p.add_argument("--data", default="", help="folder of CSV files to load instead of the samples")
p.add_argument("--no-draft", action="store_true", help="local models: leave out the rule-based draft query")
p.add_argument("--out", default="")
args = p.parse_args()

os.environ.update(STORAGE_DIR=tempfile.mkdtemp(prefix="qm_eval_"), EMBEDDING_BACKEND="hashing", DATABASE_URL="")
os.environ["LLM_PROVIDER"] = args.model.split(":")[0] if args.model != "builtin" else "none"
sys.path.insert(0, str(ROOT / "backend"))

from app.agents import autopilot  # noqa: E402
from app.database import SessionLocal, init_db  # noqa: E402
from app.database.models import AgentSession  # noqa: E402
from app.services import catalog  # noqa: E402
from app.services.datasets import ingest_file  # noqa: E402

if args.no_draft:
    autopilot._draft = lambda *_: ""


def matches(gold, text: str) -> bool:
    if isinstance(gold, str):
        return gold.lower() in text.lower()
    digits = len(str(gold).split(".")[1]) if isinstance(gold, float) and not gold.is_integer() else 0
    numbers = [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)]
    # "0.36" is as right as "36%"
    if gold < 0 and not re.search(r"-\d|−\d|decreas|declin|drop|fell|fall|down|lower|less", text.lower()):
        return False  # right size, wrong direction
    return any(abs(n - abs(gold)) <= 0.51 * 10 ** -digits or (0 < n < 1 and abs(100 * n - abs(gold)) <= 0.51 * 10 ** -digits)
               for n in numbers)


init_db()
db = SessionLocal()
files = sorted(Path(args.data).glob("*.csv")) if args.data else [
    ROOT / "datasets" / "sample_data" / f"{name}.csv" for name in ("retail_sales", "customer_churn")]
for f in files:
    ingest_file(db, f, f.name, index=False)

questions = json.loads((ROOT / "eval" / args.questions).read_text(encoding="utf-8"))
only = {x for x in args.only.split(",") if x}
rows = []
for q in [q for q in questions if not only or q["id"] in only]:
    gold = catalog.execute(db, q["gold"])["result"]["rows"][0]
    session = AgentSession(title=q["id"], events=[])
    db.add(session)
    db.commit()
    t0 = time.perf_counter()
    events = list(autopilot.send(db, session, q["question"], args.model))
    final = next((e for e in reversed(events) if e["type"] in {"message", "error"}), {"text": ""})
    ok = all(matches(g, final["text"]) for g in gold)
    rows.append({"id": q["id"], "kind": q["kind"], "ok": ok, "flagged": bool(final.get("unsupported")), "gold": gold,
                 "answer": final["text"][:400], "tool_calls": sum(e["type"] == "tool_call" for e in events),
                 "seconds": round(time.perf_counter() - t0, 1)})
    print(json.dumps(rows[-1], ensure_ascii=True), flush=True)

wrong = [r for r in rows if not r["ok"]]
summary = {"model": args.model, "draft": not args.no_draft, "correct": len(rows) - len(wrong), "questions": len(rows),
           "wrong_and_flagged": sum(r["flagged"] for r in wrong), "wrong_unflagged": sum(not r["flagged"] for r in wrong),
           "median_seconds": sorted(r["seconds"] for r in rows)[len(rows) // 2]}
print(json.dumps(summary))
if args.out:
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
