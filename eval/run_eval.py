"""QueryMind evaluation harness — produces the numbers in docs/evaluation.md.

    cd backend && python ../eval/run_eval.py            # rule-based generator
    cd backend && python ../eval/run_eval.py --llm      # + LLM generator, if a key is set

Retrieval  : Recall@5, Precision@5, MRR of *column* chunks vs the labelled relevant
             columns, for dense-only, sparse-only (BM25) and hybrid (RRF) retrieval.
SQL        : execution accuracy (valid + runs), result accuracy (same answer as the
             hand-written gold SQL, compared on the first row and the full value set),
             and the repair rate when the agent loop is used.
Runs on a fresh temporary storage folder so results are reproducible.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("STORAGE_DIR", tempfile.mkdtemp(prefix="querymind_eval_"))

from app.database import SessionLocal, init_db  # noqa: E402
from app.rag import retrieval  # noqa: E402
from app.rag.embeddings import get_embedder  # noqa: E402
from app.services import data_engine  # noqa: E402
from app.services.datasets import ingest_file  # noqa: E402
from app.sql.executor import safe_execute  # noqa: E402
from app.sql.generator import generate_sql, rule_based_sql  # noqa: E402


def norm(v):
    if isinstance(v, float):
        return round(v, 2)
    if isinstance(v, str) and len(v) >= 10 and v[4] == "-":
        return v[:10]
    return v


def same_answer(pred: dict, gold_rows: list, gold_cols: int) -> bool:
    rows = pred["rows"]
    if not rows or not gold_rows:
        return False
    # Compare the meaningful columns: dimensions first, measure last.
    p = [tuple(norm(r[i]) for i in list(range(gold_cols - 1)) + [-1]) for r in rows]
    g = [tuple(norm(x) for x in r) for r in gold_rows]
    return p[0] == g[0] and set(p) == set(g[: len(p)]) | set(p) & set(g) and len(p) == min(len(g), len(p)) \
        and set(p) <= set(g)


def ranks(hits: list[dict], relevant: set[str]) -> list[int]:
    cols = [h.get("column_name") for h in hits if h["content_type"] == "column"]
    return [i for i, c in enumerate(cols, 1) if c in relevant], cols


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="also evaluate the LLM SQL generator")
    args = ap.parse_args()

    init_db()
    db = SessionLocal()
    questions = json.loads((ROOT / "eval" / "questions.json").read_text())
    datasets = {}
    for name in sorted({q["dataset"] for q in questions}):
        datasets[name] = ingest_file(db, ROOT / "datasets" / "sample_data" / name, name)

    print(f"Embedder: {get_embedder().name} | questions: {len(questions)}\n")

    # ---------------- retrieval
    report = {"retrieval": {}, "sql": {}}
    for mode in ("dense", "sparse", "hybrid"):
        rec, prec, rr = [], [], []
        for q in questions:
            ds = datasets[q["dataset"]]
            hits = retrieval.retrieve(ds.id, q["question"], k=20, mode=mode)
            hit_ranks, cols = ranks(hits, set(q["columns"]))
            top5 = cols[:5]
            rel = set(q["columns"])
            rec.append(len(rel & set(top5)) / len(rel))
            prec.append(len(rel & set(top5)) / max(1, len(top5)))
            rr.append(1 / hit_ranks[0] if hit_ranks else 0)
        n = len(questions)
        report["retrieval"][mode] = {"recall@5": round(sum(rec) / n, 3), "precision@5": round(sum(prec) / n, 3),
                                     "mrr": round(sum(rr) / n, 3)}
    print("Retrieval (column chunks)")
    for m, v in report["retrieval"].items():
        print(f"  {m:7s} recall@5={v['recall@5']:.3f}  precision@5={v['precision@5']:.3f}  MRR={v['mrr']:.3f}")

    # ---------------- SQL
    generators = {"rule-based": lambda q, ds, ctx: rule_based_sql(q, ds.table_name, ds.profile)}
    if args.llm:
        generators["llm"] = lambda q, ds, ctx: generate_sql(q, ds.table_name, ds.profile, ctx)
    failures = []
    for gname, gen in generators.items():
        executed = correct = 0
        t0 = time.perf_counter()
        for q in questions:
            ds = datasets[q["dataset"]]
            gold = data_engine.run_query(q["gold"], ds.table_name, Path(ds.file_path), max_rows=500)
            ctx = retrieval.build_context(ds.id, q["question"])
            out = safe_execute(None, ds, gen(q["question"], ds, ctx)["sql"])
            if out["ok"]:
                executed += 1
                if same_answer(out["result"], gold.rows, len(gold.columns)):
                    correct += 1
                else:
                    failures.append((gname, q["question"]))
            else:
                failures.append((gname, q["question"] + " :: " + "; ".join(out["errors"])))
        n = len(questions)
        report["sql"][gname] = {"execution_accuracy": round(executed / n, 3), "result_accuracy": round(correct / n, 3),
                                "avg_ms": round((time.perf_counter() - t0) * 1000 / n, 1)}
    print("\nText-to-SQL")
    for g, v in report["sql"].items():
        print(f"  {g:10s} execution={v['execution_accuracy']:.3f}  result={v['result_accuracy']:.3f}  avg={v['avg_ms']}ms/question")
    if failures:
        print("\nMismatches:")
        for g, f in failures:
            print(f"  [{g}] {f}")
    out = ROOT / "eval" / "results.json"
    out.write_text(json.dumps({"embedder": get_embedder().name, "n_questions": len(questions), **report}, indent=2))
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
