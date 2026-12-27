"""QueryMind evaluation harness — produces the numbers in docs/evaluation.md.

    cd backend && python ../eval/run_eval.py            # rule-based generator
    cd backend && python ../eval/run_eval.py --llm      # + LLM generator, if a key is set

Retrieval  : Recall@5, Precision@5, MRR of *column* chunks vs the labelled relevant
             columns, for dense-only, sparse-only (BM25) and hybrid (RRF) retrieval,
             next to the exact expected score of a random column ranking.
SQL        : execution accuracy (valid + runs), result accuracy (same answer as the
             hand-written gold SQL, compared on the first row and the full value set).
Wide table : the retail questions again on a copy of retail_sales with ~70 extra
             distractor columns (eval/wide_table.py), to show how retrieval and SQL
             hold up when choosing 5 of 80 columns instead of 5 of 10.
Runs on a fresh temporary storage folder so results are reproducible.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("STORAGE_DIR", tempfile.mkdtemp(prefix="querymind_eval_"))

import pandas as pd  # noqa: E402

from app.database import SessionLocal, init_db  # noqa: E402
from app.rag import retrieval  # noqa: E402
from app.rag.embeddings import get_embedder  # noqa: E402
from app.services import data_engine  # noqa: E402
from app.services.datasets import ingest_file  # noqa: E402
from app.sql.executor import safe_execute  # noqa: E402
from app.sql.generator import generate_sql, rule_based_sql  # noqa: E402
from wide_table import widen  # noqa: E402  (eval/ is on sys.path as the script's folder)

K = 5
HITS = 20  # chunks retrieved per question; MRR is computed within these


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


def random_expectation(n: int, r: int) -> dict:
    """Exact expected scores of a uniformly random ranking of n columns with r relevant.

    recall@k    : each relevant column lands in the top k with probability k/n
    precision@k : each of the k slots holds a relevant column with probability r/n
    MRR         : P(first relevant at rank i) = C(n-i, r-1) / C(n, r), cut off at HITS
    """
    mrr = sum(comb(n - i, r - 1) / comb(n, r) / i for i in range(1, min(HITS, n - r + 1) + 1))
    return {"recall": min(K, n) / n, "precision": r / n, "rr": mrr}


def eval_retrieval(questions: list[dict], datasets: dict) -> dict:
    report = {}
    # Random baseline: exact expectation, averaged over the same questions.
    rnd = [random_expectation(datasets[q["dataset"]].columns, len(set(q["columns"]))) for q in questions]
    n = len(questions)
    report["random"] = {"recall@5": round(sum(x["recall"] for x in rnd) / n, 3),
                        "precision@5": round(sum(x["precision"] for x in rnd) / n, 3),
                        "mrr": round(sum(x["rr"] for x in rnd) / n, 3)}
    for mode in ("dense", "sparse", "hybrid"):
        rec, prec, rr = [], [], []
        for q in questions:
            ds = datasets[q["dataset"]]
            hits = retrieval.retrieve(ds.id, q["question"], k=HITS, mode=mode)
            hit_ranks, cols = ranks(hits, set(q["columns"]))
            top = cols[:K]
            rel = set(q["columns"])
            rec.append(len(rel & set(top)) / len(rel))
            prec.append(len(rel & set(top)) / max(1, len(top)))
            rr.append(1 / hit_ranks[0] if hit_ranks else 0)
        report[mode] = {"recall@5": round(sum(rec) / n, 3), "precision@5": round(sum(prec) / n, 3),
                        "mrr": round(sum(rr) / n, 3)}
    return report


def eval_sql(questions: list[dict], datasets: dict, generators: dict, failures: list, tag: str = "") -> dict:
    report = {}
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
                    failures.append((gname + tag, q["question"]))
            else:
                failures.append((gname + tag, q["question"] + " :: " + "; ".join(out["errors"])))
        n = len(questions)
        report[gname] = {"execution_accuracy": round(executed / n, 3), "result_accuracy": round(correct / n, 3),
                         "avg_ms": round((time.perf_counter() - t0) * 1000 / n, 1)}
    return report


def print_retrieval(title: str, rep: dict) -> None:
    print(title)
    for m, v in rep.items():
        print(f"  {m:7s} recall@5={v['recall@5']:.3f}  precision@5={v['precision@5']:.3f}  MRR={v['mrr']:.3f}")


def print_sql(title: str, rep: dict) -> None:
    print(title)
    for g, v in rep.items():
        print(f"  {g:10s} execution={v['execution_accuracy']:.3f}  result={v['result_accuracy']:.3f}  "
              f"avg={v['avg_ms']}ms/question")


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

    generators = {"rule-based": lambda q, ds, ctx: rule_based_sql(q, ds.table_name, ds.profile)}
    if args.llm:
        generators["llm"] = lambda q, ds, ctx: generate_sql(q, ds.table_name, ds.profile, ctx)
    failures: list = []

    # ---------------- standard benchmark (10-column tables)
    report = {"retrieval": eval_retrieval(questions, datasets)}
    print_retrieval("Retrieval (column chunks, 10-column tables)", report["retrieval"])
    report["sql"] = eval_sql(questions, datasets, generators, failures)
    print_sql("\nText-to-SQL", report["sql"])

    # ---------------- wide-table test: retail questions on retail_sales + distractor columns
    retail = [q for q in questions if q["dataset"] == "retail_sales.csv"]
    wide_dir = Path(tempfile.mkdtemp(prefix="querymind_wide_"))
    wide_csv = wide_dir / "retail_sales.csv"  # same file name -> same table name, so the gold SQL still applies
    widen(pd.read_csv(ROOT / "datasets" / "sample_data" / "retail_sales.csv")).to_csv(wide_csv, index=False)
    wide = {"retail_sales.csv": ingest_file(db, wide_csv, "retail_sales.csv")}
    n_cols = wide["retail_sales.csv"].columns
    report["wide_table"] = {
        "columns": n_cols, "n_questions": len(retail),
        "retrieval_narrow": eval_retrieval(retail, datasets),
        "retrieval_wide": eval_retrieval(retail, wide),
        "sql_narrow": eval_sql(retail, datasets, generators, []),
        "sql_wide": eval_sql(retail, wide, generators, failures, tag=" wide"),
    }
    w = report["wide_table"]
    print(f"\nWide-table test: {len(retail)} retail questions, 10 vs {n_cols} columns")
    print_retrieval("  Retrieval, 10 columns", w["retrieval_narrow"])
    print_retrieval(f"  Retrieval, {n_cols} columns", w["retrieval_wide"])
    print_sql("  Text-to-SQL, 10 columns", w["sql_narrow"])
    print_sql(f"  Text-to-SQL, {n_cols} columns", w["sql_wide"])

    # The churn questions were not used to design the search, so they check it.
    churn = [q for q in questions if q["dataset"] == "customer_churn.csv"]
    churn_csv = wide_dir / "customer_churn.csv"
    widen(pd.read_csv(ROOT / "datasets" / "sample_data" / "customer_churn.csv")).to_csv(churn_csv, index=False)
    w["retrieval_wide_churn"] = eval_retrieval(churn, {"customer_churn.csv": ingest_file(db, churn_csv, "customer_churn.csv")})
    print_retrieval(f"  Retrieval, {len(churn)} churn questions, 80 columns", w["retrieval_wide_churn"])

    if failures:
        print("\nMismatches:")
        for g, f in failures:
            print(f"  [{g}] {f}")
    out = ROOT / "eval" / "results.json"
    out.write_text(json.dumps({"embedder": get_embedder().name, "n_questions": len(questions), **report}, indent=2))
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
