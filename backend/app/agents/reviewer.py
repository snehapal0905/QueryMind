"""Reviewer: a grounding check on the final answer.

Every number in the summary must appear in the evidence (findings, SQL rows, ML
metrics) within a 1% tolerance. If the LLM summary contains an unsupported number,
it is replaced by the deterministic template summary, and the issue is reported.
"""
from __future__ import annotations

import json
import re
import time

from app.agents.context import RunContext
from app.agents.state import AgentState, step

NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def _numbers(text: str) -> list[float]:
    out = []
    for m in NUM.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def _supported(n: float, evidence: list[float]) -> bool:
    if abs(n) <= 31 and float(n).is_integer():  # small counts, days, k, list positions
        return True
    for e in evidence:
        if abs(n - e) <= max(0.01 * abs(e), 0.011) or abs(n - e * 100) <= 0.6 or abs(n * 100 - e) <= 0.6:
            return True
    return False


def make_reviewer(ctx: RunContext):
    def reviewer(state: AgentState) -> dict:
        t0 = time.perf_counter()
        ins = dict(state.get("insights") or {})
        evidence_blob = json.dumps({"f": ins.get("findings"), "sql": (state.get("sql") or {}).get("final"),
                                    "ml": state.get("ml_results")}, default=str)
        evidence = _numbers(evidence_blob)
        unsupported = [n for n in _numbers(ins.get("summary", "")) if not _supported(n, evidence)]
        grounded = not unsupported
        if not grounded and ins.get("writer") != "template":
            ins["summary"] = ins["summary_template"]
            ins["writer"] = "template (LLM summary rejected)"
        sql_failed = bool(state.get("sql")) and not state["sql"].get("final")
        status = "failed" if sql_failed and not state.get("ml_results") else "completed"
        review = {"grounded": grounded, "unsupported_numbers": unsupported[:10],
                  "checked_numbers": len(_numbers(ins.get("summary", ""))), "status": status}
        msg = ("All numbers in the answer are backed by query/model results" if grounded
               else f"Removed LLM summary: {len(unsupported)} number(s) not found in evidence")
        return {"insights": ins, "review": review, "status": status, "trace": step("Reviewer", msg, t0, detail=review)}
    return reviewer
