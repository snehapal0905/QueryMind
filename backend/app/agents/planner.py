"""Planner agent: turn the question into a list of tasks (and an ML target if needed).

LLM mode returns a JSON plan; the deterministic planner is used without a key and as
a safety net. Either way the plan is *validated* against the dataset (target column
must exist, forecasting needs a date column) before anything runs.
"""
from __future__ import annotations

import re
import time

from app.agents.context import RunContext
from app.agents.state import ML_TASKS, AgentState, step
from app.llm import client as llm
from app.ml.task_detection import detect_tasks, pick_target

PLANNER_SYSTEM = """You are the planner of QueryMind, an AI data scientist.
Choose ONLY the tasks needed to answer the question, from:
- "sql": aggregate / filter / rank / compare / trend questions answered with SQL
- "prediction": train a model to predict a target column (classification or regression)
- "anomaly_detection": find unusual rows
- "clustering": segment rows into groups of similar records
- "forecasting": predict future values of a measure over time
Return JSON: {"tasks": [...], "target": "<column or null>", "reasoning": "<one sentence>"}"""

OVERVIEW = r"analy[sz]e (this|the|my) (data|dataset)|full analysis|overview|explore|insights|tell me about"


def rule_plan(question: str, profile: dict) -> dict:
    q = question.lower()
    tasks = detect_tasks(question)
    has_date = any(c["semantic_type"] == "datetime" for c in profile["column_profiles"])
    if "prediction" in tasks and re.search(r"\b(by|per|across)\b|\b(?:are|is|do|does)\b.*\bor\b.*\b(?:more|less)\b", q) and not re.search(
            r"predict|classif|model|driv|affect|influenc|importance|regression|estimate", q):
        # "Which customers are likely to leave, by contract?" compares rates; no model is asked for.
        tasks = ["sql"] + [t for t in tasks if t != "prediction"]
    if re.search(OVERVIEW, q):
        tasks = ["sql", "anomaly_detection"] + (["forecasting"] if has_date else []) + \
                [t for t in tasks if t not in {"anomaly_detection", "forecasting"}]
    sql_words = r"which|what|how many|how much|top|highest|lowest|most|least|average|total|sum|count|by |per |compare|trend|share|rate|breakdown"
    if not tasks or (re.search(sql_words, q) and "prediction" not in tasks and "clustering" not in tasks):
        tasks = ["sql"] + [t for t in tasks if t != "sql"]
    if "forecasting" in tasks and not has_date:
        tasks.remove("forecasting")
    if "forecasting" in tasks and not re.search(OVERVIEW, q) and re.search(r"forecast|predict|project(?:ion|ed)|\bwill\b|next (?:\w+ )?(?:day|week|month|quarter|year)", q):
        tasks = ["forecasting"]  # its filters and groups are read there; an extra query would only repeat the past
    target = pick_target(question, profile) if "prediction" in tasks else None
    if "prediction" in tasks and target is None:
        tasks.remove("prediction")
    plan = {"tasks": list(dict.fromkeys(tasks)) or ["sql"], "target": target,
            "reasoning": f"Keyword intent detection matched: {', '.join(tasks) or 'sql'}.", "planner": "rule-based"}
    if re.search(OVERVIEW, q):
        plan["sql_question"] = overview_sql_question(profile)
    return plan


def overview_sql_question(profile: dict) -> str:
    """For 'analyse this dataset' requests, pick a sensible headline breakdown."""
    cats = [c["name"] for c in profile["column_profiles"] if c["semantic_type"] == "categorical"]
    dim = next((c for c in cats if "segment" in c.lower()), cats[0] if cats else None)
    names = " ".join(c["name"] for c in profile["column_profiles"]).lower()
    measure = "revenue" if re.search(r"price|revenue|sales|amount", names) else "count"
    return f"{measure} by {dim.replace('_', ' ')}" if dim else "how many rows"


def _validate(plan: dict, profile: dict, question: str) -> dict:
    names = {c["name"] for c in profile["column_profiles"]}
    tasks = [t for t in plan.get("tasks", []) if t in ("sql",) + ML_TASKS]
    target = plan.get("target")
    if "prediction" in tasks and target not in names:
        target = pick_target(question, profile)
        if target is None:
            tasks.remove("prediction")
    if "forecasting" in tasks and not any(c["semantic_type"] == "datetime" for c in profile["column_profiles"]):
        tasks.remove("forecasting")
    plan.update(tasks=tasks or ["sql"], target=target if "prediction" in tasks else None)
    if re.search(OVERVIEW, question.lower()):
        plan["sql_question"] = overview_sql_question(profile)
    return plan


def make_planner(ctx: RunContext):
    def planner(state: AgentState) -> dict:
        t0 = time.perf_counter()
        profile = ctx.dataset.profile
        plan = None
        if llm.is_available():
            cols = ", ".join(f"{c['name']} ({c['semantic_type']})" for c in profile["column_profiles"])
            try:
                out = llm.complete_json(PLANNER_SYSTEM, f"QUESTION: {state['question']}\nCOLUMNS: {cols}")
                plan = {"tasks": out.get("tasks", []), "target": out.get("target"),
                        "reasoning": out.get("reasoning", ""), "planner": llm.model_name()}
            except llm.LLMUnavailable:
                plan = None
        plan = _validate(plan, profile, state["question"]) if plan else rule_plan(state["question"], profile)
        summary = "Plan: " + " → ".join(plan["tasks"]) + (f" (target: {plan['target']})" if plan.get("target") else "")
        return {"plan": plan, "trace": step("Planner", summary, t0, detail=plan)}
    return planner
