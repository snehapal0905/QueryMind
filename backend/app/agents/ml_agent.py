"""ML Agent: run the ML workflows the planner selected. The LLM never 'predicts';
scikit-learn / statsmodels do the computation and return measured metrics."""
from __future__ import annotations

import time

from app.agents.context import RunContext
from app.agents.state import ML_TASKS, AgentState, step
from app.services import ml_service


def make_ml_agent(ctx: RunContext):
    def ml_agent(state: AgentState) -> dict:
        t0 = time.perf_counter()
        plan = state["plan"]
        results, notes, steps = {}, [], []
        for task in [t for t in plan["tasks"] if t in ML_TASKS]:
            t1 = time.perf_counter()
            try:
                if task == "prediction":
                    res = ml_service.run_prediction(ctx.db, ctx.dataset, plan["target"])
                    msg = (f"{res['task'].title()} on '{plan['target']}': compared {len(res['models'])} models, "
                           f"best = {res['best_model']}")
                elif task == "anomaly_detection":
                    res = ml_service.run_anomaly(ctx.db, ctx.dataset)
                    msg = f"Isolation Forest flagged {res['isolation_forest_count']} rows ({res['anomaly_pct']}%)"
                elif task == "clustering":
                    res = ml_service.run_clustering(ctx.db, ctx.dataset)
                    msg = f"K-Means chose k={res['best_k']} by silhouette"
                else:
                    res = ml_service.run_forecast(ctx.db, ctx.dataset, state["question"])
                    msg = f"Forecast {res['measure']} for {res['horizon']} {res['grain']}(s); best = {res['best_model']}"
                results[task] = res
                steps += step("ML Agent", msg, t1, detail={"task": task})
            except (ValueError, KeyError) as exc:
                notes.append(str(exc))
                steps += step("ML Agent", f"{task} skipped: {exc}", t1, status="failed")
        if not steps:
            steps = step("ML Agent", "No ML task requested", t0, status="skipped")
        return {"ml_results": results, "ml_errors": notes, "trace": steps}
    return ml_agent
