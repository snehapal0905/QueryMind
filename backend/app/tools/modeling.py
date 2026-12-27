"""Tools that train, apply and explain models."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from app.agents.charts import charts_from_ml
from app.services import catalog, explore, ml_service, model_registry
from app.sql import subset
from app.tools.data import DatasetRef, Where, frame, save_frame
from app.tools.registry import ToolContext, ToolError, tool


@tool(risk="write", core=True)
def train_model(ctx: ToolContext, dataset: DatasetRef,
                target: Annotated[str, Field(description="Column to predict")],
                features: Annotated[list[str] | None, Field(description="Input columns; default all suitable ones")] = None,
                thorough: Annotated[bool, Field(description="Also try more algorithms and a stacked ensemble (slower)")] = False) -> dict:
    """Train and compare several models to predict a column, save the best one, and report held-out accuracy and the main drivers. Leave out features that would not be known at prediction time."""
    _, ds, _ = frame(ctx, dataset)
    model, res = model_registry.train(ctx.db, ds, target, features=features, thorough=thorough)
    ctx.charts += charts_from_ml({"prediction": res})
    return {"model_id": model.id, "task": res["task"], "best_model": res["best_model"], "why": res["selection_reason"],
            "test_metrics": res["best_metrics"], "calibration": res["calibration"], "positive_class": res["positive_class"],
            **({"warning": res["giveaway"]["text"]} if res["giveaway"] else {}),
            "top_features": res["feature_importance"][:6], "rows_used": res["rows_used"],
            "leaderboard": [{"model": m["model"], "cv": m["cv_score"], **m["test_metrics"]} for m in res["models"]]}


@tool()
def decision_tree(ctx: ToolContext, dataset: DatasetRef,
                  target: Annotated[str, Field(description="Column to explain or predict")],
                  depth: Annotated[int, Field(ge=1, le=5, description="Questions asked in a row")] = 3, where: Where = None) -> dict:
    """Grow one small decision tree and return it as readable rules, with its score on held-out rows. Use it when the rules themselves are wanted; train_model usually predicts better."""
    from app.ml import tree
    _, ds, df = frame(ctx, dataset, where)
    if target not in df.columns:
        raise ToolError(f"Unknown column '{target}'. Columns: {', '.join(df.columns)}.")
    return {**tree.grow(df, ds.profile, target, depth), **({"only_rows_where": subset.words(where)} if where else {})}


@tool(risk="write")
def rank_at_risk(ctx: ToolContext, dataset: DatasetRef,
                 target: Annotated[str, Field(description="Yes/no column, such as churn")],
                 limit: Annotated[int, Field(ge=1, le=50)] = 10, where: Where = None) -> dict:
    """List the rows most likely to turn "yes" among those where it has not happened yet, such as customers likely to churn. Uses the saved model for this column, or trains one."""
    name, ds, df = frame(ctx, dataset)
    if target not in df.columns:
        raise ToolError(f"Unknown column '{target}'. Columns: {', '.join(df.columns)}.")
    if df[target].nunique() != 2:
        raise ToolError(f"'{target}' needs exactly two values, such as yes and no.")
    df = df[df[target].notna()].reset_index(names="row")
    model = next((m for m in model_registry.listing(ctx.db) if m.dataset_id == ds.id and m.target == target), None)
    if model is None:
        m = explore.focus_measure(name, catalog.columns(ds), f"{target}_rate")
        same = explore.duplicates(df, catalog.columns(ds), m, Path(ds.file_path), name) if len(df) == ds.rows else []
        usable = [c["name"] for c in catalog.columns(ds) if c["name"] not in {target, *same} and c["semantic_type"] in {"numeric", "categorical", "boolean"}]
        model, _ = model_registry.train(ctx.db, ds, target, features=usable)
    yes = str(model.card["positive_class"])
    df["chance"] = model_registry.chances(ctx.db, model, df)
    open_rows = df[df[target].astype(str) != yes]
    if where:
        open_rows = open_rows[open_rows["row"].isin(frame(ctx, dataset, where)[2].index)]
    top = open_rows.nlargest(limit, "chance")
    ids = [c["name"] for c in catalog.columns(ds) if c["semantic_type"] in {"identifier", "text"} and df[c["name"]].is_unique]
    label = ids[0] if ids else "row"
    facts = [f["feature"] for f in model.card["top_features"] if f["feature"] in df.columns][:3]
    plain = lambda v: v.item() if hasattr(v, "item") else v  # noqa: E731
    return {"target": target, "meaning": f"{target} = {yes}", **({"only_rows_where": subset.words(where)} if where else {}), "label_column": label, "considered": len(open_rows), "model_id": model.id,
            "rows": [{"row": int(r["row"]), **({label: plain(r[label])} if ids else {}), "chance": round(float(r["chance"]), 3),
                      "facts": {f: plain(r[f]) for f in facts}} for _, r in top.iterrows()],
            "test_metrics": model.metrics,
            "note": f"From {model.algorithm}, ROC AUC {model.metrics.get('roc_auc', 0):.2f} (0.5 is guessing, 1 is perfect). A 60% chance means about 6 in 10 "
                    "such rows end this way, so some of these will not. Use the list to decide whom to look at first."}


@tool()
def list_models(ctx: ToolContext) -> dict:
    """List saved models with their target, inputs and accuracy."""
    return {"models": [{"id": m.id, "name": m.name, "target": m.target, "algorithm": m.algorithm, "metrics": m.metrics,
                        "features": m.card.get("features")} for m in model_registry.listing(ctx.db)]}


@tool(risk="write")
def predict_with_model(ctx: ToolContext, model_id: int, dataset: DatasetRef) -> dict:
    """Score every row of a dataset with a saved model. Saves the predictions as a new dataset and warns if the data has drifted from the training data."""
    name, _, df = frame(ctx, dataset)
    out, notes = model_registry.predict(ctx.db, model_id, df)
    pred = [c for c in out.columns if c not in df.columns]
    first = out[pred[0]]
    overview = (first.value_counts().head(10).to_dict() if first.dtype == object or str(first.dtype).startswith("str")
                else {"mean": round(float(first.mean()), 4), "min": round(float(first.min()), 4), "max": round(float(first.max()), 4)})
    return {"new_dataset": save_frame(ctx, out, f"{name}_scored"), "prediction_columns": pred,
            "overview": {str(k): v for k, v in overview.items()}, **notes}


@tool()
def predict_one(ctx: ToolContext, model_id: int,
                values: Annotated[dict[str, str | float | int | bool | None], Field(description="Input column -> value")]) -> dict:
    """Predict for one example, e.g. "would a customer with 3 months tenure and a monthly contract churn?"."""
    import pandas as pd
    model = model_registry.get(ctx.db, model_id)
    unknown = [k for k in values if k not in model.card["features"]]
    if unknown:
        raise ToolError(f"Not inputs of this model: {', '.join(unknown)}. Inputs: {', '.join(model.card['features'])}.")
    out, notes = model_registry.predict(ctx.db, model_id, pd.DataFrame([values]))
    row = out.iloc[0]
    res = {c: (row[c].item() if hasattr(row[c], "item") else row[c]) for c in out.columns if c not in values}
    if notes["missing_inputs"]:
        res["assumed_typical_values_for"] = notes["missing_inputs"]
    return res


@tool(core=True)
def forecast(ctx: ToolContext, dataset: DatasetRef,
             measure: Annotated[str, Field(description='What to forecast in words, with filters or one group: "revenue", "average order value", "orders for the North region", "revenue by region"')] = "revenue",
             periods: Annotated[int, Field(ge=1, le=30)] = 3,
             grain: Literal["day", "week", "month", "quarter"] = "month") -> dict:
    """Forecast a measure over time. Tests several methods on earlier points in time and returns the best one's forecast with a range and its usual error."""
    _, ds, _ = frame(ctx, dataset)
    res = ml_service.run_forecast(ctx.db, ds, f"forecast {measure} by {grain}", periods)
    ctx.charts += charts_from_ml({"forecasting": res})
    return {"measure": res["measure_text"], "best_model": res["best_model"], "why": res["selection_reason"], "usual_error_pct": res["error_pct"],
            **({"groups": res["groups"]} if res["groups"] else {}), **({"notes": res["notes"]} if res["notes"] else {}),
            "forecast": res["forecast"], "recent_history": res["history"][-6:]}


@tool(core=True)
def find_anomalies(ctx: ToolContext, dataset: DatasetRef,
                   share: Annotated[float, Field(gt=0, le=0.2, description="Expected share of unusual rows")] = 0.01,
                   features: list[str] | None = None, where: Where = None) -> dict:
    """Find unusual rows and say which values make them unusual."""
    _, ds, df = frame(ctx, dataset, where)
    r = ml_service.run_anomaly(ctx.db, ds, share, features, df)
    ctx.charts += charts_from_ml({"anomaly_detection": r})
    return {**({"only_rows_where": subset.words(where)} if where else {}), "rows_scanned": r["rows_scanned"], "unusual_rows": r["isolation_forest_count"],
            "confirmed_by_second_method": r["high_confidence_count"], "main_drivers": r["top_drivers"],
            "examples": [{"row": a["row"], "reasons": a["reasons"], "values": a["values"]} for a in r["anomalies"][:8]],
            "note": "Unusual does not mean wrong or fraudulent; these rows need review."}


@tool(core=True)
def segment_rows(ctx: ToolContext, dataset: DatasetRef,
                 features: list[str] | None = None,
                 segments: Annotated[int | None, Field(ge=2, le=12, description="Leave empty to choose automatically")] = None,
                 where: Where = None) -> dict:
    """Group similar rows (for example customers) into segments and describe each one."""
    _, ds, df = frame(ctx, dataset, where)
    r = ml_service.run_clustering(ctx.db, ds, features, segments, df)
    ctx.charts += charts_from_ml({"clustering": r})
    score = next(s["silhouette"] for s in r["k_scores"] if s["k"] == r["best_k"])
    out = {**({"only_rows_where": subset.words(where)} if where else {}), "segments": r["clusters"], "why": r["selection_reason"]}
    if score < 0.25:
        out["note"] = f"Silhouette is only {score}: the segments overlap a lot, so treat them as a rough guide."
    return out
