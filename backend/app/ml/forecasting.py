"""Time-series forecasting, tested on the past before it is trusted.

1. Read the question into one regular series (see sql/series.py).
2. Go back to several earlier points in time, forecast from each with only what was known then, and compare with what
   happened. The test looks equally far ahead whatever was asked, so next month's number does not depend on how many
   months you want to see.
3. Take the method with the lowest average error, fit it on everything, and continue the series. Only methods that were
   tested can be chosen.
4. The range comes from the errors in those tests, and widens with distance.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from app.sql import series as reader

SEASON = {"month": 12, "week": 52, "day": 7, "quarter": 4}
AHEAD = {"month": 3, "week": 4, "day": 7, "quarter": 2}
TESTS = 8
MIN_PERIODS = 8
KEEP = {"day": 400, "week": 208, "month": 120, "quarter": 60}  # older history says little and slows the fit


def _candidates(y: np.ndarray, season: int, steps: int, quick: bool) -> dict[str, np.ndarray]:
    out = {"Naive": np.repeat(y[-1], steps), "Average of the last 3": np.repeat(y[-3:].mean(), steps)}
    if len(y) > season:
        out["Seasonal naive"] = np.array([y[-season + (i % season)] for i in range(steps)])
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")

        def smooth(name: str, **how) -> None:
            try:
                p = np.asarray(ExponentialSmoothing(y, trend="add", damped_trend=True, initialization_method="estimated", **how).fit().forecast(steps))
                if np.isfinite(p).all():
                    out[name] = p
            except (ValueError, np.linalg.LinAlgError):
                pass
        smooth("Holt-Winters")
        if len(y) >= 2 * season and season <= 12:
            smooth("Holt-Winters with seasons", seasonal="add", seasonal_periods=season)
            if not quick:
                from statsmodels.tsa.statespace.sarimax import SARIMAX
                try:
                    p = np.asarray(SARIMAX(y, order=(1, 1, 1), seasonal_order=(0, 1, 1, season), enforce_stationarity=False,
                                           enforce_invertibility=False).fit(disp=False, maxiter=50).forecast(steps))
                    if np.isfinite(p).all():
                        out["SARIMA"] = p
                except (ValueError, np.linalg.LinAlgError):
                    pass
    out["Average of all methods"] = np.mean([v for k, v in out.items() if k != "Naive"], axis=0)
    return out


def _starts(n: int, ahead: int, season: int) -> range:
    """How much history each test begins with. Long enough for seasons when that still leaves 4 tests."""
    first = next((k for k in (2 * season, season + 1) if n - ahead - k >= 3), max(4, n // 2))
    return range(max(first, n - ahead - TESTS + 1), n - ahead + 1)


def forecast(s: pd.Series, grain: str = "month", horizon: int = 3, quick: bool = False, top: float | None = None) -> dict:
    """`s` has one value per period. `top` is a ceiling the measure cannot pass, such as 100%."""
    n, season = len(s), SEASON[grain]
    if n < MIN_PERIODS:
        raise ValueError(f"Need at least {MIN_PERIODS} complete {grain}s of history; found {n}.")
    y, ahead = s.to_numpy(dtype=float), min(AHEAD[grain], n // 4)
    past: dict[str, list[np.ndarray]] = {}
    starts = _starts(n, ahead, season)
    for k in starts:
        for name, p in _candidates(y[:k], season, ahead, quick).items():
            past.setdefault(name, []).append(p)
    real = np.array([y[k:k + ahead] for k in starts])
    final = _candidates(y, season, horizon, quick)
    size = float(np.abs(real).mean()) or 1.0
    board = []
    for name, preds in past.items():
        if len(preds) == len(starts) and name in final:
            miss = np.array(preds) - real
            board.append({"model": name, "mae": round(float(np.abs(miss).mean()), 4), "rmse": round(float(np.sqrt((miss ** 2).mean())), 4),
                          "holdout_pred": [round(float(v), 4) for v in preds[-1]], "_miss": miss})
    board.sort(key=lambda r: r["mae"])
    best = board[0]
    naive = next(r for r in board if r["model"] == "Naive")
    spread = np.maximum.accumulate(np.sqrt((best["_miss"] ** 2).mean(axis=0)))
    # Few tests estimate the spread poorly, so the usual 1.96 is not enough.
    width = np.array([spread[min(j, ahead - 1)] * max(1.0, (j + 1) / ahead) ** 0.5 for j in range(horizon)]) * (2.0 + 3.0 / len(starts))
    low, high = (0.0 if y.min() >= 0 else -np.inf), (top if top is not None and y.max() <= top else np.inf)
    value = np.clip(final[best["model"]], low, high)
    index = pd.date_range(s.index[-1], periods=horizon + 1, freq=reader.FREQ[grain])[1:]
    for r in board:
        r.pop("_miss")
    plain = {"Seasonal naive": f"Seasonal naive (the same {grain} one {'week' if grain == 'day' else 'year'} earlier)"}.get(best["model"], best["model"])
    off = lambda r: round(100 * r["mae"] / size, 1)  # noqa: E731
    reason = (f"No method did better in {len(starts)} tests on the past than repeating the last {grain}, so that is the forecast."
              if best is naive else
              f"{plain} had the lowest average error in {len(starts)} tests on the past: {off(best)}%, against {off(naive)}% for repeating the last {grain}.")
    return {
        "history": [{"period": str(i.date()), "value": round(float(v), 4)} for i, v in s.items()],
        "holdout": [{"period": str(i.date()), "actual": round(float(v), 4)} for i, v in s.iloc[-ahead:].items()],
        "models": board, "best_model": best["model"], "selection_reason": reason, "tests": len(starts), "tested_ahead": ahead,
        "error_pct": off(best), "naive_error_pct": off(naive),
        "forecast": [{"period": str(i.date()), "value": round(float(v), 2), "lower": round(float(np.clip(v - w, low, high)), 2),
                      "upper": round(float(np.clip(v + w, low, high)), 2)} for i, v, w in zip(index, value, width)],
    }


def run(path: Path, table: str, profile: dict, question: str, horizon: int | None = None) -> dict:
    p = reader.plan(question, table, profile)
    if p is None:
        raise ValueError("Forecasting needs a date column.")
    grain, notes = p["grain"], []
    whole, groups, seen = reader.load(path, table, p, grain)
    if len(whole) < MIN_PERIODS and not p["grain_named"] and grain == "month":
        weekly = reader.load(path, table, p, "week")
        if len(weekly[0]) >= MIN_PERIODS:
            notes.append(f"Only {len(whole)} complete months of history, so this looks at weeks.")
            grain, (whole, groups, seen) = "week", weekly
    notes += seen
    steps = min(max(horizon, 1), reader.MOST[grain]) if horizon else p["horizon"]
    if p["until"]:
        steps = max(1, len(pd.date_range(whole.index[-1], pd.Timestamp(p["until"]) - pd.Timedelta(days=1), freq=reader.FREQ[grain])) - 1)
    if steps > len(whole) / 2:
        notes.append(f"{steps} {grain}s ahead is a long way for {len(whole)} {grain}s of history. Trust the first ones more than the last.")
    name = p["value_name"]
    top = None if p["additive"] or not any(w in name for w in ("rate", "pct", "percent", "share")) else 1.0 if whole.max() <= 1 else 100.0
    keep = KEEP[grain]
    res = forecast(whole.iloc[-keep:], grain, steps, top=top)
    if res["error_pct"] > 30:
        notes.append("This series jumps around so much that any forecast of it is a rough guess.")
    parts = []
    for g, s in groups.items():
        one = forecast(s.iloc[-keep:], grain, steps, quick=True, top=top)
        parts.append({"name": g, "forecast": one["forecast"], "best_model": one["best_model"], "error_pct": one["error_pct"]})
    if parts and p["summable"]:
        notes.append("Each group is forecast by itself, so the groups need not add up to the total.")
    where = reader.filters_text(p["where"])
    return {"task": "forecasting", "measure": name, "measure_text": name + (f" where {where}" if where else ""), "grain": grain, "horizon": steps, "asked": steps - 1 if p["one_month"] and grain == "month" else 0,
            "additive": p["additive"], "summable": p["summable"], "group": p["group_name"], "groups": parts, "notes": notes, **res}
