"""Time-series forecasting with an honest, time-based holdout.

1. Aggregate a measure by a date column into regular periods (month by default).
2. Hold out the last `horizon` periods — never shuffle time.
3. Fit candidates on the earlier periods only:
     - Naive          : next value = last value
     - Seasonal naive : next value = value one season (12 months) ago
     - Holt-Winters   : exponential smoothing with trend (+ seasonality if >= 2 seasons)
     - SARIMA(1,1,1)(0,1,1,s) via statsmodels (needs >= 2 seasons)
4. Pick the lowest holdout MAE, refit it on ALL data, forecast `horizon` periods ahead.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

FREQ = {"month": ("MS", 12), "week": ("W-MON", 52), "day": ("D", 7), "quarter": ("QS", 4)}


def build_series(df: pd.DataFrame, date_col: str, value_expr: str | None, grain: str = "month") -> pd.Series:
    freq, _ = FREQ[grain]
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d = d.dropna(subset=[date_col])
    if value_expr is None:
        d["_v"] = 1.0
    else:
        d["_v"] = d.eval(value_expr)
    s = d.set_index(date_col)["_v"].resample(freq).sum()
    return s.astype(float)


def _models(train: pd.Series, season: int, horizon: int) -> dict:
    out = {"Naive": np.repeat(train.iloc[-1], horizon)}
    if len(train) > season:
        out["Seasonal naive"] = np.array([train.iloc[-season + (i % season)] for i in range(horizon)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        seasonal = len(train) >= 2 * season
        try:
            hw = ExponentialSmoothing(train, trend="add", seasonal="add" if seasonal else None,
                                      seasonal_periods=season if seasonal else None).fit()
            out["Holt-Winters"] = np.asarray(hw.forecast(horizon))
        except (ValueError, np.linalg.LinAlgError):
            pass
        if seasonal:
            try:
                sar = SARIMAX(train, order=(1, 1, 1), seasonal_order=(0, 1, 1, season),
                              enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                out["SARIMA"] = np.asarray(sar.forecast(horizon))
            except (ValueError, np.linalg.LinAlgError):
                pass
    return out


def forecast(df: pd.DataFrame, date_col: str, value_expr: str | None, value_name: str,
             horizon: int = 3, grain: str = "month") -> dict:
    series = build_series(df, date_col, value_expr, grain)
    # Drop a trailing partial period (e.g. the current half-finished month).
    if len(series) > 3 and series.iloc[-1] < 0.5 * series.iloc[-4:-1].mean():
        series = series.iloc[:-1]
    _, season = FREQ[grain]
    if len(series) < horizon + 4:
        raise ValueError(f"Need at least {horizon + 4} {grain}s of history; found {len(series)}.")

    train, test = series.iloc[:-horizon], series.iloc[-horizon:]
    comparison = []
    for name, pred in _models(train, season, horizon).items():
        comparison.append({"model": name, "mae": round(float(mean_absolute_error(test, pred)), 2),
                           "rmse": round(float(root_mean_squared_error(test, pred)), 2),
                           "holdout_pred": [round(float(p), 2) for p in pred]})
    comparison.sort(key=lambda r: r["mae"])
    best = comparison[0]["model"]

    future = _models(series, season, horizon)[best]
    resid = np.array(comparison[0]["holdout_pred"]) - test.to_numpy()
    band = 1.96 * float(np.sqrt(np.mean(resid ** 2)))
    freq, _ = FREQ[grain]
    future_idx = pd.date_range(series.index[-1], periods=horizon + 1, freq=freq)[1:]

    naive_mae = next(r["mae"] for r in comparison if r["model"] == "Naive")
    return {
        "task": "forecasting", "measure": value_name, "grain": grain, "horizon": horizon,
        "history": [{"period": str(i.date()), "value": round(float(v), 2)} for i, v in series.items()],
        "holdout": [{"period": str(i.date()), "actual": round(float(v), 2)} for i, v in test.items()],
        "models": comparison, "best_model": best,
        "selection_reason": f"{best} had the lowest MAE on the last {horizon} held-out {grain}s "
                            f"({comparison[0]['mae']:,} vs {naive_mae:,} for the naive forecast).",
        "forecast": [{"period": str(i.date()), "value": round(float(v), 2),
                      "lower": round(float(v - band), 2), "upper": round(float(v + band), 2)}
                     for i, v in zip(future_idx, future)],
    }
