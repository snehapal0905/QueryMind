"""Models and forecasts on real public data that ships with scikit-learn and statsmodels (no download).

    python eval/run_real.py

Forecasts: the app sees the series up to a point, and its forecast is compared with what came next. Those later values are
not used for choosing the method. Models: the app's own held-out score, and whether the check for giveaway inputs stays quiet.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.ml import forecasting  # noqa: E402
from app.ml.supervised import train_and_compare  # noqa: E402
from app.services.profiling import profile_dataframe  # noqa: E402


def real_series() -> dict[str, tuple[pd.Series, str]]:
    import statsmodels.api as sm
    co2 = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().interpolate()
    macro = sm.datasets.macrodata.load_pandas().data
    quarters = pd.date_range("1959-01-01", periods=len(macro), freq="QS")
    nino = sm.datasets.elnino.load_pandas().data
    sea = pd.Series(nino.iloc[:, 1:].to_numpy(dtype=float).ravel(), index=pd.date_range(f"{int(nino.iloc[0, 0])}-01-01", periods=len(nino) * 12, freq="MS"))
    return {"CO2 at Mauna Loa": (co2, "month"), "Sea temperature (El Nino)": (sea, "month"),
            "US consumption": (pd.Series(macro["realcons"].to_numpy(), index=quarters), "quarter"),
            "US unemployment": (pd.Series(macro["unemp"].to_numpy(), index=quarters), "quarter"),
            "US inflation": (pd.Series(macro["infl"].to_numpy(), index=quarters), "quarter")}


def test_forecasts(points: int = 8) -> list[dict]:
    out = []
    for name, (s, grain) in real_series().items():
        steps = {"month": 6, "quarter": 4}[grain]
        history = {"month": 72, "quarter": 48}[grain]
        off, naive, inside, total, size = [], [], 0, 0, []
        for end in np.linspace(history, len(s) - steps, points).astype(int):
            seen, later = s.iloc[end - history:end], s.iloc[end:end + steps].to_numpy()
            res = forecasting.forecast(seen, grain, steps)["forecast"]
            off.append(np.abs(np.array([p["value"] for p in res]) - later).mean())
            naive.append(np.abs(seen.iloc[-1] - later).mean())
            inside += sum(p["lower"] <= v <= p["upper"] for p, v in zip(res, later))
            total += steps
            size.append(np.abs(later).mean())
        out.append({"series": name, "points": points, "steps": steps, "mae": round(float(np.mean(off)), 3), "naive_mae": round(float(np.mean(naive)), 3),
                    "better_than_naive_pct": round(100 * (1 - np.mean(off) / np.mean(naive)), 1), "error_pct": round(100 * float(np.mean(off) / np.mean(size)), 1),
                    "inside_range_pct": round(100 * inside / total, 1)})
        print(out[-1], flush=True)
    return out


def test_models() -> list[dict]:
    from sklearn import datasets
    out = []
    for name, load in (("Breast cancer", datasets.load_breast_cancer), ("Wine", datasets.load_wine), ("Iris", datasets.load_iris), ("Diabetes progression", datasets.load_diabetes)):
        d = load(as_frame=True)
        df = d.frame.rename(columns=lambda c: c.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_"))
        if hasattr(d, "target_names"):
            df["target"] = df["target"].map(dict(enumerate(map(str, d.target_names))))
        res = train_and_compare(df, profile_dataframe(df), "target")
        base = next(m for m in res["models"] if m["model"].startswith("Baseline"))["test_metrics"]
        key = "accuracy" if res["task"] == "classification" else "mae"
        out.append({"data": name, "rows": len(df), "task": res["task"], "best_model": res["best_model"], "metric": key, "score": res["best_metrics"][key],
                    "baseline": base[key], "giveaway": (res["giveaway"] or {}).get("why")})
        print(out[-1], flush=True)
    return out


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    result = {"forecasts": test_forecasts(), "models": test_models()}
    (ROOT / "eval" / "real.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
