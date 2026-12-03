"""Generate the synthetic demo datasets in datasets/sample_data/.

These are SYNTHETIC, made with a fixed seed so results are reproducible.
They contain deliberate structure (seasonality, segment differences, a churn
signal and a few injected anomalies) so every QueryMind feature has something
real to find. Replace them with Kaggle data (see docs/learning-resources.md)
for a real-world demo.

    python datasets/generate_samples.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "sample_data"
rng = np.random.default_rng(42)


def retail_sales(n: int = 20_000) -> pd.DataFrame:
    dates = pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D")
    month = dates.month.to_numpy()
    seasonal = 1 + 0.35 * np.isin(month, [11, 12]) + 0.10 * np.isin(month, [6, 7])

    categories = np.array(["Electronics", "Furniture", "Clothing", "Groceries", "Sports"])
    base_price = {"Electronics": 320, "Furniture": 210, "Clothing": 45, "Groceries": 12, "Sports": 70}
    category = rng.choice(categories, n, p=[0.18, 0.12, 0.28, 0.30, 0.12])

    segments = np.array(["Premium", "Regular", "Budget", "New"])
    segment = rng.choice(segments, n, p=[0.15, 0.45, 0.25, 0.15])
    seg_mult = pd.Series(segment).map({"Premium": 1.6, "Regular": 1.0, "Budget": 0.7, "New": 0.9}).to_numpy()

    regions = np.array(["North", "South", "East", "West"])
    region = rng.choice(regions, n, p=[0.22, 0.24, 0.20, 0.34])

    unit_price = np.array([base_price[c] for c in category]) * rng.lognormal(0, 0.25, n) * seg_mult
    quantity = np.clip(rng.poisson(2.2 * seasonal), 1, None)
    discount = np.round(rng.choice([0, 0, 0, 0.05, 0.10, 0.20], n), 2)

    df = pd.DataFrame({
        "order_id": np.arange(100001, 100001 + n),
        "order_date": dates.date,
        "customer_id": rng.integers(1000, 6000, n),
        "customer_segment": segment,
        "region": region,
        "product_category": category,
        "quantity": quantity,
        "unit_price": np.round(unit_price, 2),
        "discount": discount,
        "payment_method": rng.choice(["Card", "UPI", "Cash", "Wallet"], n, p=[0.4, 0.35, 0.15, 0.1]),
    })
    # Inject ~40 clearly unusual orders (huge quantity at a deep discount) for anomaly detection.
    idx = rng.choice(n, 40, replace=False)
    df.loc[idx, "quantity"] = rng.integers(40, 90, 40)
    df.loc[idx, "discount"] = 0.5
    # A little missing data so profiling has something to report.
    df.loc[rng.choice(n, 300, replace=False), "payment_method"] = None
    return df.sort_values("order_date").reset_index(drop=True)


def customer_churn(n: int = 5_000) -> pd.DataFrame:
    tenure = rng.integers(1, 72, n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
    monthly = np.round(rng.uniform(20, 120, n), 2)
    tickets = rng.poisson(1.5, n)
    internet = rng.choice(["Fiber", "DSL", "No internet"], n, p=[0.45, 0.4, 0.15])
    senior = rng.choice([0, 1], n, p=[0.84, 0.16])
    # Churn probability rises with short tenure, monthly contracts, high bills and many tickets.
    logit = (-1.2 - 0.045 * tenure + 1.3 * (contract == "Month-to-month") - 0.8 * (contract == "Two year")
             + 0.018 * (monthly - 70) + 0.35 * tickets + 0.4 * (internet == "Fiber") + 0.3 * senior)
    churn = rng.random(n) < 1 / (1 + np.exp(-logit))
    df = pd.DataFrame({
        "customer_id": [f"C{100000 + i}" for i in range(n)],
        "gender": rng.choice(["Female", "Male"], n),
        "senior_citizen": senior,
        "tenure_months": tenure,
        "contract": contract,
        "internet_service": internet,
        "monthly_charges": monthly,
        "total_charges": np.round(monthly * tenure * rng.uniform(0.95, 1.05, n), 2),
        "support_tickets": tickets,
        "churn": np.where(churn, "Yes", "No"),
    })
    df.loc[rng.choice(n, 60, replace=False), "total_charges"] = None
    return df


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    retail_sales().to_csv(OUT / "retail_sales.csv", index=False)
    customer_churn().to_csv(OUT / "customer_churn.csv", index=False)
    print("wrote", *sorted(p.name for p in OUT.glob("*.csv")))
