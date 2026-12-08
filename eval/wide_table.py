"""Build a wide version of retail_sales for the wide-table retrieval test.

The demo tables have only 10 columns, so picking 5 columns at random already gets
recall@5 = 0.5. Real warehouse tables often have 50-200 columns. This module keeps
the 10 original columns (unchanged, first, so the gold SQL still gives the same
answers) and appends realistic distractor columns:

- "hard" distractors share words with real columns or with likely questions
  (warehouse_region, list_price, unit_cost, revenue_target, order_channel, ...).
- "generic" distractors are ordinary e-commerce / operations columns.

Distractor values are random (seeded) and unrelated to the real columns. Their names
and values were chosen without looking at the test questions' results; nothing here
is tuned to make retrieval look better or worse.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

YES_NO = ["Yes", "No"]

# (name, kind, spec): kind is "num" (low, high), "int" (low, high), "cat" [values] or "bool" p_yes
HARD = [
    ("warehouse_region", "cat", ["Zone A", "Zone B", "Zone C", "Zone D"]),
    ("list_price", "num", (5, 900)),
    ("cost_price", "num", (3, 600)),
    ("unit_cost", "num", (3, 600)),
    ("tax_amount", "num", (0, 120)),
    ("shipping_cost", "num", (0, 40)),
    ("revenue_target", "num", (1_000, 50_000)),
    ("monthly_budget", "num", (500, 20_000)),
    ("order_channel", "cat", ["Online", "In-store", "Mobile app", "Phone"]),
    ("order_status", "cat", ["Delivered", "Shipped", "Processing", "Returned"]),
    ("order_priority", "cat", ["Low", "Medium", "High", "Critical"]),
    ("customer_age", "int", (18, 80)),
    ("customer_tenure_days", "int", (1, 3000)),
    ("customer_rating", "num", (1, 5)),
    ("segment_score", "num", (0, 100)),
    ("region_manager", "cat", ["Asha", "Ben", "Chen", "Dina", "Eli", "Farah"]),
    ("category_manager", "cat", ["Gita", "Hugo", "Ines", "Jon", "Kemi"]),
    ("quantity_returned", "int", (0, 3)),
    ("discount_code", "cat", ["NONE", "WELCOME10", "FESTIVE20", "LOYAL5", "FLASH15"]),
    ("payment_status", "cat", ["Paid", "Pending", "Refunded", "Failed"]),
    ("product_weight_kg", "num", (0.1, 40)),
    ("product_subcategory_code", "cat", [f"SC{i:02d}" for i in range(1, 25)]),
]

GENERIC = [
    ("coupon_used", "bool", 0.3), ("is_gift", "bool", 0.08), ("gift_wrap", "bool", 0.05),
    ("express_delivery", "bool", 0.2), ("return_flag", "bool", 0.06), ("holiday_flag", "bool", 0.1),
    ("survey_completed", "bool", 0.15), ("newsletter_opt_in", "bool", 0.4),
    ("delivery_days", "int", (1, 14)), ("review_score", "int", (1, 5)), ("page_views", "int", (1, 60)),
    ("session_minutes", "num", (0.5, 90)), ("cart_items", "int", (1, 15)), ("loyalty_points", "int", (0, 5000)),
    ("points_redeemed", "int", (0, 800)), ("hour_of_day", "int", (0, 23)), ("weather_temp_c", "num", (-5, 42)),
    ("margin_pct", "num", (2, 60)), ("fraud_score", "num", (0, 1)), ("support_contacts", "int", (0, 6)),
    ("stock_level", "int", (0, 2000)), ("reorder_point", "int", (10, 400)), ("lead_time_days", "int", (1, 45)),
    ("shelf_life_days", "int", (7, 720)), ("insurance_fee", "num", (0, 15)), ("handling_fee", "num", (0, 10)),
    ("service_fee", "num", (0, 8)), ("tip_amount", "num", (0, 20)), ("exchange_rate", "num", (0.8, 1.2)),
    ("basket_volume_cm3", "num", (100, 90_000)), ("co2_grams", "num", (50, 9000)),
    ("device_type", "cat", ["Desktop", "Mobile", "Tablet"]),
    ("browser", "cat", ["Chrome", "Safari", "Firefox", "Edge"]),
    ("operating_system", "cat", ["Android", "iOS", "Windows", "macOS", "Linux"]),
    ("referral_source", "cat", ["Search", "Social", "Email", "Direct", "Affiliate"]),
    ("currency", "cat", ["INR", "USD", "EUR", "GBP"]),
    ("language", "cat", ["English", "Hindi", "Spanish", "French", "German"]),
    ("country", "cat", ["India", "USA", "UK", "Germany", "Spain", "Canada"]),
    ("city_tier", "cat", ["Tier 1", "Tier 2", "Tier 3"]),
    ("fulfillment_center", "cat", [f"FC-{i}" for i in range(1, 9)]),
    ("carrier", "cat", ["BlueDart", "DHL", "FedEx", "Delhivery", "UPS"]),
    ("packaging_type", "cat", ["Box", "Envelope", "Pallet", "Bag"]),
    ("loyalty_tier", "cat", ["Bronze", "Silver", "Gold", "Platinum"]),
    ("credit_score_band", "cat", ["Poor", "Fair", "Good", "Excellent"]),
    ("weekday", "cat", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]),
    ("quality_check", "cat", ["Passed", "Re-checked", "Waived"]),
    ("app_version", "cat", ["4.1", "4.2", "5.0", "5.1"]),
    ("ab_test_group", "cat", ["Control", "Variant A", "Variant B"]),
]


def widen(df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(df)
    extra = {}
    for name, kind, spec in HARD + GENERIC:
        if kind == "num":
            extra[name] = np.round(rng.uniform(*spec, n), 2)
        elif kind == "int":
            extra[name] = rng.integers(spec[0], spec[1] + 1, n)
        elif kind == "cat":
            extra[name] = rng.choice(spec, n)
        else:
            extra[name] = np.where(rng.random(n) < spec, *YES_NO)
    wide = pd.concat([df.reset_index(drop=True), pd.DataFrame(extra)], axis=1)
    assert wide.columns.is_unique
    return wide
