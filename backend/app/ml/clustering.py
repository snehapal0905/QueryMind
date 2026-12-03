"""K-Means segmentation with automatic choice of k.

Candidate k = 2..8 are scored with the silhouette coefficient (higher = tighter,
better-separated clusters) on a sample; Davies-Bouldin (lower = better) is reported
alongside. Each cluster is then profiled by how its averages differ from the overall
average, which gives a plain-English label such as "high monthly_charges, low tenure".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score

from app.ml.preprocessing import as_object, build_preprocessor, sample, usable_features


def cluster(df: pd.DataFrame, profile: dict, features: list[str] | None = None,
            k: int | None = None, k_range: range = range(2, 9)) -> dict:
    numeric, categorical = usable_features(profile)
    if features:
        numeric = [c for c in numeric if c in features] or numeric
        categorical = [c for c in categorical if c in features]
    if len(numeric) < 1:
        raise ValueError("Clustering needs numeric columns.")
    work = sample(df, 10_000).reset_index(drop=True)
    X = as_object(work[numeric + categorical], categorical)
    Z = build_preprocessor(numeric, categorical).fit_transform(X)
    eval_idx = np.random.default_rng(42).choice(len(Z), min(3000, len(Z)), replace=False)

    scores = []
    for kk in ([k] if k else k_range):
        km = KMeans(n_clusters=kk, n_init=10, random_state=42).fit(Z)
        scores.append({"k": kk, "silhouette": round(float(silhouette_score(Z[eval_idx], km.labels_[eval_idx])), 4),
                       "davies_bouldin": round(float(davies_bouldin_score(Z, km.labels_)), 4),
                       "inertia": round(float(km.inertia_), 1), "_km": km})
    best = max(scores, key=lambda s: s["silhouette"])
    labels = best["_km"].labels_
    work["cluster"] = labels

    overall = work[numeric].mean()
    spread = work[numeric].std().replace(0, 1)
    profiles = []
    for c in sorted(work["cluster"].unique()):
        part = work[work["cluster"] == c]
        means = part[numeric].mean()
        z = ((means - overall) / spread).sort_values()
        traits = [f"high {f}" for f in z.index[::-1][:2] if z[f] > 0.3] + \
                 [f"low {f}" for f in z.index[:2] if z[f] < -0.3]
        prof = {"cluster": int(c), "size": int(len(part)), "share_pct": round(len(part) / len(work) * 100, 1),
                "label": ", ".join(traits) or "close to average",
                "means": {f: round(float(v), 2) for f, v in means.items()}}
        for cat in categorical[:3]:
            prof.setdefault("top_categories", {})[cat] = str(part[cat].mode().iloc[0]) if part[cat].notna().any() else None
        profiles.append(prof)

    coords = PCA(n_components=2, random_state=42).fit_transform(Z[eval_idx[:1500]])
    for s in scores:
        s.pop("_km")
    return {
        "task": "clustering", "rows_used": len(work), "features": numeric + categorical,
        "k_scores": scores, "best_k": best["k"],
        "selection_reason": f"k={best['k']} had the highest silhouette score ({best['silhouette']}) "
                            f"among k={scores[0]['k']}..{scores[-1]['k']}.",
        "clusters": profiles,
        "projection": [{"x": round(float(x), 3), "y": round(float(y), 3), "cluster": int(labels[i])}
                       for (x, y), i in zip(coords, eval_idx[:1500])],
    }
