"""RFM features and KMeans customer segments."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def rfm(orders, as_of_day):
    o = orders[orders.day <= as_of_day]
    g = o.groupby("customer_id")
    f = pd.DataFrame({
        "recency": as_of_day - g.day.max(),
        "frequency": g.order_id.nunique(),
        "monetary": g.revenue.sum(),
    })
    return f


def segment(rfm_df, k_range=range(3, 7), seed=0):
    X = StandardScaler().fit_transform(np.log1p(rfm_df[["recency", "frequency", "monetary"]]))
    best = None
    scores = {}
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        s = silhouette_score(X, km.labels_, sample_size=min(2000, len(X)), random_state=seed)
        scores[k] = round(float(s), 4)
        if best is None or s > best[0]:
            best = (s, k, km.labels_)
    _, k, labels = best
    out = rfm_df.copy()
    out["segment"] = labels
    prof = out.groupby("segment").agg(customers=("recency", "size"), recency=("recency", "mean"),
                                      frequency=("frequency", "mean"), monetary=("monetary", "mean")).round(1)
    ref = rfm_df  # name segments against ALL customers, not against each other
    prof["name"] = [_name(r, ref) for _, r in prof.iterrows()]
    out["segment_name"] = out.segment.map(prof["name"])
    return out, prof, scores, k


def _name(row, ref):
    hi_f = row.frequency >= ref.frequency.median()
    recent = row.recency <= 90
    if hi_f and recent:
        return "Champions"
    if hi_f and not recent:
        return "At risk (was active)"
    if not hi_f and recent:
        return "Recent, low activity"
    return "Lapsed / low value"
