"""Churn model with a strict time split.

Features use only data up to a cut-off day. The label is: no purchase in the
next `horizon` days. Evaluation is on a later cut-off so nothing leaks.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def build(orders, customers, cutoff, horizon=90):
    past = orders[orders.day <= cutoff]
    fut = orders[(orders.day > cutoff) & (orders.day <= cutoff + horizon)]
    g = past.groupby("customer_id")
    X = pd.DataFrame({
        "recency": cutoff - g.day.max(),
        "frequency": g.order_id.nunique(),
        "monetary": g.revenue.sum(),
        "avg_gap": (g.day.max() - g.day.min()) / g.order_id.nunique().clip(lower=1),
        "tenure": cutoff - g.day.min(),
        "promo_share": g.promo.mean(),
        "orders_last_60": past[past.day > cutoff - 60].groupby("customer_id").order_id.nunique(),
    }).fillna({"orders_last_60": 0})
    X["orders_last_60"] = X["orders_last_60"].fillna(0)
    ch = customers.set_index("customer_id").channel
    for c in ["web", "app", "store"]:
        X["ch_" + c] = (ch.reindex(X.index) == c).astype(int)
    y = (~X.index.isin(fut.customer_id.unique())).astype(int)
    return X, pd.Series(y, index=X.index, name="churned")


def evaluate(orders, customers, train_cut=400, test_cut=560, horizon=90, seed=0):
    Xtr, ytr = build(orders, customers, train_cut, horizon)
    Xte, yte = build(orders, customers, test_cut, horizon)
    base_rate = float(yte.mean())
    models = {
        "recency_only": None,
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "gradient_boosting": GradientBoostingClassifier(random_state=seed),
    }
    res = {}
    for name, m in models.items():
        if m is None:
            score = Xte.recency.values.astype(float)
        else:
            m.fit(Xtr, ytr)
            score = m.predict_proba(Xte)[:, 1]
        r = {"auc": round(roc_auc_score(yte, score), 4), "avg_precision": round(average_precision_score(yte, score), 4)}
        if m is not None:
            r["brier"] = round(brier_score_loss(yte, score), 4)
        res[name] = r
    gb = models["gradient_boosting"]
    imp = pd.Series(gb.feature_importances_, index=Xtr.columns).sort_values(ascending=False).round(4)
    # lift: top decile by predicted risk
    sc = gb.predict_proba(Xte)[:, 1]
    top = np.argsort(-sc)[: max(1, len(sc) // 10)]
    lift = float(yte.values[top].mean() / base_rate)
    return {"base_churn_rate": round(base_rate, 4), "models": res, "top_decile_lift": round(lift, 3),
            "importance": imp.to_dict(), "n_train": int(len(Xtr)), "n_test": int(len(Xte))}
