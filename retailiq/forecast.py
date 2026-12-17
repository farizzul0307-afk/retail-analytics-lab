"""Weekly demand forecasting per category with honest baselines."""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge


def weekly(orders):
    o = orders.copy()
    o["week"] = o.day // 7
    w = o.groupby(["week", "category"]).agg(units=("qty", "sum"), promo=("promo", "max"),
                                            price=("unit_price", "mean")).reset_index()
    return w[w.week < w.week.max()]  # drop the partial last week


def features(w, lags=(1, 2, 4, 52)):
    w = w.sort_values(["category", "week"]).copy()
    for l in lags:
        w[f"lag{l}"] = w.groupby("category").units.shift(l)
    w["roll4"] = w.groupby("category").units.transform(lambda s: s.shift(1).rolling(4).mean())
    w["woy_sin"] = np.sin(2 * np.pi * w.week / 52)
    w["woy_cos"] = np.cos(2 * np.pi * w.week / 52)
    w["cat"] = w.category.astype("category").cat.codes
    return w


def wape(y, p):
    return float(np.abs(y - p).sum() / np.abs(y).sum())


def run(orders, test_weeks=16, seed=0):
    w = features(weekly(orders))
    cols = ["lag1", "lag2", "lag4", "roll4", "woy_sin", "woy_cos", "promo", "price", "cat"]
    d = w.dropna(subset=cols).copy()
    cut = d.week.max() - test_weeks
    tr, te = d[d.week <= cut], d[d.week > cut]
    res = {}
    res["naive_last_week"] = wape(te.units, te.lag1)
    res["moving_avg_4"] = wape(te.units, te.roll4)
    ridge = Ridge(alpha=1.0).fit(tr[cols], tr.units)
    res["ridge"] = wape(te.units, ridge.predict(te[cols]))
    gb = GradientBoostingRegressor(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed).fit(tr[cols], tr.units)
    pred = gb.predict(te[cols])
    res["gradient_boosting"] = wape(te.units, pred)
    te = te.assign(pred=pred)
    per_cat = {c: round(wape(g.units, g.pred), 4) for c, g in te.groupby("category")}
    series = {c: {"week": g.week.tolist(), "actual": g.units.tolist(), "pred": np.round(g.pred, 1).tolist()}
              for c, g in te.groupby("category")}
    return {"wape": {k: round(v, 4) for k, v in res.items()}, "per_category_wape": per_cat,
            "test_weeks": test_weeks, "series": series}
