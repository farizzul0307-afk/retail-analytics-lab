import numpy as np
import pytest
from retailiq import data, db, segment, churn, forecast


@pytest.fixture(scope="module")
def tables():
    return data.generate(seed=3, n_customers=500)


def test_generator_is_deterministic():
    a = data.generate(seed=1, n_customers=200)[2]
    b = data.generate(seed=1, n_customers=200)[2]
    assert a.equals(b)


def test_generator_is_sane(tables):
    c, p, o = tables
    assert (o.qty >= 1).all() and (o.unit_price > 0).all()
    assert o.customer_id.isin(c.customer_id).all() and o.product_id.isin(p.product_id).all()
    assert "propensity" not in c.columns and "churn_day" not in c.columns  # hidden truth stays hidden
    assert np.isclose(o.revenue.sum(), (o.qty * o.unit_price).sum(), rtol=1e-3)


def test_sql_totals_match_pandas(tables):
    c, p, o = tables
    res = db.run_all(db.load(c, p, o))
    assert np.isclose(res["monthly_revenue"].revenue.sum(), o.revenue.sum(), rtol=1e-3)
    assert np.isclose(res["category_mix"].share_pct.sum(), 100, atol=0.5)
    assert set(res["promo_effect"].promo) == {0, 1}


def test_cohort_month_zero_is_everyone(tables):
    c, p, o = tables
    coh = db.run_all(db.load(c, p, o))["cohort_retention"]
    assert coh[coh.m == 0].active.sum() == o.customer_id.nunique()


def test_rfm_uses_only_past_data(tables):
    _, _, o = tables
    r = segment.rfm(o, as_of_day=200)
    assert (r.recency >= 0).all()
    assert r.monetary.sum() == pytest.approx(o[o.day <= 200].revenue.sum())


def test_segments_cover_all_customers(tables):
    _, _, o = tables
    r = segment.rfm(o, 700)
    out, prof, sil, k = segment.segment(r)
    assert len(out) == len(r) and prof.customers.sum() == len(r)
    assert 3 <= k <= 6


def test_churn_features_do_not_see_the_future(tables):
    c, _, o = tables
    X1, _ = churn.build(o, c, cutoff=300)
    o2 = o[o.day <= 300]
    X2, _ = churn.build(o2, c, cutoff=300)
    common = X1.index.intersection(X2.index)
    assert np.allclose(X1.loc[common, "monetary"], X2.loc[common, "monetary"])


def test_churn_beats_chance(tables):
    c, _, o = tables
    res = churn.evaluate(o, c)
    assert res["models"]["gradient_boosting"]["auc"] > 0.6


def test_forecast_beats_naive(tables):
    _, _, o = tables
    res = forecast.run(o)
    assert res["wape"]["gradient_boosting"] < res["wape"]["naive_last_week"]


def test_wape_known_value():
    assert forecast.wape(np.array([10, 10]), np.array([8, 12])) == pytest.approx(0.2)
