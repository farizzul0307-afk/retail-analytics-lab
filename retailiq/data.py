"""Synthetic retail data generator.

Everything is invented: customers, products and orders come from a seeded
random process with weekly and yearly seasonality, promotions, price effects
and customer churn. No real company data is used.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

CATEGORIES = ["Grocery", "Home", "Electronics", "Fashion", "Sports", "Beauty"]
CHANNELS = ["web", "app", "store"]
START = pd.Timestamp("2023-01-01")
DAYS = 730


def make_products(rng, n=60):
    cat = rng.choice(CATEGORIES, n)
    base = {"Grocery": 6, "Home": 25, "Electronics": 120, "Fashion": 40, "Sports": 55, "Beauty": 18}
    price = np.array([base[c] for c in cat]) * rng.lognormal(0, 0.35, n)
    return pd.DataFrame({"product_id": np.arange(n), "category": cat, "price": price.round(2)})


def make_customers(rng, n=2500):
    signup = rng.integers(0, DAYS - 30, n)
    loyalty = rng.gamma(2.0, 0.5, n)          # purchase propensity
    churn_day = signup + rng.exponential(260 / (0.6 + loyalty), n)
    return pd.DataFrame({
        "customer_id": np.arange(n),
        "signup_day": signup,
        "propensity": loyalty,
        "churn_day": churn_day,
        "channel": rng.choice(CHANNELS, n, p=[0.45, 0.3, 0.25]),
        "region": rng.choice(["North", "South", "East", "West"], n),
    })


def promo_calendar():
    """Promo weeks: 1 in ~7 weeks plus a year-end sale. Returns set of week indexes."""
    weeks = set(range(3, DAYS // 7, 7))
    weeks |= {w for w in range(DAYS // 7) if (START + pd.Timedelta(weeks=w)).month == 11 and (START + pd.Timedelta(weeks=w)).day > 20}
    return weeks


def generate(seed=7, n_customers=2500):
    rng = np.random.default_rng(seed)
    products = make_products(rng)
    customers = make_customers(rng, n_customers)
    promo_weeks = promo_calendar()
    cat_season = {c: rng.uniform(0.1, 0.35) for c in CATEGORIES}
    cat_phase = {c: rng.uniform(0, 2 * np.pi) for c in CATEGORIES}
    rows = []
    prod_by_cat = {c: products[products.category == c] for c in CATEGORIES}
    cat_w = np.array([0.30, 0.18, 0.12, 0.18, 0.10, 0.12])
    for day in range(DAYS):
        date = START + pd.Timedelta(days=day)
        dow = date.dayofweek
        dow_f = [0.9, 0.9, 0.95, 1.0, 1.15, 1.35, 1.2][dow]
        week = day // 7
        promo = week in promo_weeks
        active = customers[(customers.signup_day <= day) & (customers.churn_day > day)]
        if active.empty:
            continue
        p = np.clip(0.045 * active.propensity.values * dow_f * (1.35 if promo else 1.0), 0, 0.9)
        buys = rng.random(len(active)) < p
        for cid, ch in zip(active.customer_id.values[buys], active.channel.values[buys]):
            n_items = 1 + rng.poisson(1.2)
            cats = rng.choice(CATEGORIES, n_items, p=cat_w)
            for c in cats:
                seas = 1 + cat_season[c] * np.sin(2 * np.pi * day / 365 + cat_phase[c])
                if rng.random() > min(1.0, seas):
                    continue
                prod = prod_by_cat[c].iloc[rng.integers(len(prod_by_cat[c]))]
                disc = rng.choice([0.0, 0.1, 0.2], p=[0.2, 0.4, 0.4] if promo else [0.85, 0.1, 0.05])
                qty = 1 + rng.poisson(0.6 + (0.5 if promo else 0))
                rows.append((day, date, cid, int(prod.product_id), c, ch, qty, prod.price * (1 - disc), disc, promo))
    orders = pd.DataFrame(rows, columns=["day", "date", "customer_id", "product_id", "category", "channel", "qty", "unit_price", "discount", "promo"])
    orders["order_id"] = (orders.groupby(["customer_id", "day"]).ngroup()).astype(int)
    orders["revenue"] = (orders.qty * orders.unit_price).round(2)
    customers = customers.drop(columns=["propensity", "churn_day"])  # hidden ground truth
    return customers, products, orders
