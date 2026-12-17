"""Run every analysis and write docs/results.json plus the dashboard page."""
import json, sys, time
from pathlib import Path
import numpy as np
from . import data, db, segment, churn, forecast


def run(out_dir="docs", seed=7, n_customers=2500):
    t0 = time.time()
    customers, products, orders = data.generate(seed, n_customers)
    con = db.load(customers, products, orders)
    sql = db.run_all(con)
    rf = segment.rfm(orders, as_of_day=data.DAYS - 1)
    seg_df, prof, sil, k = segment.segment(rf)
    ch = churn.evaluate(orders, customers)
    fc = forecast.run(orders)
    res = {
        "meta": {"seed": seed, "customers": int(len(customers)), "products": int(len(products)),
                 "order_lines": int(len(orders)), "orders": int(orders.order_id.nunique()),
                 "days": data.DAYS, "synthetic": True},
        "sql": {k_: v.to_dict(orient="records") for k_, v in sql.items()},
        "segments": {"k": int(k), "silhouette_by_k": sil,
                     "profile": prof.reset_index().to_dict(orient="records")},
        "churn": ch,
        "forecast": fc,
    }
    out = Path(out_dir); out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, default=float, indent=1))
    return res, time.time() - t0


def build_page(out_dir="docs"):
    tpl = (Path(__file__).parent / "template.html").read_text()
    res = json.loads((Path(out_dir) / "results.json").read_text())
    slim = json.dumps(res, default=float, separators=(",", ":"))
    (Path(out_dir) / "index.html").write_text(tpl.replace("/*DATA*/null", slim))


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "docs"
    r, s = run(d)
    build_page(d)
    print(f"done in {s:.0f}s; wape={r['forecast']['wape']}")
