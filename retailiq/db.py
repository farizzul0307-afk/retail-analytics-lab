"""SQLite layer: load tables and run the SQL analyses."""
import sqlite3
import pandas as pd

QUERIES = {
    "monthly_revenue": """
        SELECT substr(date,1,7) AS month, ROUND(SUM(revenue),2) AS revenue,
               COUNT(DISTINCT order_id) AS orders, COUNT(DISTINCT customer_id) AS customers
        FROM orders GROUP BY month ORDER BY month""",
    "category_mix": """
        SELECT category, ROUND(SUM(revenue),2) AS revenue, SUM(qty) AS units,
               ROUND(100.0*SUM(revenue)/(SELECT SUM(revenue) FROM orders),1) AS share_pct
        FROM orders GROUP BY category ORDER BY revenue DESC""",
    "promo_effect": """
        SELECT promo, COUNT(DISTINCT day) AS days,
               ROUND(SUM(revenue)/COUNT(DISTINCT day),2) AS revenue_per_day,
               ROUND(AVG(discount)*100,1) AS avg_discount_pct
        FROM orders GROUP BY promo""",
    "channel_aov": """
        SELECT channel, COUNT(DISTINCT order_id) AS orders,
               ROUND(SUM(revenue)/COUNT(DISTINCT order_id),2) AS avg_order_value
        FROM orders GROUP BY channel ORDER BY avg_order_value DESC""",
    "cohort_retention": """
        WITH first AS (SELECT customer_id, MIN(substr(date,1,7)) AS cohort FROM orders GROUP BY customer_id),
        act AS (SELECT DISTINCT o.customer_id, f.cohort,
                (CAST(substr(o.date,1,4) AS INT)-CAST(substr(f.cohort,1,4) AS INT))*12 +
                (CAST(substr(o.date,6,2) AS INT)-CAST(substr(f.cohort,6,2) AS INT)) AS m
                FROM orders o JOIN first f USING(customer_id))
        SELECT cohort, m, COUNT(*) AS active FROM act WHERE m BETWEEN 0 AND 6 GROUP BY cohort, m ORDER BY cohort, m""",
    "top_products": """
        SELECT p.product_id, p.category, ROUND(SUM(o.revenue),2) AS revenue
        FROM orders o JOIN products p USING(product_id) GROUP BY p.product_id ORDER BY revenue DESC LIMIT 10""",
}


def load(customers, products, orders):
    con = sqlite3.connect(":memory:")
    o = orders.copy()
    o["date"] = o["date"].dt.strftime("%Y-%m-%d")
    o["promo"] = o["promo"].astype(int)
    customers.to_sql("customers", con, index=False)
    products.to_sql("products", con, index=False)
    o.to_sql("orders", con, index=False)
    return con


def run_all(con):
    return {k: pd.read_sql_query(q, con) for k, q in QUERIES.items()}
