import os
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, inspect

DATA_DIR = "data"
SQLITE_PATH = os.path.join(DATA_DIR, "olist_ecommerce.db")


def get_engine():
    mysql_uri = os.getenv("MYSQL_URI")
    if mysql_uri:
        return create_engine(mysql_uri)
    os.makedirs(DATA_DIR, exist_ok=True)
    return create_engine(f"sqlite:///{SQLITE_PATH}")


def bootstrap_database():
    engine = get_engine()
    inspector = inspect(engine)
    if "orders" in inspector.get_table_names():
        return engine

    orders_csv = os.path.join(DATA_DIR, "olist_orders_dataset.csv")
    if os.path.exists(orders_csv):
        print("[INFO] Loading Kaggle Olist CSVs into database...")
        orders = pd.read_csv(orders_csv)
        items = pd.read_csv(os.path.join(DATA_DIR, "olist_order_items_dataset.csv"))
        customers = pd.read_csv(os.path.join(DATA_DIR, "olist_customers_dataset.csv"))
        sellers = pd.read_csv(os.path.join(DATA_DIR, "olist_sellers_dataset.csv"))
        products = pd.read_csv(os.path.join(DATA_DIR, "olist_products_dataset.csv"))

        trans_csv = os.path.join(DATA_DIR, "product_category_name_translation.csv")
        if os.path.exists(trans_csv):
            trans = pd.read_csv(trans_csv)
            products = products.merge(trans, on="product_category_name", how="left")
            products["category"] = products["product_category_name_english"].fillna(products["product_category_name"]).fillna("unknown")
        else:
            products["category"] = products["product_category_name"].fillna("unknown")

        orders = orders[orders["order_status"] == "delivered"].copy()
        orders["order_purchase_timestamp"] = pd.to_datetime(orders["order_purchase_timestamp"], errors="coerce")
        orders["order_delivered_customer_date"] = pd.to_datetime(orders["order_delivered_customer_date"], errors="coerce")
        orders["order_estimated_delivery_date"] = pd.to_datetime(orders["order_estimated_delivery_date"], errors="coerce")
        orders = orders.dropna(subset=["order_purchase_timestamp", "order_delivered_customer_date"])

        orders["order_date"] = orders["order_purchase_timestamp"].dt.strftime("%Y-%m-%d")
        orders["order_month"] = orders["order_purchase_timestamp"].dt.strftime("%Y-%m")
        orders["delivery_days"] = (orders["order_delivered_customer_date"] - orders["order_purchase_timestamp"]).dt.days.clip(lower=1)
        orders["is_late"] = (orders["order_delivered_customer_date"] > orders["order_estimated_delivery_date"]).astype(int)

        items_agg = items.groupby("order_id", as_index=False).agg(
            product_id=("product_id", "first"),
            seller_id=("seller_id", "first"),
            revenue=("price", "sum"),
            freight_value=("freight_value", "sum"),
            item_count=("order_item_id", "count"),
        )

        orders_clean = orders[["order_id", "customer_id", "order_date", "order_month", "delivery_days", "is_late"]].merge(
            items_agg, on="order_id", how="inner"
        )
        customers_clean = customers[["customer_id", "customer_unique_id", "customer_city", "customer_state"]].drop_duplicates("customer_id")
        sellers_clean = sellers[["seller_id", "seller_city", "seller_state"]].drop_duplicates("seller_id")
        products_clean = products[["product_id", "category", "product_weight_g"]].drop_duplicates("product_id")
    else:
        print("[INFO] Creating Olist-schema relational database...")
        rng = np.random.default_rng(42)
        n_orders = 10000
        states = ["SP", "RJ", "MG", "RS", "PR", "BA", "SC", "GO"]
        categories = ["bed_bath_table", "health_beauty", "sports_leisure", "computers_accessories", "furniture_decor", "watches_gifts"]

        customers_clean = pd.DataFrame({
            "customer_id": [f"C{i:05d}" for i in range(1, 3001)],
            "customer_unique_id": [f"CU{i:05d}" for i in range(1, 3001)],
            "customer_city": rng.choice(["sao paulo", "rio de janeiro", "belo horizonte", "curitiba", "porto alegre"], size=3000),
            "customer_state": rng.choice(states, size=3000, p=[0.42, 0.14, 0.12, 0.08, 0.07, 0.06, 0.06, 0.05]),
        })
        sellers_clean = pd.DataFrame({
            "seller_id": [f"S{i:04d}" for i in range(1, 201)],
            "seller_city": rng.choice(["sao paulo", "ibitinga", "curitiba", "santo andre", "ribeirao preto"], size=200),
            "seller_state": rng.choice(states, size=200, p=[0.55, 0.10, 0.10, 0.07, 0.06, 0.04, 0.04, 0.04]),
        })
        products_clean = pd.DataFrame({
            "product_id": [f"P{i:04d}" for i in range(1, 501)],
            "category": rng.choice(categories, size=500),
            "product_weight_g": np.round(rng.uniform(100, 15000, size=500), 1),
        })

        dates = pd.date_range("2023-01-01", "2024-08-31", freq="D")
        order_dt = pd.to_datetime(rng.choice(dates, size=n_orders))
        is_late = rng.binomial(1, 0.12, size=n_orders)
        orders_clean = pd.DataFrame({
            "order_id": [f"ORD{i:06d}" for i in range(1, n_orders + 1)],
            "customer_id": rng.choice(customers_clean["customer_id"], size=n_orders),
            "product_id": rng.choice(products_clean["product_id"], size=n_orders),
            "seller_id": rng.choice(sellers_clean["seller_id"], size=n_orders),
            "order_date": order_dt.strftime("%Y-%m-%d"),
            "order_month": order_dt.strftime("%Y-%m"),
            "delivery_days": np.where(is_late == 1, rng.integers(12, 28, size=n_orders), rng.integers(2, 11, size=n_orders)),
            "is_late": is_late,
            "revenue": np.round(rng.lognormal(4.6, 0.75, size=n_orders).clip(15, 3000), 2),
            "freight_value": np.round(rng.uniform(10, 90, size=n_orders), 2),
            "item_count": rng.choice([1, 2, 3], size=n_orders, p=[0.8, 0.15, 0.05]),
        })

    customers_clean.to_sql("customers", engine, if_exists="replace", index=False)
    sellers_clean.to_sql("sellers", engine, if_exists="replace", index=False)
    products_clean.to_sql("products", engine, if_exists="replace", index=False)
    orders_clean.to_sql("orders", engine, if_exists="replace", index=False)
    print("[SUCCESS] Database tables (`orders`, `customers`, `sellers`, `products`) ready.")
    return engine


if __name__ == "__main__":
    bootstrap_database()
