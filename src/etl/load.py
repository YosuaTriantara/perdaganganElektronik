"""Tahap Load: membangun skema Star Schema di SQLite, memuat data, dan mencatat log audit ETL."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd

DDL_STATEMENTS = """
PRAGMA foreign_keys = OFF;

DROP TABLE IF EXISTS fact_order_items;
DROP TABLE IF EXISTS fact_orders;
DROP TABLE IF EXISTS dim_payment;
DROP TABLE IF EXISTS dim_seller;
DROP TABLE IF EXISTS dim_product;
DROP TABLE IF EXISTS dim_customer;
DROP TABLE IF EXISTS dim_date;

CREATE TABLE dim_date (
    date_key        INTEGER PRIMARY KEY,
    full_date       TEXT NOT NULL,
    year            INTEGER NOT NULL,
    quarter         TEXT NOT NULL,
    month           INTEGER NOT NULL,
    month_name      TEXT NOT NULL,
    year_month      TEXT NOT NULL,
    week_of_year    INTEGER NOT NULL,
    day_name        TEXT NOT NULL,
    is_weekend      INTEGER NOT NULL
);

CREATE TABLE dim_customer (
    customer_key        INTEGER PRIMARY KEY,
    customer_unique_id  TEXT NOT NULL UNIQUE,
    customer_city       TEXT,
    customer_state      TEXT,
    customer_region     TEXT,
    is_repeat           INTEGER,
    recency             REAL,
    frequency           REAL,
    monetary            REAL,
    cluster_km_ext5     INTEGER,
    segment_persona     TEXT,
    strategic_objective TEXT,
    recommended_action  TEXT
);

CREATE TABLE dim_product (
    product_key INTEGER PRIMARY KEY,
    product_id  TEXT NOT NULL UNIQUE,
    category_pt TEXT,
    category_en TEXT,
    weight_g    REAL,
    volume_cm3  REAL,
    photos_qty  INTEGER
);

CREATE TABLE dim_seller (
    seller_key      INTEGER PRIMARY KEY,
    seller_id       TEXT NOT NULL UNIQUE,
    seller_city     TEXT,
    seller_state    TEXT,
    seller_region   TEXT
);

CREATE TABLE dim_payment (
    payment_key             INTEGER PRIMARY KEY,
    primary_payment_type    TEXT NOT NULL,
    installment_tier        TEXT NOT NULL
);

CREATE TABLE fact_orders (
    order_id            TEXT PRIMARY KEY,
    date_key            INTEGER NOT NULL,
    customer_key        INTEGER NOT NULL,
    payment_key         INTEGER NOT NULL,
    order_value         REAL NOT NULL,
    items_price         REAL NOT NULL,
    freight_value       REAL NOT NULL,
    freight_ratio       REAL NOT NULL,
    item_count          INTEGER NOT NULL,
    distinct_products   INTEGER NOT NULL,
    max_installments    INTEGER NOT NULL,
    delivery_days       INTEGER NOT NULL,
    is_late             INTEGER NOT NULL,
    review_score        REAL NOT NULL,
    FOREIGN KEY (date_key) REFERENCES dim_date(date_key),
    FOREIGN KEY (customer_key) REFERENCES dim_customer(customer_key),
    FOREIGN KEY (payment_key) REFERENCES dim_payment(payment_key)
);

CREATE TABLE fact_order_items (
    order_id            TEXT NOT NULL,
    order_item_id       INTEGER NOT NULL,
    date_key            INTEGER NOT NULL,
    customer_key        INTEGER NOT NULL,
    product_key         INTEGER NOT NULL,
    seller_key          INTEGER NOT NULL,
    payment_key         INTEGER NOT NULL,
    price               REAL NOT NULL,
    freight_value       REAL NOT NULL,
    total_item_value    REAL NOT NULL,
    quantity            INTEGER NOT NULL,
    PRIMARY KEY (order_id, order_item_id),
    FOREIGN KEY (order_id) REFERENCES fact_orders(order_id),
    FOREIGN KEY (date_key) REFERENCES dim_date(date_key),
    FOREIGN KEY (customer_key) REFERENCES dim_customer(customer_key),
    FOREIGN KEY (product_key) REFERENCES dim_product(product_key),
    FOREIGN KEY (seller_key) REFERENCES dim_seller(seller_key),
    FOREIGN KEY (payment_key) REFERENCES dim_payment(payment_key)
);

CREATE TABLE IF NOT EXISTS etl_audit_log (
    run_id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_timestamp_utc       TEXT NOT NULL,
    trigger_source          TEXT NOT NULL,
    status                  TEXT NOT NULL,
    duration_seconds        REAL NOT NULL,
    raw_orders_count        INTEGER NOT NULL,
    cleaned_orders_count    INTEGER NOT NULL,
    dropped_orders_count    INTEGER NOT NULL,
    loaded_fact_order_items INTEGER NOT NULL,
    loaded_dim_customer     INTEGER NOT NULL,
    loaded_dim_product      INTEGER NOT NULL,
    loaded_dim_seller       INTEGER NOT NULL,
    notes                   TEXT
);
"""

INDEX_STATEMENTS = """
CREATE INDEX idx_fact_orders_date ON fact_orders(date_key);
CREATE INDEX idx_fact_orders_customer ON fact_orders(customer_key);
CREATE INDEX idx_fact_orders_payment ON fact_orders(payment_key);

CREATE INDEX idx_fact_items_date ON fact_order_items(date_key);
CREATE INDEX idx_fact_items_customer ON fact_order_items(customer_key);
CREATE INDEX idx_fact_items_product ON fact_order_items(product_key);
CREATE INDEX idx_fact_items_seller ON fact_order_items(seller_key);
CREATE INDEX idx_fact_items_payment ON fact_order_items(payment_key);

CREATE INDEX idx_dim_date_ym ON dim_date(year, quarter, year_month);
CREATE INDEX idx_dim_customer_seg ON dim_customer(segment_persona, customer_region, customer_state);
CREATE INDEX idx_dim_product_cat ON dim_product(category_en);
CREATE INDEX idx_dim_seller_loc ON dim_seller(seller_region, seller_state);

PRAGMA foreign_keys = ON;
"""

LOAD_ORDER = [
    "dim_date",
    "dim_customer",
    "dim_product",
    "dim_seller",
    "dim_payment",
    "fact_orders",
    "fact_order_items",
]


def load_star_schema(
    star_tables: Dict[str, pd.DataFrame],
    etl_metrics: Dict[str, Any],
    db_path: Path | str,
    duration_seconds: float,
    trigger_source: str = "cli",
    notes: str = "Full refresh dari sumber OLTP CSV + segmen Champion Model (CRISP-DM)",
) -> int:
    """Memuat seluruh tabel Star Schema ke database SQLite dan menyimpan catatan audit ETL."""
    target_path = Path(db_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(target_path)
    try:
        conn.executescript(DDL_STATEMENTS)

        with conn:
            for table_name in LOAD_ORDER:
                df = star_tables[table_name]
                df.to_sql(table_name, conn, if_exists="append", index=False, chunksize=5000)

        conn.executescript(INDEX_STATEMENTS)

        # Verifikasi integritas foreign key langsung di SQLite
        fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
        if fk_violations:
            raise RuntimeError(
                f"Terdeteksi {len(fk_violations)} pelanggaran foreign key saat load Data Warehouse."
            )

        run_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        with conn:
            cur = conn.execute(
                """
                INSERT INTO etl_audit_log (
                    run_timestamp_utc,
                    trigger_source,
                    status,
                    duration_seconds,
                    raw_orders_count,
                    cleaned_orders_count,
                    dropped_orders_count,
                    loaded_fact_order_items,
                    loaded_dim_customer,
                    loaded_dim_product,
                    loaded_dim_seller,
                    notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_ts,
                    trigger_source,
                    "SUCCESS",
                    round(duration_seconds, 3),
                    etl_metrics["raw_orders_count"],
                    etl_metrics["cleaned_orders_count"],
                    etl_metrics["dropped_orders_count"],
                    etl_metrics["loaded_fact_order_items"],
                    etl_metrics["loaded_dim_customer"],
                    etl_metrics["loaded_dim_product"],
                    etl_metrics["loaded_dim_seller"],
                    notes,
                ),
            )
            run_id = int(cur.lastrowid)

        return run_id
    finally:
        conn.close()
