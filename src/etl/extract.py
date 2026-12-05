"""Tahap Extract: memuat dataset operasional Olist (OLTP) dan hasil segmentasi Data Science."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

REQUIRED_OLTP_FILES: Dict[str, str] = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

DS_SEGMENTS_FILE = "olist_customer_segments.csv"
STAGING_NEW_ORDERS_FILE = "oltp_staging_new_orders.csv"


def extract_all(data_dir: Path | str) -> Dict[str, pd.DataFrame]:
    """Memuat seluruh tabel sumber OLTP dan output segmentasi Data Science dari folder data/.

    Jika file staging transaksi baru (`oltp_staging_new_orders.csv`) tersedia,
    data tersebut juga diekstrak agar mendukung simulasi demo Input-Proses-Output.
    """
    base_dir = Path(data_dir)
    if not base_dir.exists():
        raise FileNotFoundError(f"Direktori sumber data tidak ditemukan: {base_dir.resolve()}")

    extracted: Dict[str, pd.DataFrame] = {}

    for key, filename in REQUIRED_OLTP_FILES.items():
        filepath = base_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"File sumber OLTP wajib tidak ditemukan: {filepath.resolve()}")
        extracted[key] = pd.read_csv(filepath)

    segments_path = base_dir / DS_SEGMENTS_FILE
    if not segments_path.exists():
        raise FileNotFoundError(
            f"File hasil pemodelan Data Science tidak ditemukan: {segments_path.resolve()}"
        )
    extracted["customer_segments"] = pd.read_csv(segments_path)

    staging_path = base_dir / STAGING_NEW_ORDERS_FILE
    if staging_path.exists():
        staging_df = pd.read_csv(staging_path)
        extracted["staging_new_orders"] = staging_df
    else:
        extracted["staging_new_orders"] = pd.DataFrame()

    return extracted
