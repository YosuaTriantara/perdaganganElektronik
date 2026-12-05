"""Tahap Transform: pembersihan data OLTP dan pemodelan Star Schema untuk Data Warehouse."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

# Pemetaan 27 negara bagian Brasil ke 5 wilayah resmi (IBGE) untuk hierarki OLAP
BRAZIL_STATE_TO_REGION: Dict[str, str] = {
    # Southeast
    "SP": "Southeast",
    "RJ": "Southeast",
    "MG": "Southeast",
    "ES": "Southeast",
    # South
    "PR": "South",
    "SC": "South",
    "RS": "South",
    # Northeast
    "BA": "Northeast",
    "PE": "Northeast",
    "CE": "Northeast",
    "MA": "Northeast",
    "PB": "Northeast",
    "RN": "Northeast",
    "AL": "Northeast",
    "PI": "Northeast",
    "SE": "Northeast",
    # Center-West
    "DF": "Center-West",
    "GO": "Center-West",
    "MT": "Center-West",
    "MS": "Center-West",
    # North
    "PA": "North",
    "AM": "North",
    "RO": "North",
    "TO": "North",
    "AC": "North",
    "AP": "North",
    "RR": "North",
}


def _classify_installment_tier(installments: float | int) -> str:
    """Mengelompokkan jumlah cicilan menjadi kategori yang mudah dianalisis di OLAP."""
    if pd.isna(installments) or installments <= 1:
        return "1x (Tunai / Penuh)"
    if installments <= 3:
        return "2-3x"
    if installments <= 6:
        return "4-6x"
    return ">6x"


def _build_dim_date(dates: pd.Series) -> pd.DataFrame:
    """Membangun tabel Dimensi Waktu (dim_date) dari deret tanggal pembelian."""
    unique_dates = pd.to_datetime(dates.dt.date.unique())
    unique_dates = pd.Series(sorted(unique_dates))

    dim_date = pd.DataFrame({"full_date": unique_dates})
    dim_date["date_key"] = dim_date["full_date"].dt.strftime("%Y%m%d").astype(int)
    dim_date["year"] = dim_date["full_date"].dt.year.astype(int)
    dim_date["quarter"] = "Q" + dim_date["full_date"].dt.quarter.astype(str)
    dim_date["month"] = dim_date["full_date"].dt.month.astype(int)
    dim_date["month_name"] = dim_date["full_date"].dt.strftime("%B")
    dim_date["year_month"] = dim_date["full_date"].dt.strftime("%Y-%m")
    dim_date["week_of_year"] = dim_date["full_date"].dt.isocalendar().week.astype(int)
    dim_date["day_name"] = dim_date["full_date"].dt.day_name()
    dim_date["is_weekend"] = dim_date["full_date"].dt.dayofweek.isin([5, 6]).astype(int)
    dim_date["full_date"] = dim_date["full_date"].dt.strftime("%Y-%m-%d")

    return dim_date[
        [
            "date_key",
            "full_date",
            "year",
            "quarter",
            "month",
            "month_name",
            "year_month",
            "week_of_year",
            "day_name",
            "is_weekend",
        ]
    ]


def transform_to_star_schema(
    raw_data: Dict[str, pd.DataFrame],
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """Membersihkan data OLTP dan mengubahnya menjadi Star Schema (5 Dimensi + 2 Fakta).

    Aturan pembersihan diselaraskan dengan `notebook/olist_customer_segmentation_crisp_dm.ipynb`
    agar angka pada Data Warehouse konsisten 100% dengan hasil pemodelan Data Science.
    """
    orders_c = raw_data["orders"].copy()
    customers_c = raw_data["customers"].copy()
    payments_c = raw_data["order_payments"].copy()
    items_c = raw_data["order_items"].copy()
    reviews_c = raw_data["order_reviews"].copy()
    products_c = raw_data["products"].copy()
    sellers_c = raw_data["sellers"].copy()
    translation_c = raw_data["category_translation"].copy()
    segments_c = raw_data["customer_segments"].copy()

    raw_orders_count = len(orders_c)
    raw_items_count = len(items_c)

    # 1. Konversi tipe waktu dan standarisasi teks
    date_cols = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    orders_c[date_cols] = orders_c[date_cols].apply(pd.to_datetime, errors="coerce")
    orders_c["order_status"] = orders_c["order_status"].astype(str).str.strip().str.lower()
    customers_c["customer_state"] = customers_c["customer_state"].astype(str).str.strip().str.upper()
    customers_c["customer_city"] = customers_c["customer_city"].astype(str).str.strip().str.title()
    sellers_c["seller_state"] = sellers_c["seller_state"].astype(str).str.strip().str.upper()
    sellers_c["seller_city"] = sellers_c["seller_city"].astype(str).str.strip().str.title()
    payments_c["payment_type"] = payments_c["payment_type"].astype(str).str.strip().str.lower()

    # 2. Eliminasi duplikat baris penuh
    orders_c = orders_c.drop_duplicates()
    customers_c = customers_c.drop_duplicates()
    payments_c = payments_c.drop_duplicates()
    items_c = items_c.drop_duplicates()
    reviews_c = reviews_c.drop_duplicates()
    products_c = products_c.drop_duplicates(subset=["product_id"])
    sellers_c = sellers_c.drop_duplicates(subset=["seller_id"])

    # 3. Hapus missing value pada kolom kunci
    orders_c = orders_c.dropna(
        subset=["order_id", "customer_id", "order_purchase_timestamp", "order_status"]
    )
    customers_c = customers_c.dropna(subset=["customer_id", "customer_unique_id"])
    payments_c = payments_c.dropna(subset=["order_id", "payment_value"])
    items_c = items_c.dropna(subset=["order_id", "price", "freight_value"])

    # 4. Filter status delivered & validasi kronologis waktu
    orders_c = orders_c[orders_c["order_status"] == "delivered"].copy()
    invalid_time_mask = (
        orders_c["order_delivered_customer_date"].isnull()
        | (orders_c["order_approved_at"] < orders_c["order_purchase_timestamp"])
        | (orders_c["order_delivered_customer_date"] < orders_c["order_purchase_timestamp"])
    )
    orders_c = orders_c[~invalid_time_mask].copy()

    # 5. Bersihkan pembayaran tidak valid
    payments_c = payments_c[
        (payments_c["payment_value"] > 0) & (payments_c["payment_type"] != "not_defined")
    ].copy()

    # Menentukan metode pembayaran utama per pesanan (nilai payment_value terbesar)
    primary_payment = (
        payments_c.sort_values(["order_id", "payment_value"], ascending=[True, False])
        .drop_duplicates(subset=["order_id"])[["order_id", "payment_type"]]
        .rename(columns={"payment_type": "primary_payment_type"})
    )

    payments_agg = payments_c.groupby("order_id", as_index=False).agg(
        order_value=("payment_value", "sum"),
        max_installments=("payment_installments", "max"),
        payment_methods_count=("payment_type", "nunique"),
    )
    payments_agg = payments_agg.merge(primary_payment, on="order_id", how="left")
    payments_agg["installment_tier"] = payments_agg["max_installments"].apply(
        _classify_installment_tier
    )

    # Agregasi item & ulasan ke level pesanan
    items_agg = items_c.groupby("order_id", as_index=False).agg(
        item_count=("order_item_id", "count"),
        items_price=("price", "sum"),
        freight_value=("freight_value", "sum"),
        distinct_products=("product_id", "nunique"),
    )
    items_agg["freight_ratio"] = items_agg["freight_value"] / (
        items_agg["items_price"] + items_agg["freight_value"]
    )

    reviews_agg = reviews_c.groupby("order_id", as_index=False).agg(
        review_score=("review_score", "mean")
    )

    # Hitung metrik pengiriman
    orders_c["delivery_days"] = (
        orders_c["order_delivered_customer_date"] - orders_c["order_purchase_timestamp"]
    ).dt.days
    orders_c["is_late"] = (
        orders_c["order_delivered_customer_date"] > orders_c["order_estimated_delivery_date"]
    ).astype(int)

    df_orders_clean = (
        orders_c[
            [
                "order_id",
                "customer_id",
                "order_purchase_timestamp",
                "order_delivered_customer_date",
                "delivery_days",
                "is_late",
            ]
        ]
        .merge(
            customers_c[["customer_id", "customer_unique_id", "customer_city", "customer_state"]],
            on="customer_id",
            how="inner",
        )
        .merge(payments_agg, on="order_id", how="inner")
        .merge(items_agg, on="order_id", how="inner")
        .merge(reviews_agg, on="order_id", how="left")
    )

    # Imputasi median review_score (konsisten dengan notebook CRISP-DM)
    df_orders_clean["review_score"] = df_orders_clean["review_score"].fillna(
        df_orders_clean["review_score"].median()
    )
    df_orders_clean["date_key"] = (
        df_orders_clean["order_purchase_timestamp"].dt.strftime("%Y%m%d").astype(int)
    )

    # =========================================================================
    # PEMBANGUNAN 5 TABEL DIMENSI
    # =========================================================================

    # 1. dim_date
    dim_date = _build_dim_date(df_orders_clean["order_purchase_timestamp"])

    # 2. dim_payment
    dim_payment = (
        df_orders_clean[["primary_payment_type", "installment_tier"]]
        .drop_duplicates()
        .sort_values(["primary_payment_type", "installment_tier"])
        .reset_index(drop=True)
    )
    dim_payment.insert(0, "payment_key", np.arange(1, len(dim_payment) + 1))

    # 3. dim_customer (terintegrasi hasil segmentasi K-Means Extended RFM+ k=5)
    # Ambil lokasi terbaru untuk setiap customer_unique_id
    cust_latest_loc = (
        df_orders_clean.sort_values("order_purchase_timestamp")
        .drop_duplicates(subset=["customer_unique_id"], keep="last")[
            ["customer_unique_id", "customer_city", "customer_state"]
        ]
        .copy()
    )
    cust_latest_loc["customer_region"] = (
        cust_latest_loc["customer_state"].map(BRAZIL_STATE_TO_REGION).fillna("Unknown")
    )

    seg_cols = [
        "customer_unique_id",
        "is_repeat",
        "recency",
        "frequency",
        "monetary",
        "cluster_km_ext5",
        "segment_persona",
        "strategic_objective",
        "recommended_action",
    ]
    dim_customer = cust_latest_loc.merge(
        segments_c[seg_cols].drop_duplicates(subset=["customer_unique_id"]),
        on="customer_unique_id",
        how="left",
    )
    dim_customer["segment_persona"] = dim_customer["segment_persona"].fillna("Unassigned")
    dim_customer["strategic_objective"] = dim_customer["strategic_objective"].fillna("-")
    dim_customer["recommended_action"] = dim_customer["recommended_action"].fillna("-")
    dim_customer["is_repeat"] = dim_customer["is_repeat"].fillna(0).astype(int)
    dim_customer["cluster_km_ext5"] = dim_customer["cluster_km_ext5"].fillna(-1).astype(int)
    dim_customer = dim_customer.sort_values("customer_unique_id").reset_index(drop=True)
    dim_customer.insert(0, "customer_key", np.arange(1, len(dim_customer) + 1))

    # 4. dim_product (translasi kategori Portugis -> Inggris + dimensi fisik)
    valid_items = items_c.merge(
        df_orders_clean[["order_id", "date_key", "customer_unique_id", "primary_payment_type", "installment_tier"]],
        on="order_id",
        how="inner",
    )
    dim_product = (
        products_c[products_c["product_id"].isin(valid_items["product_id"].unique())]
        .merge(translation_c, on="product_category_name", how="left")
        .copy()
    )
    dim_product["category_pt"] = dim_product["product_category_name"].fillna("unknown")
    dim_product["category_en"] = (
        dim_product["product_category_name_english"]
        .fillna(dim_product["category_pt"])
        .replace("", "unknown")
    )
    dim_product["weight_g"] = dim_product["product_weight_g"].fillna(0.0)
    dim_product["volume_cm3"] = (
        dim_product["product_length_cm"].fillna(0.0)
        * dim_product["product_height_cm"].fillna(0.0)
        * dim_product["product_width_cm"].fillna(0.0)
    )
    dim_product["photos_qty"] = dim_product["product_photos_qty"].fillna(0).astype(int)
    dim_product = (
        dim_product[
            [
                "product_id",
                "category_pt",
                "category_en",
                "weight_g",
                "volume_cm3",
                "photos_qty",
            ]
        ]
        .sort_values("product_id")
        .reset_index(drop=True)
    )
    dim_product.insert(0, "product_key", np.arange(1, len(dim_product) + 1))

    # 5. dim_seller
    dim_seller = sellers_c[sellers_c["seller_id"].isin(valid_items["seller_id"].unique())][
        ["seller_id", "seller_city", "seller_state"]
    ].copy()
    dim_seller["seller_region"] = (
        dim_seller["seller_state"].map(BRAZIL_STATE_TO_REGION).fillna("Unknown")
    )
    dim_seller = dim_seller.sort_values("seller_id").reset_index(drop=True)
    dim_seller.insert(0, "seller_key", np.arange(1, len(dim_seller) + 1))

    # =========================================================================
    # PEMBANGUNAN 2 TABEL FAKTA
    # =========================================================================

    # 1. fact_orders (Grain: 1 baris per pesanan delivered)
    fact_orders = (
        df_orders_clean.merge(
            dim_customer[["customer_key", "customer_unique_id"]],
            on="customer_unique_id",
            how="inner",
        )
        .merge(
            dim_payment[["payment_key", "primary_payment_type", "installment_tier"]],
            on=["primary_payment_type", "installment_tier"],
            how="inner",
        )[
            [
                "order_id",
                "date_key",
                "customer_key",
                "payment_key",
                "order_value",
                "items_price",
                "freight_value",
                "freight_ratio",
                "item_count",
                "distinct_products",
                "max_installments",
                "delivery_days",
                "is_late",
                "review_score",
            ]
        ]
        .copy()
    )

    # 2. fact_order_items (Grain: 1 baris per item produk dalam pesanan delivered)
    fact_order_items = (
        valid_items.merge(
            dim_customer[["customer_key", "customer_unique_id"]],
            on="customer_unique_id",
            how="inner",
        )
        .merge(dim_product[["product_key", "product_id"]], on="product_id", how="inner")
        .merge(dim_seller[["seller_key", "seller_id"]], on="seller_id", how="inner")
        .merge(
            dim_payment[["payment_key", "primary_payment_type", "installment_tier"]],
            on=["primary_payment_type", "installment_tier"],
            how="inner",
        )
        .copy()
    )
    fact_order_items["total_item_value"] = (
        fact_order_items["price"] + fact_order_items["freight_value"]
    )
    fact_order_items["quantity"] = 1
    fact_order_items = fact_order_items[
        [
            "order_id",
            "order_item_id",
            "date_key",
            "customer_key",
            "product_key",
            "seller_key",
            "payment_key",
            "price",
            "freight_value",
            "total_item_value",
            "quantity",
        ]
    ]

    star_tables: Dict[str, pd.DataFrame] = {
        "dim_date": dim_date,
        "dim_customer": dim_customer,
        "dim_product": dim_product,
        "dim_seller": dim_seller,
        "dim_payment": dim_payment,
        "fact_orders": fact_orders,
        "fact_order_items": fact_order_items,
    }

    etl_metrics: Dict[str, Any] = {
        "raw_orders_count": int(raw_orders_count),
        "raw_items_count": int(raw_items_count),
        "cleaned_orders_count": int(len(fact_orders)),
        "dropped_orders_count": int(raw_orders_count - len(fact_orders)),
        "loaded_fact_order_items": int(len(fact_order_items)),
        "loaded_dim_date": int(len(dim_date)),
        "loaded_dim_customer": int(len(dim_customer)),
        "loaded_dim_product": int(len(dim_product)),
        "loaded_dim_seller": int(len(dim_seller)),
        "loaded_dim_payment": int(len(dim_payment)),
    }

    return star_tables, etl_metrics
