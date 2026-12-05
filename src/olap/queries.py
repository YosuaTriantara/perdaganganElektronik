"""Lapisan Query OLAP & KPI di atas Data Warehouse SQLite (Star Schema)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "warehouse" / "olist_dw.db"

ALLOWED_TIME_LEVELS = {"year", "quarter", "year_month", "full_date"}
ALLOWED_GEO_LEVELS = {"customer_region", "customer_state", "customer_city"}


def _query_df(
    sql: str,
    params: Optional[Iterable[Any]] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Database Data Warehouse tidak ditemukan di {path.resolve()}. "
            "Jalankan `python -m src.etl.run_etl` terlebih dahulu."
        )
    with sqlite3.connect(path) as conn:
        return pd.read_sql_query(sql, conn, params=list(params) if params else None)


def get_executive_kpis(db_path: Path | str = DEFAULT_DB_PATH) -> Dict[str, float]:
    """Menghitung seluruh KPI eksekutif e-commerce langsung dari Star Schema."""
    order_sql = """
        SELECT
            ROUND(SUM(order_value), 2)                     AS total_revenue,
            COUNT(order_id)                                AS total_orders,
            ROUND(SUM(order_value) / COUNT(order_id), 2)   AS aov,
            ROUND(AVG(is_late) * 100.0, 2)                 AS late_delivery_rate_pct,
            ROUND(AVG(delivery_days), 2)                   AS avg_delivery_days,
            ROUND(AVG(review_score), 2)                    AS avg_review_score,
            ROUND(SUM(freight_value) / SUM(order_value) * 100.0, 2) AS freight_ratio_pct
        FROM fact_orders;
    """
    cust_sql = """
        SELECT
            COUNT(customer_key)                            AS total_customers,
            ROUND(AVG(is_repeat) * 100.0, 2)               AS repeat_purchase_rate_pct
        FROM dim_customer;
    """
    order_kpis = _query_df(order_sql, db_path=db_path).iloc[0].to_dict()
    cust_kpis = _query_df(cust_sql, db_path=db_path).iloc[0].to_dict()
    return {**order_kpis, **cust_kpis}


def olap_rollup_time(
    level: str = "year_month",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Operasi OLAP Roll-up berdasarkan hierarki waktu (full_date -> year_month -> quarter -> year)."""
    if level not in ALLOWED_TIME_LEVELS:
        raise ValueError(f"level harus salah satu dari {sorted(ALLOWED_TIME_LEVELS)}")

    if level == "quarter":
        group_expr = "d.year || '-' || d.quarter"
    else:
        group_expr = f"d.{level}"

    sql = f"""
        SELECT
            {group_expr}                                     AS time_period,
            COUNT(f.order_id)                                AS total_orders,
            ROUND(SUM(f.order_value), 2)                     AS total_revenue,
            ROUND(SUM(f.order_value) / COUNT(f.order_id), 2) AS aov,
            ROUND(AVG(f.is_late) * 100.0, 2)                 AS late_rate_pct,
            ROUND(AVG(f.review_score), 2)                    AS avg_review_score
        FROM fact_orders f
        JOIN dim_date d ON f.date_key = d.date_key
        GROUP BY {group_expr}
        ORDER BY {group_expr};
    """
    return _query_df(sql, db_path=db_path)


def olap_rollup_geography(
    level: str = "customer_region",
    limit: int = 20,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Operasi OLAP Roll-up berdasarkan hierarki geografis (city -> state -> region)."""
    if level not in ALLOWED_GEO_LEVELS:
        raise ValueError(f"level harus salah satu dari {sorted(ALLOWED_GEO_LEVELS)}")

    sql = f"""
        SELECT
            c.{level}                                        AS geo_unit,
            COUNT(DISTINCT c.customer_key)                   AS total_customers,
            COUNT(f.order_id)                                AS total_orders,
            ROUND(SUM(f.order_value), 2)                     AS total_revenue,
            ROUND(AVG(f.delivery_days), 2)                   AS avg_delivery_days,
            ROUND(AVG(f.is_late) * 100.0, 2)                 AS late_rate_pct,
            ROUND(AVG(f.review_score), 2)                    AS avg_review_score
        FROM fact_orders f
        JOIN dim_customer c ON f.customer_key = c.customer_key
        GROUP BY c.{level}
        ORDER BY total_revenue DESC
        LIMIT ?;
    """
    return _query_df(sql, params=[limit], db_path=db_path)


def olap_drilldown_delivery_service(
    year_month: Optional[str] = None,
    region: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Operasi OLAP Drill-down untuk mendiagnosis keterlambatan & penurunan skor ulasan.

    Semakin banyak filter yang diisi (year_month -> region), rincian turun ke level lebih detail.
    """
    clauses: List[str] = []
    params: List[Any] = []

    if year_month:
        clauses.append("d.year_month = ?")
        params.append(year_month)
    if region:
        clauses.append("c.customer_region = ?")
        params.append(region)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    if year_month and region:
        select_cols = "d.year_month, c.customer_region, c.customer_state, c.segment_persona"
    elif year_month:
        select_cols = "d.year_month, c.customer_region, c.customer_state"
    else:
        select_cols = "d.year_month, c.customer_region"

    sql = f"""
        SELECT
            {select_cols},
            COUNT(f.order_id)                AS total_orders,
            ROUND(SUM(f.order_value), 2)     AS total_revenue,
            ROUND(AVG(f.delivery_days), 2)   AS avg_delivery_days,
            ROUND(AVG(f.is_late) * 100.0, 2) AS late_rate_pct,
            ROUND(AVG(f.review_score), 2)    AS avg_review_score
        FROM fact_orders f
        JOIN dim_date d ON f.date_key = d.date_key
        JOIN dim_customer c ON f.customer_key = c.customer_key
        {where_sql}
        GROUP BY {select_cols}
        ORDER BY late_rate_pct DESC, total_orders DESC;
    """
    return _query_df(sql, params=params, db_path=db_path)


def olap_slice_by_segment(
    segment_persona: str,
    top_n_categories: int = 10,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Operasi OLAP Slice: memotong kubus pada satu segmen pelanggan untuk melihat top kategori produk."""
    sql = """
        SELECT
            p.category_en                                    AS category,
            COUNT(DISTINCT fi.order_id)                      AS total_orders,
            SUM(fi.quantity)                                 AS total_items,
            ROUND(SUM(fi.total_item_value), 2)               AS total_revenue,
            ROUND(AVG(fi.price), 2)                          AS avg_item_price
        FROM fact_order_items fi
        JOIN dim_customer c ON fi.customer_key = c.customer_key
        JOIN dim_product p ON fi.product_key = p.product_key
        WHERE c.segment_persona = ?
        GROUP BY p.category_en
        ORDER BY total_revenue DESC
        LIMIT ?;
    """
    return _query_df(sql, params=[segment_persona, top_n_categories], db_path=db_path)


def olap_dice_sales(
    years: Optional[List[int]] = None,
    regions: Optional[List[str]] = None,
    segments: Optional[List[str]] = None,
    payment_types: Optional[List[str]] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Operasi OLAP Dice: memilih kombinasi nilai dari beberapa dimensi secara bersamaan."""
    clauses: List[str] = []
    params: List[Any] = []

    def _add_in_clause(col: str, values: Optional[List[Any]]) -> None:
        if values:
            placeholders = ", ".join(["?"] * len(values))
            clauses.append(f"{col} IN ({placeholders})")
            params.extend(values)

    _add_in_clause("d.year", years)
    _add_in_clause("c.customer_region", regions)
    _add_in_clause("c.segment_persona", segments)
    _add_in_clause("pm.primary_payment_type", payment_types)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    sql = f"""
        SELECT
            d.year,
            c.customer_region,
            c.segment_persona,
            pm.primary_payment_type,
            COUNT(f.order_id)                                AS total_orders,
            ROUND(SUM(f.order_value), 2)                     AS total_revenue,
            ROUND(SUM(f.order_value) / COUNT(f.order_id), 2) AS aov,
            ROUND(AVG(f.review_score), 2)                    AS avg_review_score
        FROM fact_orders f
        JOIN dim_date d ON f.date_key = d.date_key
        JOIN dim_customer c ON f.customer_key = c.customer_key
        JOIN dim_payment pm ON f.payment_key = pm.payment_key
        {where_sql}
        GROUP BY d.year, c.customer_region, c.segment_persona, pm.primary_payment_type
        ORDER BY total_revenue DESC;
    """
    return _query_df(sql, params=params, db_path=db_path)


def olap_pivot_revenue_segment_by_month(
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Operasi OLAP Pivot: memutar sudut pandang pendapatan (year_month x segment_persona)."""
    sql = """
        SELECT
            d.year_month,
            c.segment_persona,
            ROUND(SUM(f.order_value), 2) AS total_revenue
        FROM fact_orders f
        JOIN dim_date d ON f.date_key = d.date_key
        JOIN dim_customer c ON f.customer_key = c.customer_key
        GROUP BY d.year_month, c.segment_persona
        ORDER BY d.year_month;
    """
    df = _query_df(sql, db_path=db_path)
    pivot = df.pivot_table(
        index="year_month",
        columns="segment_persona",
        values="total_revenue",
        aggfunc="sum",
        fill_value=0.0,
    )
    pivot["Total"] = pivot.sum(axis=1)
    return pivot.round(2)


def get_segment_performance_matrix(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Integrasi BI + Data Science: metrik kinerja & rekomendasi aksi tiap segmen pelanggan."""
    sql = """
        SELECT
            c.segment_persona,
            COUNT(DISTINCT c.customer_key)                   AS total_customers,
            COUNT(f.order_id)                                AS total_orders,
            ROUND(SUM(f.order_value), 2)                     AS total_revenue,
            ROUND(SUM(f.order_value) / COUNT(f.order_id), 2) AS aov,
            ROUND(AVG(f.delivery_days), 2)                   AS avg_delivery_days,
            ROUND(AVG(f.is_late) * 100.0, 2)                 AS late_rate_pct,
            ROUND(AVG(f.review_score), 2)                    AS avg_review_score,
            MAX(c.strategic_objective)                       AS strategic_objective,
            MAX(c.recommended_action)                        AS recommended_action
        FROM fact_orders f
        JOIN dim_customer c ON f.customer_key = c.customer_key
        GROUP BY c.segment_persona
        ORDER BY c.segment_persona;
    """
    df = _query_df(sql, db_path=db_path)
    df["customer_share_pct"] = (df["total_customers"] / df["total_customers"].sum() * 100).round(2)
    df["revenue_share_pct"] = (df["total_revenue"] / df["total_revenue"].sum() * 100).round(2)
    return df


def get_etl_audit_history(
    limit: int = 10,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Mengambil riwayat eksekusi pipeline ETL untuk pemantauan di Admin Dashboard."""
    sql = """
        SELECT
            run_id,
            run_timestamp_utc,
            trigger_source,
            status,
            duration_seconds,
            raw_orders_count,
            cleaned_orders_count,
            dropped_orders_count,
            loaded_fact_order_items,
            loaded_dim_customer,
            notes
        FROM etl_audit_log
        ORDER BY run_id DESC
        LIMIT ?;
    """
    return _query_df(sql, params=[limit], db_path=db_path)


def get_filter_options(db_path: Path | str = DEFAULT_DB_PATH) -> Dict[str, List[Any]]:
    """Mengambil nilai unik tiap dimensi untuk mengisi kontrol filter OLAP di dashboard."""
    years = _query_df(
        "SELECT DISTINCT year FROM dim_date ORDER BY year;",
        db_path=db_path,
    )["year"].tolist()
    year_months = _query_df(
        "SELECT DISTINCT year_month FROM dim_date ORDER BY year_month;",
        db_path=db_path,
    )["year_month"].tolist()
    regions = _query_df(
        "SELECT DISTINCT customer_region FROM dim_customer WHERE customer_region IS NOT NULL ORDER BY customer_region;",
        db_path=db_path,
    )["customer_region"].tolist()
    segments = _query_df(
        "SELECT DISTINCT segment_persona FROM dim_customer WHERE segment_persona IS NOT NULL ORDER BY segment_persona;",
        db_path=db_path,
    )["segment_persona"].tolist()
    payment_types = _query_df(
        "SELECT DISTINCT primary_payment_type FROM dim_payment WHERE primary_payment_type IS NOT NULL ORDER BY primary_payment_type;",
        db_path=db_path,
    )["primary_payment_type"].tolist()
    return {
        "years": years,
        "year_months": year_months,
        "regions": regions,
        "segments": segments,
        "payment_types": payment_types,
    }


def get_kpi_quarter_comparison(db_path: Path | str = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Membandingkan dua kuartal penuh terakhir (mis. 2018-Q2 vs 2018-Q1) sebagai pembanding KPI."""
    quarterly = olap_rollup_time(level="quarter", db_path=db_path)
    if len(quarterly) < 2:
        return {}

    # Gunakan 2018-Q2 vs 2018-Q1 bila tersedia karena 2018-Q3 hanya mencakup Jul-Agu (parsial).
    if "2018-Q2" in quarterly["time_period"].values and "2018-Q1" in quarterly["time_period"].values:
        curr = quarterly[quarterly["time_period"] == "2018-Q2"].iloc[0]
        prev = quarterly[quarterly["time_period"] == "2018-Q1"].iloc[0]
    else:
        curr = quarterly.iloc[-1]
        prev = quarterly.iloc[-2]

    def _pct(c: float, p: float) -> float:
        return round(((c - p) / p) * 100.0, 2) if p else 0.0

    return {
        "current_period": str(curr["time_period"]),
        "previous_period": str(prev["time_period"]),
        "revenue_pct": _pct(float(curr["total_revenue"]), float(prev["total_revenue"])),
        "orders_pct": _pct(float(curr["total_orders"]), float(prev["total_orders"])),
        "aov_pct": _pct(float(curr["aov"]), float(prev["aov"])),
        "late_rate_diff": round(float(curr["late_rate_pct"]) - float(prev["late_rate_pct"]), 2),
        "review_diff": round(float(curr["avg_review_score"]) - float(prev["avg_review_score"]), 2),
    }


def get_dw_table_summary(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Mengembalikan jumlah baris aktual setiap tabel Star Schema di Data Warehouse."""
    tables = [
        ("fact_orders", "Tabel Fakta", "1 baris per pesanan delivered valid"),
        ("fact_order_items", "Tabel Fakta", "1 baris per item produk dalam pesanan"),
        ("dim_customer", "Tabel Dimensi", "Pelanggan unik + profil RFM & 5 persona K-Means"),
        ("dim_product", "Tabel Dimensi", "Katalog produk & kategori bahasa Inggris"),
        ("dim_seller", "Tabel Dimensi", "Penjual marketplace & wilayah geografis"),
        ("dim_date", "Tabel Dimensi", "Hierarki kalender (harian, bulanan, kuartal, tahun)"),
        ("dim_payment", "Tabel Dimensi", "Kombinasi metode pembayaran & tingkat cicilan"),
    ]
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"Database Data Warehouse tidak ditemukan di {path.resolve()}.")

    rows: List[Dict[str, Any]] = []
    with sqlite3.connect(path) as conn:
        for table_name, table_type, desc in tables:
            count = conn.execute(f"SELECT COUNT(*) FROM {table_name};").fetchone()[0]
            rows.append(
                {
                    "table_name": table_name,
                    "table_type": table_type,
                    "row_count": int(count),
                    "description": desc,
                }
            )
    return pd.DataFrame(rows)


def get_customers_by_segment(
    segment_persona: str,
    limit: int = 500,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Mengambil daftar pelanggan pada segmen tertentu untuk pratinjau dan ekspor kampanye CRM."""
    sql = """
        SELECT
            customer_unique_id,
            customer_region,
            customer_state,
            customer_city,
            ROUND(recency, 1)  AS recency_days,
            CAST(frequency AS INTEGER) AS frequency,
            ROUND(monetary, 2) AS monetary_brl,
            is_repeat,
            segment_persona,
            recommended_action
        FROM dim_customer
        WHERE segment_persona = ?
        ORDER BY monetary DESC
        LIMIT ?;
    """
    return _query_df(sql, params=[segment_persona, limit], db_path=db_path)
