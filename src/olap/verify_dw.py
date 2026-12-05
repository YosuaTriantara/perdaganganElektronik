"""Skrip verifikasi integritas Data Warehouse dan demonstrasi 5 operasi OLAP."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from .queries import (
    DEFAULT_DB_PATH,
    PROJECT_ROOT,
    get_etl_audit_history,
    get_executive_kpis,
    get_segment_performance_matrix,
    olap_dice_sales,
    olap_drilldown_delivery_service,
    olap_pivot_revenue_segment_by_month,
    olap_rollup_geography,
    olap_rollup_time,
    olap_slice_by_segment,
)


def verify_data_warehouse(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Memeriksa integritas skema, rekonsiliasi angka terhadap CSV bersih, dan menjalankan demo OLAP."""
    print("=" * 72)
    print("1. VERIFIKASI INTEGRITAS DATA WAREHOUSE (SQLite)")
    print("=" * 72)

    with sqlite3.connect(db_path) as conn:
        fk_errors = conn.execute("PRAGMA foreign_key_check;").fetchall()
        assert len(fk_errors) == 0, f"Ditemukan pelanggaran FK: {fk_errors}"
        print("[OK] PRAGMA foreign_key_check: 0 pelanggaran")

        tables = [
            "dim_date",
            "dim_customer",
            "dim_product",
            "dim_seller",
            "dim_payment",
            "fact_orders",
            "fact_order_items",
            "etl_audit_log",
        ]
        for t in tables:
            cnt = conn.execute(f"SELECT COUNT(*) FROM {t};").fetchone()[0]
            print(f"  - {t:<20}: {cnt:>10,} baris")

    # Rekonsiliasi terhadap olist_orders_cleaned.csv dari notebook CRISP-DM
    cleaned_csv = PROJECT_ROOT / "data" / "olist_orders_cleaned.csv"
    if cleaned_csv.exists():
        df_ref = pd.read_csv(cleaned_csv)
        kpis = get_executive_kpis(db_path)
        ref_orders = len(df_ref)
        ref_rev = round(float(df_ref["order_value"].sum()), 2)
        assert int(kpis["total_orders"]) == ref_orders, (
            f"Selisih jumlah order: DW={kpis['total_orders']} vs CSV={ref_orders}"
        )
        assert abs(float(kpis["total_revenue"]) - ref_rev) < 0.05, (
            f"Selisih revenue: DW={kpis['total_revenue']} vs CSV={ref_rev}"
        )
        print(
            f"[OK] Rekonsiliasi 100% cocok dengan olist_orders_cleaned.csv "
            f"({ref_orders:,} pesanan, Revenue R$ {ref_rev:,.2f})"
        )

    print("\n" + "=" * 72)
    print("2. KPI EKSEKUTIF (DARI STAR SCHEMA)")
    print("=" * 72)
    for k, v in get_executive_kpis(db_path).items():
        print(f"  - {k:<26}: {v:,.2f}")

    print("\n" + "=" * 72)
    print("3. DEMONSTRASI 5 OPERASI OLAP")
    print("=" * 72)

    print("\n[A] ROLL-UP (Waktu -> Kuartal):")
    print(olap_rollup_time(level="quarter", db_path=db_path).to_string(index=False))

    print("\n[B] ROLL-UP (Geografis -> Region Brasil):")
    print(olap_rollup_geography(level="customer_region", db_path=db_path).to_string(index=False))

    print("\n[C] DRILL-DOWN (Keterlambatan & Review -> Bulan 2018-03, Region Southeast):")
    print(
        olap_drilldown_delivery_service(
            year_month="2018-03", region="Southeast", db_path=db_path
        )
        .head(8)
        .to_string(index=False)
    )

    seg_names = get_segment_performance_matrix(db_path)["segment_persona"].tolist()
    top_seg_1 = seg_names[0]
    top_seg_2 = seg_names[1] if len(seg_names) > 1 else seg_names[0]

    print(f"\n[D] SLICE (Segmen = '{top_seg_1}', Top 5 Kategori):")
    print(
        olap_slice_by_segment(
            segment_persona=top_seg_1,
            top_n_categories=5,
            db_path=db_path,
        ).to_string(index=False)
    )

    print(f"\n[E] DICE (Tahun=2018, Region=Southeast/South, Segmen '{top_seg_1}' & '{top_seg_2}', Credit Card):")
    print(
        olap_dice_sales(
            years=[2018],
            regions=["Southeast", "South"],
            segments=[top_seg_1, top_seg_2],
            payment_types=["credit_card"],
            db_path=db_path,
        ).to_string(index=False)
    )

    print("\n[F] PIVOT (5 Bulan Terakhir x Segmen Pelanggan):")
    print(olap_pivot_revenue_segment_by_month(db_path=db_path).tail(5).to_string())

    print("\n" + "=" * 72)
    print("4. INTEGRASI BI + DATA SCIENCE (MATRIKS SEGMEN)")
    print("=" * 72)
    seg_df = get_segment_performance_matrix(db_path=db_path)
    print(
        seg_df[
            [
                "segment_persona",
                "total_customers",
                "customer_share_pct",
                "total_revenue",
                "revenue_share_pct",
                "aov",
                "late_rate_pct",
                "avg_review_score",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 72)
    print("5. LOG AUDIT ETL (SIAP UNTUK ADMIN DASHBOARD)")
    print("=" * 72)
    print(get_etl_audit_history(limit=5, db_path=db_path).to_string(index=False))


if __name__ == "__main__":
    verify_data_warehouse()
