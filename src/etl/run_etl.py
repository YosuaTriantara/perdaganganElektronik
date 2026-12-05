"""Orkestrator utama pipeline ETL (OLTP CSV -> Data Warehouse SQLite)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict

from .extract import extract_all
from .load import load_star_schema
from .transform import transform_to_star_schema

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "warehouse" / "olist_dw.db"


def run_etl_pipeline(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    db_path: Path | str = DEFAULT_DB_PATH,
    trigger_source: str = "cli",
    notes: str = "Full refresh dari sumber OLTP CSV + segmen Champion Model (CRISP-DM)",
) -> Dict[str, Any]:
    """Menjalankan pipeline Extract -> Transform -> Load secara end-to-end.

    Dapat dipanggil lewat CLI maupun langsung dari Admin Dashboard di tahap integrasi.
    """
    start_time = time.perf_counter()

    raw_data = extract_all(data_dir)
    star_tables, etl_metrics = transform_to_star_schema(raw_data)

    elapsed = time.perf_counter() - start_time
    run_id = load_star_schema(
        star_tables=star_tables,
        etl_metrics=etl_metrics,
        db_path=db_path,
        duration_seconds=elapsed,
        trigger_source=trigger_source,
        notes=notes,
    )

    total_elapsed = time.perf_counter() - start_time
    return {
        "run_id": run_id,
        "db_path": str(Path(db_path).resolve()),
        "duration_seconds": round(total_elapsed, 3),
        "metrics": etl_metrics,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Menjalankan pipeline ETL Olist (OLTP CSV -> Data Warehouse SQLite)."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--trigger-source", type=str, default="cli")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    result = run_etl_pipeline(
        data_dir=args.data_dir,
        db_path=args.db_path,
        trigger_source=args.trigger_source,
    )
    m = result["metrics"]
    print(f"[ETL SUCCESS] Run #{result['run_id']} selesai dalam {result['duration_seconds']:.2f} detik")
    print(f"Database DW       : {result['db_path']}")
    print(f"OLTP Orders Masuk : {m['raw_orders_count']:,}")
    print(f"DW fact_orders    : {m['cleaned_orders_count']:,} (dibuang: {m['dropped_orders_count']:,})")
    print(f"DW fact_order_items: {m['loaded_fact_order_items']:,}")
    print(
        "Dimensi           : "
        f"date={m['loaded_dim_date']:,}, "
        f"customer={m['loaded_dim_customer']:,}, "
        f"product={m['loaded_dim_product']:,}, "
        f"seller={m['loaded_dim_seller']:,}, "
        f"payment={m['loaded_dim_payment']:,}"
    )
