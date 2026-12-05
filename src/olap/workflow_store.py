"""Penyimpanan persisten alur kerja strategi pemasaran & batch scoring di SQLite."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .queries import DEFAULT_DB_PATH

WORKFLOW_DDL = """
CREATE TABLE IF NOT EXISTS marketing_strategies (
    strategy_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    segment_persona     TEXT NOT NULL,
    title               TEXT NOT NULL,
    objective           TEXT NOT NULL,
    action_plan         TEXT NOT NULL,
    discount_pct        REAL NOT NULL DEFAULT 0.0,
    min_spend_brl       REAL NOT NULL DEFAULT 0.0,
    status              TEXT NOT NULL DEFAULT 'Menunggu Persetujuan',
    proposed_by         TEXT NOT NULL DEFAULT 'Manajer Pemasaran',
    executive_notes     TEXT NOT NULL DEFAULT '',
    execution_notes     TEXT NOT NULL DEFAULT '',
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS batch_scoring_runs (
    batch_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_timestamp_utc   TEXT NOT NULL,
    source_filename     TEXT NOT NULL,
    total_customers     INTEGER NOT NULL,
    notes               TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS batch_scoring_results (
    result_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id              INTEGER NOT NULL,
    customer_ref          TEXT NOT NULL,
    recency               REAL NOT NULL,
    frequency             REAL NOT NULL,
    monetary              REAL NOT NULL,
    avg_basket_size       REAL NOT NULL,
    avg_review_score      REAL NOT NULL,
    predicted_cluster     INTEGER NOT NULL,
    segment_persona       TEXT NOT NULL,
    strategic_objective   TEXT NOT NULL DEFAULT '',
    recommended_action    TEXT NOT NULL,
    euclidean_distance    REAL,
    relative_affinity_pct REAL,
    FOREIGN KEY (batch_id) REFERENCES batch_scoring_runs(batch_id)
);
"""

SEED_STRATEGIES = [
    (
        "1. High-Value Bulk Buyers (Multi-Item)",
        "Bounce-Back Voucher & Paket Bundling Pembelian Kedua",
        "Konversi Pembelian Ulang & Retensi Volume",
        "Pengiriman voucher diskon 30 hari pascatransaksi pertama disertai paket bundling volume dan cicilan 0% pada kategori furniture_decor serta bed_bath_table.",
        12.0,
        250.0,
        "Menunggu Persetujuan",
        "Manajer Pemasaran",
        "",
        "",
    ),
    (
        "2. High-Value Satisfied Spenders",
        "Program VIP Loyalty, Early Access & Referral",
        "Retensi VIP, Cross-Selling Premium & Advocacy",
        "Akses awal produk unggulan, bonus poin referral, dan prioritas ongkir untuk mempertahankan pelanggan bernilai belanja tinggi tanpa menggerus margin.",
        8.0,
        220.0,
        "Disetujui",
        "Manajer Pemasaran",
        "Disetujui. Fokuskan insentif pada nilai tambah layanan dan referral tanpa diskon terlalu dalam.",
        "Materi kampanye VIP dan daftar target pelanggan siap dikirim.",
    ),
    (
        "3. Recent Active Regulars (Promising)",
        "Gratis Ongkir Minimum Belanja & Cross-Sell H+14",
        "Habit Building & Peningkatan Nilai Keranjang (AOV)",
        "Penawaran gratis ongkir untuk transaksi di atas R$ 160 serta rekomendasi produk pelengkap otomatis pada H+14 dan H+30 setelah pesanan tiba.",
        5.0,
        160.0,
        "Sedang Berjalan",
        "Manajer Pemasaran",
        "Disetujui dengan batas belanja minimum R$ 160 agar AOV meningkat.",
        "Gelombang pertama berjalan pada pelanggan aktif terbaru.",
    ),
    (
        "4. Hibernating / Dormant Value Buyers",
        "Reaktivasi Selektif Email Win-Back Otomatis",
        "Reaktivasi Selektif & Efisiensi Biaya Retargeting",
        "Kampanye musiman 'We Miss You' melalui kanal email berbiaya rendah khusus pelanggan pasif dengan histori belanja di atas median.",
        15.0,
        140.0,
        "Menunggu Persetujuan",
        "Manajer Pemasaran",
        "",
        "",
    ),
    (
        "5. Dissatisfied / At-Risk Service Recovery",
        "Apology Voucher & Penghentian Iklan Massal",
        "Pemulihan Layanan (Service Recovery) & Penghentian Iklan Massal",
        "Hentikan iklan promosi reguler untuk seluruh segmen ini; berikan apology voucher terarah khusus pelanggan bernilai tinggi yang terdampak keterlambatan pengiriman.",
        10.0,
        120.0,
        "Menunggu Persetujuan",
        "Manajer Pemasaran",
        "",
        "",
    ),
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def ensure_workflow_tables(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Memastikan tabel alur kerja strategi & batch scoring tersedia dan memiliki data awal."""
    path = Path(db_path)
    if not path.exists():
        return

    with sqlite3.connect(path) as conn:
        conn.executescript(WORKFLOW_DDL)
        # Migrasi aman untuk database lama yang belum memiliki kolom output lengkap
        existing_cols = {
            row[1]
            for row in conn.execute("PRAGMA table_info(batch_scoring_results);").fetchall()
        }
        migrations = [
            ("strategic_objective", "TEXT NOT NULL DEFAULT ''"),
            ("euclidean_distance", "REAL"),
            ("relative_affinity_pct", "REAL"),
        ]
        for col_name, col_def in migrations:
            if col_name not in existing_cols:
                conn.execute(
                    f"ALTER TABLE batch_scoring_results ADD COLUMN {col_name} {col_def};"
                )

        count = conn.execute("SELECT COUNT(*) FROM marketing_strategies;").fetchone()[0]
        if count == 0:
            now = _utc_now()
            conn.executemany(
                """
                INSERT INTO marketing_strategies (
                    segment_persona, title, objective, action_plan,
                    discount_pct, min_spend_brl, status, proposed_by,
                    executive_notes, execution_notes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [(*row, now, now) for row in SEED_STRATEGIES],
            )


def list_marketing_strategies(
    status_filter: Optional[List[str]] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Mengambil daftar usulan dan status strategi pemasaran."""
    ensure_workflow_tables(db_path)
    clauses: List[str] = []
    params: List[Any] = []
    if status_filter:
        placeholders = ", ".join(["?"] * len(status_filter))
        clauses.append(f"status IN ({placeholders})")
        params.extend(status_filter)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT
            strategy_id,
            segment_persona,
            title,
            objective,
            action_plan,
            discount_pct,
            min_spend_brl,
            status,
            proposed_by,
            executive_notes,
            execution_notes,
            created_at,
            updated_at
        FROM marketing_strategies
        {where_sql}
        ORDER BY strategy_id DESC;
    """
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=params if params else None)


def create_strategy_proposal(
    segment_persona: str,
    title: str,
    objective: str,
    action_plan: str,
    discount_pct: float,
    min_spend_brl: float,
    proposed_by: str = "Manajer Pemasaran",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Menyimpan usulan strategi pemasaran baru dengan status Menunggu Persetujuan."""
    ensure_workflow_tables(db_path)
    now = _utc_now()
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO marketing_strategies (
                segment_persona, title, objective, action_plan,
                discount_pct, min_spend_brl, status, proposed_by,
                executive_notes, execution_notes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'Menunggu Persetujuan', ?, '', '', ?, ?)
            """,
            (
                segment_persona,
                title.strip(),
                objective.strip(),
                action_plan.strip(),
                float(discount_pct),
                float(min_spend_brl),
                proposed_by,
                now,
                now,
            ),
        )
        return int(cur.lastrowid)


def review_strategy_by_executive(
    strategy_id: int,
    new_status: str,
    discount_pct: float,
    min_spend_brl: float,
    executive_notes: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Memperbarui keputusan Eksekutif (Disetujui / Perlu Revisi) beserta penyesuaian diskon."""
    ensure_workflow_tables(db_path)
    now = _utc_now()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            UPDATE marketing_strategies
            SET status = ?,
                discount_pct = ?,
                min_spend_brl = ?,
                executive_notes = ?,
                updated_at = ?
            WHERE strategy_id = ?;
            """,
            (
                new_status,
                float(discount_pct),
                float(min_spend_brl),
                executive_notes.strip(),
                now,
                int(strategy_id),
            ),
        )


def update_strategy_execution(
    strategy_id: int,
    new_status: str,
    execution_notes: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Memperbarui progres eksekusi strategi oleh Manajer Pemasaran."""
    ensure_workflow_tables(db_path)
    now = _utc_now()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            UPDATE marketing_strategies
            SET status = ?,
                execution_notes = ?,
                updated_at = ?
            WHERE strategy_id = ?;
            """,
            (
                new_status,
                execution_notes.strip(),
                now,
                int(strategy_id),
            ),
        )


def save_batch_scoring(
    source_filename: str,
    scored_df: pd.DataFrame,
    notes: str = "Batch scoring pelanggan baru menggunakan Champion Model manual (CRISP-DM)",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Menyimpan hasil prediksi batch pelanggan baru ke SQLite agar terbaca oleh Manajer Pemasaran."""
    ensure_workflow_tables(db_path)
    now = _utc_now()
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO batch_scoring_runs (
                run_timestamp_utc, source_filename, total_customers, notes
            ) VALUES (?, ?, ?, ?)
            """,
            (now, source_filename, int(len(scored_df)), notes),
        )
        batch_id = int(cur.lastrowid)

        records = [
            (
                batch_id,
                str(row.get("customer_ref", f"NEW-{idx + 1:04d}")),
                float(row.get("recency", 0.0)),
                float(row.get("frequency", 1.0)),
                float(row.get("monetary", 0.0)),
                float(row.get("avg_basket_size", 1.0)),
                float(row.get("avg_review_score", 5.0)),
                int(row["predicted_cluster"]),
                str(row["segment_persona"]),
                str(row.get("strategic_objective", "")),
                str(row["recommended_action"]),
                float(row["euclidean_distance"]) if pd.notna(row.get("euclidean_distance")) else None,
                float(row["relative_affinity_pct"]) if pd.notna(row.get("relative_affinity_pct")) else None,
            )
            for idx, (_, row) in enumerate(scored_df.iterrows())
        ]
        conn.executemany(
            """
            INSERT INTO batch_scoring_results (
                batch_id, customer_ref, recency, frequency, monetary,
                avg_basket_size, avg_review_score, predicted_cluster,
                segment_persona, strategic_objective, recommended_action,
                euclidean_distance, relative_affinity_pct
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        return batch_id


def get_batch_scoring_runs(
    limit: int = 10,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Mengambil riwayat batch scoring pelanggan baru."""
    ensure_workflow_tables(db_path)
    sql = """
        SELECT
            batch_id,
            run_timestamp_utc,
            source_filename,
            total_customers,
            notes
        FROM batch_scoring_runs
        ORDER BY batch_id DESC
        LIMIT ?;
    """
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=[limit])


def get_latest_batch_scoring_results(
    batch_id: Optional[int] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Mengambil hasil prediksi pelanggan baru dari batch terbaru atau batch_id tertentu."""
    ensure_workflow_tables(db_path)
    with sqlite3.connect(db_path) as conn:
        if batch_id is None:
            row = conn.execute(
                "SELECT batch_id FROM batch_scoring_runs ORDER BY batch_id DESC LIMIT 1;"
            ).fetchone()
            if not row:
                return pd.DataFrame()
            batch_id = int(row[0])

        sql = """
            SELECT
                customer_ref,
                recency,
                frequency,
                monetary,
                avg_basket_size,
                avg_review_score,
                predicted_cluster,
                segment_persona,
                strategic_objective,
                recommended_action,
                euclidean_distance,
                relative_affinity_pct
            FROM batch_scoring_results
            WHERE batch_id = ?
            ORDER BY result_id ASC;
        """
        return pd.read_sql_query(sql, conn, params=[batch_id])
