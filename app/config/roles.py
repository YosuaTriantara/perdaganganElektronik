"""Definisi 3 peran pengguna (RBAC) dan matriks hak akses halaman serta fitur."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class RoleConfig:
    key: str
    label: str
    level: str
    initials: str
    greeting: str
    subtitle: str
    allowed_pages: Tuple[str, ...]
    can_propose_strategy: bool = False
    can_approve_strategy: bool = False
    can_execute_strategy: bool = False
    can_predict: bool = False
    can_export_crm: bool = False
    can_run_etl: bool = False


CANONICAL_PAGE_ORDER: Tuple[str, ...] = (
    "executive",
    "olap",
    "segmentation",
    "admin_etl",
)

PAGE_TITLES: Dict[str, str] = {
    "executive": "Ringkasan Kinerja",
    "olap": "Analisis Pasar & OLAP",
    "segmentation": "Segmentasi & Strategi",
    "admin_etl": "Evaluasi Model",
}


ROLES: Dict[str, RoleConfig] = {
    "executive": RoleConfig(
        key="executive",
        label="Eksekutif",
        level="Pengambil Keputusan",
        initials="EK",
        greeting="Selamat datang, Eksekutif",
        subtitle="Pantau kinerja bisnis utama, kontribusi kelompok pelanggan, serta tinjau dan setujui pengajuan strategi pemasaran.",
        allowed_pages=("executive", "segmentation"),
        can_approve_strategy=True,
    ),
    "marketing": RoleConfig(
        key="marketing",
        label="Manajer Pemasaran",
        level="Strategi & Kampanye",
        initials="MK",
        greeting="Selamat datang, Manajer Pemasaran",
        subtitle="Lihat profil kelompok pelanggan dan tren penjualan untuk menyusun, mengajukan, serta menjalankan kampanye pemasaran.",
        allowed_pages=("executive", "olap", "segmentation"),
        can_propose_strategy=True,
        can_execute_strategy=True,
        can_predict=True,
        can_export_crm=True,
    ),
    "admin": RoleConfig(
        key="admin",
        label="Admin & Data Scientist",
        level="Data, ETL & Pemodelan ML",
        initials="AD",
        greeting="Selamat datang, Admin & Data Scientist",
        subtitle="Kelola Data Warehouse, jalankan ETL, evaluasi kinerja model clustering, dan proses scoring pelanggan baru.",
        allowed_pages=("executive", "olap", "segmentation", "admin_etl"),
        can_propose_strategy=True,
        can_approve_strategy=True,
        can_execute_strategy=True,
        can_predict=True,
        can_export_crm=True,
        can_run_etl=True,
    ),
}

ROLE_ORDER = ("executive", "marketing", "admin")


def get_role_config(role_key: str) -> RoleConfig:
    return ROLES.get(role_key, ROLES["executive"])
