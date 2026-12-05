"""Entry point utama Dashboard Terpadu BI & Segmentasi Pelanggan Olist (Streamlit)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Pastikan direktori app/ dan root proyek masuk sys.path saat dijalankan via `streamlit run app/app.py`
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for _p in (str(APP_DIR), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from components.data_loader import is_dw_ready
from components.theme import inject_theme_css
from config.roles import get_role_config
from views.admin_etl import render_admin_etl_page
from views.executive import render_executive_page
from views.olap_explorer import render_olap_page
from views.segmentation import render_segmentation_page
from src.etl.run_etl import run_etl_pipeline

st.set_page_config(
    page_title="Olist Analytics | Dashboard Bisnis & Pelanggan",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme_css()


def _render_dw_missing_error() -> None:
    st.error("Basis data analitik (`data/warehouse/olist_dw.db`) belum ditemukan.")
    st.write(
        "Jalankan pemrosesan data terlebih dahulu melalui terminal (`python -m src.etl.run_etl`) "
        "atau klik tombol di bawah untuk membangun basis data secara otomatis."
    )
    if st.button("Bangun Basis Data Sekarang", type="primary"):
        with st.status("Menyiapkan basis data analitik...", expanded=True) as status_box:
            try:
                res = run_etl_pipeline(trigger_source="streamlit_bootstrap")
                st.cache_data.clear()
                status_box.update(label=f"Selesai dalam {res['duration_seconds']:.2f} detik.", state="complete")
                st.rerun()
            except Exception as exc:
                status_box.update(label="Gagal menyiapkan basis data.", state="error")
                st.error(str(exc))


def main() -> None:
    if "active_role" not in st.session_state:
        st.session_state["active_role"] = "executive"

    role = get_role_config(st.session_state["active_role"])

    # Pastikan halaman aktif selalu valid untuk peran yang dipilih (bebas error Page not found)
    if "active_page" not in st.session_state or st.session_state["active_page"] not in role.allowed_pages:
        st.session_state["active_page"] = role.allowed_pages[0]

    if not is_dw_ready():
        _render_dw_missing_error()
        return

    page_titles = {
        "executive": "Ringkasan kinerja",
        "olap": "Pasar dan penjualan" if role.key != "admin" else "Analitik OLAP",
        "segmentation": "Persetujuan strategi" if role.key == "executive" else "Segmentasi dan strategi",
        "admin_etl": "Admin, evaluasi & ETL",
    }

    page_handlers = {
        "executive": render_executive_page,
        "olap": render_olap_page,
        "segmentation": render_segmentation_page,
        "admin_etl": render_admin_etl_page,
    }

    # Sidebar bersih: 1. Identitas Olist Analytics di paling atas, 2. Menu halaman peran, 3. Cakupan data
    with st.sidebar:
        st.html(
            "<div class='sidebar-brand'>"
            "<div class='sidebar-brand-title'>Olist Analytics</div>"
            "<div class='sidebar-brand-sub'>Dashboard bisnis dan segmentasi pelanggan</div>"
            "</div>"
        )

        active_page = st.session_state["active_page"]
        for page_key in role.allowed_pages:
            is_active = page_key == active_page
            btn_key = f"nav_item_{'active' if is_active else 'idle'}_{page_key}"
            if st.button(
                page_titles[page_key],
                key=btn_key,
                width="stretch",
            ):
                st.session_state["active_page"] = page_key
                st.rerun()

    # Render halaman aktif
    handler = page_handlers[st.session_state["active_page"]]
    handler(role)


if __name__ == "__main__":
    main()
