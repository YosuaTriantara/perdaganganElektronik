"""Halaman Admin & Data Scientist: Evaluasi Model ML Manual, Star Schema & Pipeline ETL."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from components.data_loader import (
    load_dw_table_summary,
    load_etl_history,
    load_model_benchmark,
    load_predictor_artifact,
    load_segment_matrix,
)
from components.theme import (
    SEGMENT_COLORS,
    format_int,
    style_fig,
)
from components.ui import (
    render_empty_state,
    render_insight_card,
    render_kpi_card,
    render_role_header,
    render_section_header,
)
from config.roles import PAGE_TITLES, RoleConfig
from src.etl.run_etl import run_etl_pipeline

FEATURE_DISPLAY_LABELS = {
    "recency": "Recency",
    "frequency": "Frequency",
    "monetary": "Monetary",
    "avg_basket_size": "Basket Size",
    "avg_review_score": "Review Score",
    "avg_freight_ratio": "Freight Ratio",
    "avg_installments": "Installments",
}


def render_admin_etl_page(role: RoleConfig) -> None:
    dw_tables = load_dw_table_summary()
    etl_hist = load_etl_history(limit=15)
    seg_df = load_segment_matrix()
    artifact = load_predictor_artifact()
    benchmark = load_model_benchmark()

    total_fact_orders = int(dw_tables.loc[dw_tables["table_name"] == "fact_orders", "row_count"].iloc[0])
    total_customers = int(dw_tables.loc[dw_tables["table_name"] == "dim_customer", "row_count"].iloc[0])
    last_run_status = str(etl_hist.iloc[0]["status"]) if not etl_hist.empty else "Belum Ada"
    last_run_dur = float(etl_hist.iloc[0]["duration_seconds"]) if not etl_hist.empty else 0.0

    fm = artifact.full_metrics
    sil_val = float(fm.get("silhouette", 0.0))
    dbi_val = float(fm.get("dbi", 0.0))
    chi_val = float(fm.get("chi", 0.0))
    m_spread = float(fm.get("monetary_spread", 0.0))

    render_role_header(
        role=role,
        page_title=PAGE_TITLES["admin_etl"],
        page_subtitle="Pusat kendali teknis Data Science & Data Engineering: evaluasi 3 algoritma manual (Scratch) serta audit Data Warehouse & ETL.",
        order_count_label=f"{format_int(total_fact_orders)} Fakta Pesanan",
    )

    render_insight_card(
        kicker="Data Science & Data Warehouse Governance",
        title=f"Champion Model {artifact.model_display_name} terintegrasi ke Star Schema",
        summary=(
            f"Seluruh evaluasi model manual tanpa library ML (Full Silhouette {sil_val:.3f}; DBI {dbi_val:.3f}; "
            f"CHI {chi_val:,.1f}; Monetary Spread {m_spread:.2f}x) serta pemeliharaan Star Schema SQLite "
            "dipusatkan di sini dan dibaca langsung dari artefak notebook CRISP-DM. Fitur prediksi pelanggan baru "
            "(input manual dan unggah CSV) tersedia pada menu Segmentasi & Strategi."
        ),
    )

    k1, k2, k3, k4 = st.columns(4, gap="small")
    with k1:
        render_kpi_card(
            "Champion Model",
            f"{artifact.algorithm.upper()} ({len(artifact.feature_cols)}D)",
            f"k={len(artifact.cluster_ids)} | Sil {sil_val:.3f} | DBI {dbi_val:.3f}",
            "info",
        )
    with k2:
        render_kpi_card("Status ETL Terakhir", last_run_status, f"{last_run_dur:.2f} detik", "positive" if last_run_status == "SUCCESS" else "warning")
    with k3:
        render_kpi_card("Baris dim_customer", format_int(total_customers), "0 FK violations", "neutral")
    with k4:
        render_kpi_card("Separasi Monetary", f"{m_spread:.2f}x", f"{len(artifact.feature_cols)} fitur aktif", "positive")

    tab_eval, tab_etl = st.tabs(
        [
            "Evaluasi Model Clustering (ML)",
            "Data Warehouse & Pipeline ETL",
        ]
    )

    # ---------------- TAB 1: EVALUASI MODEL CLUSTERING ----------------
    with tab_eval:
        stage_c_rows = benchmark.get("stage_c_model_comparison", [])
        stage_a_rows = benchmark.get("stage_a_feature_selection", [])

        with st.container(key="card_admin_benchmark"):
            render_section_header(
                "Tahap C: Evaluasi Komparatif Kandidat Model Manual (Train vs Test)",
                "Dibaca langsung dari data/model_benchmark_results.json hasil eksekusi notebook CRISP-DM (80% Train / 20% Test).",
            )
            if not stage_c_rows:
                render_empty_state(
                    "Belum Ada Hasil Benchmark",
                    "Jalankan notebook/olist_customer_segmentation_crisp_dm.ipynb untuk menghasilkan data/model_benchmark_results.json.",
                )
            else:
                bench_df = pd.DataFrame(stage_c_rows)
                bench_plot = bench_df.copy()
                bench_plot["Label"] = bench_plot["Model"].str.replace(" [Champion]", " *", regex=False)
                b1, b2 = st.columns(2, gap="medium")
                with b1:
                    sil_df = bench_plot.dropna(subset=["Silhouette (Test)"]).sort_values("Silhouette (Test)", ascending=True)
                    fig_sil = px.bar(
                        sil_df,
                        x="Silhouette (Test)",
                        y="Label",
                        orientation="h",
                        labels={"Silhouette (Test)": "Silhouette Score Test (lebih tinggi lebih baik)", "Label": ""},
                        text="Silhouette (Test)",
                    )
                    fig_sil.update_traces(
                        marker_color=["#2563EB" if bool(c) else "#93C5FD" for c in sil_df["Is Champion"]],
                        texttemplate="%{text:.3f}",
                        textposition="outside",
                        hovertemplate="<b>%{y}</b><br>Silhouette Score (Test): <b>%{x:.4f}</b><extra></extra>",
                    )
                    fig_sil.update_xaxes(range=[0, max(0.5, float(sil_df["Silhouette (Test)"].max()) * 1.25)])
                    st.plotly_chart(style_fig(fig_sil, height=250, show_legend=False), width="stretch")
                with b2:
                    dbi_df = bench_plot.dropna(subset=["DBI (Test)"]).sort_values("DBI (Test)", ascending=False)
                    fig_dbi = px.bar(
                        dbi_df,
                        x="DBI (Test)",
                        y="Label",
                        orientation="h",
                        labels={"DBI (Test)": "Davies-Bouldin Index Test (lebih rendah lebih baik)", "Label": ""},
                        text="DBI (Test)",
                    )
                    fig_dbi.update_traces(
                        marker_color=["#2563EB" if bool(c) else "#CBD5E1" for c in dbi_df["Is Champion"]],
                        texttemplate="%{text:.3f}",
                        textposition="outside",
                        hovertemplate="<b>%{y}</b><br>Davies-Bouldin Index (Test): <b>%{x:.4f}</b><extra></extra>",
                    )
                    fig_dbi.update_xaxes(range=[0, max(1.8, float(dbi_df["DBI (Test)"].max()) * 1.22)])
                    st.plotly_chart(style_fig(fig_dbi, height=250, show_legend=False), width="stretch")

                with st.expander("Lihat tabel rincian metrik validasi Tahap C (Train vs Test)", expanded=True):
                    show_cols = [c for c in bench_df.columns if c not in ("Algoritma", "Is Champion")]
                    st.dataframe(bench_df[show_cols], width="stretch", hide_index=True)

                if stage_a_rows:
                    with st.expander("Lihat hasil Tahap A: Seleksi Ruang Fitur (S1 - S5)", expanded=False):
                        st.dataframe(pd.DataFrame(stage_a_rows).drop(columns=["Kode"], errors="ignore"), width="stretch", hide_index=True)

        c_left, c_right = st.columns([1.2, 1.0], gap="medium")
        with c_left:
            with st.container(key="card_admin_snake"):
                render_section_header(
                    f"Snake Plot Centroid {len(artifact.cluster_ids)} Klaster (Z-Score Terstandardisasi)",
                    f"Profil matematis {len(artifact.feature_cols)} dimensi aktif Champion Model ({artifact.feature_space_label}).",
                )
                prof_long = artifact.segment_profiles.melt(
                    id_vars="segment_persona",
                    var_name="Fitur",
                    value_name="Z-Score",
                )
                prof_long["Fitur"] = prof_long["Fitur"].map(lambda c: FEATURE_DISPLAY_LABELS.get(c, c))
                fig_snake = px.line(
                    prof_long,
                    x="Fitur",
                    y="Z-Score",
                    color="segment_persona",
                    markers=True,
                    color_discrete_map=SEGMENT_COLORS,
                    labels={"segment_persona": "Klaster"},
                )
                fig_snake.add_hline(y=0.0, line_dash="dot", line_color="#9CA3AF")
                fig_snake.update_traces(
                    hovertemplate="<b>%{fullData.name}</b><br>Fitur: %{x}<br>Z-Score: <b>%{y:+.2f}</b><extra></extra>"
                )
                st.plotly_chart(style_fig(fig_snake, height=340, show_legend=True), width="stretch")

        with c_right:
            with st.container(key="card_admin_scatter"):
                render_section_header(
                    "Validasi Operasional: Durasi Kirim vs Skor Ulasan",
                    "Memvalidasi separasi operasional kelompok pelanggan kurang puas dari kelompok lainnya.",
                )
                fig_rel = px.scatter(
                    seg_df,
                    x="avg_delivery_days",
                    y="avg_review_score",
                    size="total_customers",
                    color="segment_persona",
                    color_discrete_map=SEGMENT_COLORS,
                    custom_data=["total_customers", "total_revenue", "late_rate_pct", "aov"],
                    labels={
                        "avg_delivery_days": "Avg Delivery Days",
                        "avg_review_score": "Avg Review Score",
                        "segment_persona": "Klaster",
                    },
                )
                fig_rel.update_traces(
                    hovertemplate=(
                        "<b>%{fullData.name}</b><br>"
                        "Rata-rata kirim: <b>%{x:.1f} hari</b><br>"
                        "Skor ulasan: <b>%{y:.2f} / 5.00</b><br>"
                        "Pelanggan: %{customdata[0]:,}<br>"
                        "Pendapatan: R$ %{customdata[1]:,.0f}<br>"
                        "Keterlambatan: %{customdata[2]:.1f}%<br>"
                        "AOV: R$ %{customdata[3]:,.2f}<extra></extra>"
                    )
                )
                st.plotly_chart(style_fig(fig_rel, height=340, show_legend=False), width="stretch")

    # ---------------- TAB 2: MONITORING STAR SCHEMA & ETL ----------------
    with tab_etl:
        col_dw, col_action = st.columns([1.6, 1.0], gap="medium")
        with col_dw:
            with st.container(key="card_admin_dw"):
                render_section_header(
                    "Volume Baris Star Schema (olist_dw.db)",
                    "Perbandingan visual kapasitas 2 tabel fakta dan 5 tabel dimensi di Data Warehouse.",
                )
                dw_plot = dw_tables.sort_values("row_count", ascending=True)
                fig_dw = px.bar(
                    dw_plot,
                    x="row_count",
                    y="table_name",
                    orientation="h",
                    color="table_type",
                    color_discrete_map={"Tabel Fakta": "#2563EB", "Tabel Dimensi": "#93C5FD"},
                    text="row_count",
                    labels={"row_count": "Jumlah Baris", "table_name": "", "table_type": "Jenis Tabel"},
                )
                fig_dw.update_traces(
                    texttemplate="%{text:,.0f}",
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Jenis: %{fullData.name}<br>Jumlah baris: <b>%{x:,}</b><extra></extra>",
                )
                fig_dw.update_xaxes(range=[0, float(dw_plot["row_count"].max()) * 1.18])
                st.plotly_chart(style_fig(fig_dw, height=260, show_legend=True), width="stretch")

                with st.expander("Lihat tabel rincian skema & keterangan", expanded=False):
                    st.dataframe(
                        dw_tables.rename(
                            columns={
                                "table_name": "Nama Tabel",
                                "table_type": "Jenis",
                                "row_count": "Jumlah Baris",
                                "description": "Keterangan",
                            }
                        ),
                        width="stretch",
                        hide_index=True,
                    )

        with col_action:
            with st.container(key="card_admin_etl_run"):
                render_section_header(
                    "Eksekusi Ulang Pipeline ETL",
                    "Memuat ulang Star Schema dari CSV di folder data/ tanpa menghapus tabel strategi dan batch scoring.",
                )
                st.caption("Khusus peran Admin & Data Scientist.")
                if st.button("Jalankan Ulang Pipeline ETL", type="primary", width="stretch"):
                    with st.status("Menjalankan pipeline Extract -> Transform -> Load...", expanded=True) as status_box:
                        try:
                            res = run_etl_pipeline(trigger_source="streamlit_admin")
                            st.cache_data.clear()
                            status_box.update(
                                label=f"ETL Run #{res['run_id']} selesai dalam {res['duration_seconds']:.2f} detik.",
                                state="complete",
                            )
                            st.success("Data Warehouse berhasil diperbarui dan cache dashboard telah disegarkan.")
                            st.rerun()
                        except Exception as exc:
                            status_box.update(label="Pipeline ETL gagal dijalankan.", state="error")
                            st.error(f"Detail error: {exc}")

        with st.container(key="card_admin_etl_log"):
            render_section_header(
                "Riwayat Audit Eksekusi ETL (etl_audit_log)",
                "Mencatat waktu eksekusi, sumber pemicu, durasi, serta rekonsiliasi pesanan masuk vs bersih.",
            )
            st.dataframe(etl_hist, width="stretch", hide_index=True)
