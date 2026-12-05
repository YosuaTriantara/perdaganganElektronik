"""Halaman Admin & Data Scientist: Evaluasi Model ML Manual, Batch Scoring CSV, Star Schema & ETL."""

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
from config.roles import RoleConfig
from src.etl.run_etl import run_etl_pipeline
from src.models.segment_predictor import predict_batch_customers
from src.olap.workflow_store import (
    get_batch_scoring_runs,
    save_batch_scoring,
)

FEATURE_DISPLAY_LABELS = {
    "recency": "Recency",
    "frequency": "Frequency",
    "monetary": "Monetary",
    "avg_basket_size": "Basket Size",
    "avg_review_score": "Review Score",
    "avg_freight_ratio": "Freight Ratio",
    "avg_installments": "Installments",
}


def _build_sample_customers(feature_cols: list[str]) -> pd.DataFrame:
    base_rows = [
        {"customer_ref": "NEW-0001", "recency": 35, "frequency": 2, "monetary": 480.0, "avg_basket_size": 3.0, "avg_review_score": 4.6, "avg_freight_ratio": 0.12, "avg_installments": 4.0},
        {"customer_ref": "NEW-0002", "recency": 60, "frequency": 1, "monetary": 420.0, "avg_basket_size": 1.0, "avg_review_score": 4.9, "avg_freight_ratio": 0.10, "avg_installments": 5.0},
        {"customer_ref": "NEW-0003", "recency": 85, "frequency": 1, "monetary": 115.0, "avg_basket_size": 1.0, "avg_review_score": 5.0, "avg_freight_ratio": 0.22, "avg_installments": 2.0},
        {"customer_ref": "NEW-0004", "recency": 410, "frequency": 1, "monetary": 95.0, "avg_basket_size": 1.0, "avg_review_score": 4.7, "avg_freight_ratio": 0.25, "avg_installments": 1.0},
        {"customer_ref": "NEW-0005", "recency": 160, "frequency": 1, "monetary": 210.0, "avg_basket_size": 1.0, "avg_review_score": 1.5, "avg_freight_ratio": 0.19, "avg_installments": 3.0},
    ]
    keep_cols = ["customer_ref"] + feature_cols
    return pd.DataFrame(base_rows)[keep_cols]


def render_admin_etl_page(role: RoleConfig) -> None:
    dw_tables = load_dw_table_summary()
    etl_hist = load_etl_history(limit=15)
    batch_runs = get_batch_scoring_runs(limit=10)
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
        page_title="Admin, evaluasi & ETL",
        page_subtitle="Pusat kendali teknis Data Science & Data Engineering: evaluasi 3 algoritma manual (Scratch), batch scoring pelanggan baru, serta audit Data Warehouse & ETL.",
        order_count_label=f"{format_int(total_fact_orders)} Fakta Pesanan",
    )

    render_insight_card(
        kicker="Data Science & Data Warehouse Governance",
        title=f"Champion Model {artifact.model_display_name} terintegrasi ke Star Schema",
        summary=(
            f"Seluruh evaluasi model manual tanpa library ML (Full Silhouette {sil_val:.3f}; DBI {dbi_val:.3f}; "
            f"CHI {chi_val:,.1f}; Monetary Spread {m_spread:.2f}x), pemrosesan batch CSV pelanggan baru, serta "
            "pemeliharaan Star Schema SQLite dipusatkan pada peran Admin & Data Scientist dan dibaca langsung dari artefak notebook CRISP-DM."
        ),
    )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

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
        render_kpi_card("Riwayat Batch Scoring", str(len(batch_runs)), "Tersimpan di SQLite", "neutral")

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    tab_eval, tab_batch, tab_etl = st.tabs(
        [
            "Evaluasi Model Clustering (ML)",
            "Upload CSV & Batch Scoring",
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
                    )
                    fig_dbi.update_xaxes(range=[0, max(1.8, float(dbi_df["DBI (Test)"].max()) * 1.22)])
                    st.plotly_chart(style_fig(fig_dbi, height=250, show_legend=False), width="stretch")

                with st.expander("Lihat tabel rincian metrik validasi Tahap C (Train vs Test)", expanded=True):
                    show_cols = [c for c in bench_df.columns if c not in ("Algoritma", "Is Champion")]
                    st.dataframe(bench_df[show_cols], width="stretch", hide_index=True)

                if stage_a_rows:
                    with st.expander("Lihat hasil Tahap A: Seleksi Ruang Fitur (S1 - S5)", expanded=False):
                        st.dataframe(pd.DataFrame(stage_a_rows).drop(columns=["Kode"], errors="ignore"), width="stretch", hide_index=True)

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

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
                    hover_data={"total_revenue": ":,.0f", "late_rate_pct": ":.2f", "aov": ":.2f"},
                    labels={
                        "avg_delivery_days": "Avg Delivery Days",
                        "avg_review_score": "Avg Review Score",
                        "segment_persona": "Klaster",
                    },
                )
                st.plotly_chart(style_fig(fig_rel, height=340, show_legend=False), width="stretch")

    # ---------------- TAB 2: UPLOAD CSV & BATCH SCORING ----------------
    with tab_batch:
        sample_df = _build_sample_customers(artifact.feature_cols)
        with st.container(key="card_admin_upload"):
            render_section_header(
                "Unggah CSV Pelanggan Baru & Jalankan Batch Scoring",
                f"Kolom wajib Champion Model: {', '.join(artifact.feature_cols)}. Hasil otomatis tersedia untuk Manajer Pemasaran.",
            )
            dl_col, up_col = st.columns([1.0, 2.0])
            with dl_col:
                st.download_button(
                    "Unduh Template CSV Sampel (5 Baris)",
                    sample_df.to_csv(index=False).encode("utf-8"),
                    file_name="template_pelanggan_baru_olist.csv",
                    mime="text/csv",
                )
                use_sample = st.button("Jalankan Scoring dengan Data Sampel", type="secondary")

            with up_col:
                uploaded_csv = st.file_uploader(
                    "Upload file CSV pelanggan baru",
                    type=["csv"],
                    help="Kolom opsional: customer_ref atau customer_unique_id.",
                )

            input_df = None
            source_name = ""
            if uploaded_csv is not None:
                try:
                    input_df = pd.read_csv(uploaded_csv)
                    source_name = uploaded_csv.name
                except Exception as exc:
                    st.error(f"Gagal membaca file CSV: {exc}")
            elif use_sample:
                input_df = sample_df.copy()
                source_name = "template_pelanggan_baru_olist.csv (sampel)"

            if input_df is not None:
                st.caption(f"Pratinjau input ({len(input_df):,} baris) dari {source_name}:")
                st.dataframe(input_df.head(10), width="stretch", hide_index=True)

                run_score = (
                    st.button("Jalankan Prediksi & Simpan ke Database", type="primary")
                    if uploaded_csv is not None
                    else True
                )

                if run_score:
                    try:
                        scored = predict_batch_customers(input_df, artifact)
                        batch_id = save_batch_scoring(
                            source_filename=source_name,
                            scored_df=scored,
                            notes=f"Batch scoring menggunakan {artifact.model_display_name}",
                        )
                        st.success(
                            f"Batch #{batch_id} berhasil diproses ({len(scored):,} pelanggan) dan diteruskan ke halaman Manajer Pemasaran."
                        )

                        dist = scored["segment_persona"].value_counts().reset_index()
                        dist.columns = ["Segmen", "Jumlah"]
                        fig_dist = px.bar(
                            dist,
                            x="Segmen",
                            y="Jumlah",
                            color="Segmen",
                            color_discrete_map=SEGMENT_COLORS,
                        )
                        st.plotly_chart(style_fig(fig_dist, height=260, show_legend=False), width="stretch")
                        st.dataframe(scored, width="stretch", hide_index=True)
                        st.download_button(
                            "Unduh Hasil Batch Scoring (CSV)",
                            scored.to_csv(index=False).encode("utf-8"),
                            file_name=f"olist_batch_scoring_{batch_id}.csv",
                            mime="text/csv",
                        )
                    except ValueError as val_err:
                        st.error(str(val_err))
                    except Exception as exc:
                        st.error(f"Terjadi kesalahan saat menjalankan prediksi batch: {exc}")

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        with st.container(key="card_admin_batch_hist"):
            render_section_header("Riwayat Batch Scoring Pelanggan Baru")
            latest_runs = get_batch_scoring_runs(limit=10)
            if latest_runs.empty:
                render_empty_state("Belum Ada Riwayat Scoring", "Unggah file CSV atau gunakan tombol data sampel di atas.")
            else:
                st.dataframe(latest_runs, width="stretch", hide_index=True)

    # ---------------- TAB 3: MONITORING STAR SCHEMA & ETL ----------------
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
                fig_dw.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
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

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        with st.container(key="card_admin_etl_log"):
            render_section_header(
                "Riwayat Audit Eksekusi ETL (etl_audit_log)",
                "Mencatat waktu eksekusi, sumber pemicu, durasi, serta rekonsiliasi pesanan masuk vs bersih.",
            )
            st.dataframe(etl_hist, width="stretch", hide_index=True)
