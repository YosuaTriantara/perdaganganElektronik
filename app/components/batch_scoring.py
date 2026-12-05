"""Komponen UI reusable untuk upload CSV dan Batch Scoring pelanggan baru."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from components.theme import (
    SEGMENT_COLORS,
    business_segment_name,
    style_fig,
)
from components.ui import render_section_header
from src.models.segment_predictor import (
    SegmentPredictorArtifact,
    predict_batch_customers,
)
from src.olap.workflow_store import save_batch_scoring


def build_sample_customers(feature_cols: list[str]) -> pd.DataFrame:
    """Menghasilkan 5 baris sampel pelanggan baru sesuai daftar fitur aktif Champion Model."""
    base_rows = [
        {
            "customer_ref": "NEW-0001",
            "recency": 35,
            "frequency": 2,
            "monetary": 480.0,
            "avg_basket_size": 3.0,
            "avg_review_score": 4.6,
            "avg_freight_ratio": 0.12,
            "avg_installments": 4.0,
        },
        {
            "customer_ref": "NEW-0002",
            "recency": 60,
            "frequency": 1,
            "monetary": 420.0,
            "avg_basket_size": 1.0,
            "avg_review_score": 4.9,
            "avg_freight_ratio": 0.10,
            "avg_installments": 5.0,
        },
        {
            "customer_ref": "NEW-0003",
            "recency": 85,
            "frequency": 1,
            "monetary": 115.0,
            "avg_basket_size": 1.0,
            "avg_review_score": 5.0,
            "avg_freight_ratio": 0.22,
            "avg_installments": 2.0,
        },
        {
            "customer_ref": "NEW-0004",
            "recency": 410,
            "frequency": 1,
            "monetary": 95.0,
            "avg_basket_size": 1.0,
            "avg_review_score": 4.7,
            "avg_freight_ratio": 0.25,
            "avg_installments": 1.0,
        },
        {
            "customer_ref": "NEW-0005",
            "recency": 160,
            "frequency": 1,
            "monetary": 210.0,
            "avg_basket_size": 1.0,
            "avg_review_score": 1.5,
            "avg_freight_ratio": 0.19,
            "avg_installments": 3.0,
        },
    ]
    keep_cols = ["customer_ref"] + [c for c in feature_cols if c in base_rows[0]]
    return pd.DataFrame(base_rows)[keep_cols]


def render_batch_scoring_panel(
    artifact: SegmentPredictorArtifact,
    key_prefix: str,
    actor_label: str = "Pengguna",
    use_business_labels: bool = False,
) -> bool:
    """Merender kartu upload CSV, template sampel, dan eksekusi Batch Scoring Champion Model.

    Mengembalikan True jika ada batch baru yang baru saja disimpan ke SQLite pada render ini.
    """
    sample_df = build_sample_customers(artifact.feature_cols)
    saved_new_batch = False

    with st.container(key=f"card_{key_prefix}_upload"):
        render_section_header(
            "Unggah CSV Pelanggan Baru & Jalankan Batch Scoring",
            f"Kolom wajib Champion Model: {', '.join(artifact.feature_cols)}. Hasil otomatis tersimpan ke database.",
        )

        dl_col, up_col = st.columns([1.0, 2.0], gap="medium")
        with dl_col:
            st.download_button(
                "Unduh Template CSV Sampel (5 Baris)",
                sample_df.to_csv(index=False).encode("utf-8"),
                file_name="template_pelanggan_baru_olist.csv",
                mime="text/csv",
                key=f"{key_prefix}_dl_template",
                width="stretch",
            )
            use_sample = st.button(
                "Jalankan Scoring dengan Data Sampel",
                type="secondary",
                key=f"{key_prefix}_use_sample",
                width="stretch",
            )

        with up_col:
            uploaded_csv = st.file_uploader(
                "Upload file CSV pelanggan baru",
                type=["csv"],
                help="Kolom opsional: customer_ref atau customer_unique_id.",
                key=f"{key_prefix}_uploader",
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
                st.button(
                    "Jalankan Prediksi & Simpan ke Database",
                    type="primary",
                    key=f"{key_prefix}_run_btn",
                )
                if uploaded_csv is not None
                else True
            )

            if run_score:
                try:
                    with st.spinner("Memproses pengelompokan pelanggan baru..."):
                        scored = predict_batch_customers(input_df, artifact)
                        batch_id = save_batch_scoring(
                            source_filename=source_name,
                            scored_df=scored,
                            notes=f"Batch scoring oleh {actor_label} menggunakan {artifact.model_display_name}",
                        )
                    saved_new_batch = True
                    st.success(
                        f"Batch #{batch_id} berhasil diproses ({len(scored):,} pelanggan) dan disimpan ke database."
                    )

                    plot_df = scored.copy()
                    if use_business_labels:
                        plot_df["Kelompok"] = plot_df["segment_persona"].map(business_segment_name)
                        color_map = {business_segment_name(k): v for k, v in SEGMENT_COLORS.items()}
                    else:
                        plot_df["Kelompok"] = plot_df["segment_persona"]
                        color_map = SEGMENT_COLORS

                    dist = plot_df["Kelompok"].value_counts().reset_index()
                    dist.columns = ["Kelompok", "Jumlah Pelanggan"]
                    fig_dist = px.bar(
                        dist,
                        x="Kelompok",
                        y="Jumlah Pelanggan",
                        color="Kelompok",
                        color_discrete_map=color_map,
                    )
                    fig_dist.update_traces(
                        hovertemplate="<b>%{x}</b><br>Jumlah pelanggan: <b>%{y:,}</b><extra></extra>"
                    )
                    st.plotly_chart(style_fig(fig_dist, height=250, show_legend=False), width="stretch")
                    st.dataframe(scored, width="stretch", hide_index=True)
                    st.download_button(
                        "Unduh Hasil Batch Scoring (CSV)",
                        scored.to_csv(index=False).encode("utf-8"),
                        file_name=f"olist_batch_scoring_{batch_id}.csv",
                        mime="text/csv",
                        key=f"{key_prefix}_dl_result_{batch_id}",
                    )
                except ValueError as val_err:
                    st.error(str(val_err))
                except Exception as exc:
                    st.error(f"Terjadi kesalahan saat menjalankan prediksi batch: {exc}")

    return saved_new_batch
