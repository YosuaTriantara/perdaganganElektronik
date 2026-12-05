"""Halaman Segmentasi & Prediksi Pelanggan (Terpisah antara Peran Strategis Eksekutif dan Taktis Pemasaran)."""

from __future__ import annotations

import html
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st

from components.batch_scoring import render_batch_scoring_panel
from components.data_loader import (
    load_customers_by_segment,
    load_executive_kpis,
    load_predictor_artifact,
    load_segment_matrix,
    load_slice_by_segment,
)
from components.theme import (
    BORDER_COLOR,
    INK_MUTED,
    INK_PRIMARY,
    PRIMARY_BLUE,
    PRIMARY_BLUE_MID,
    PRIMARY_BLUE_SOFT,
    SEGMENT_COLORS,
    STATUS_RED,
    business_segment_name,
    format_brl,
    format_compact_brl,
    format_int,
    style_fig,
)
from components.ui import (
    render_empty_state,
    render_insight_card,
    render_kpi_card,
    render_role_header,
    render_section_header,
    status_pill_html,
)
from config.roles import PAGE_TITLES, RoleConfig
from src.models.segment_predictor import INPUT_CONSTRAINTS, predict_single_customer
from src.olap.workflow_store import (
    create_strategy_proposal,
    get_batch_scoring_runs,
    get_latest_batch_scoring_results,
    list_marketing_strategies,
    review_strategy_by_executive,
    update_strategy_execution,
)

FEATURE_BUSINESS_LABELS: Dict[str, str] = {
    "recency": "Jeda Belanja",
    "frequency": "Frekuensi Belanja",
    "monetary": "Total Belanja",
    "avg_basket_size": "Barang/Pesanan",
    "avg_review_score": "Skor Kepuasan",
    "avg_freight_ratio": "Rasio Ongkir",
    "avg_installments": "Cicilan",
}


def _build_segment_lookup(seg_df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Indeks cepat metrik tiap klaster untuk menyisipkan bukti klaster pada kartu persetujuan."""
    lookup: Dict[str, Dict[str, Any]] = {}
    for _, row in seg_df.iterrows():
        lookup[str(row["segment_persona"])] = row.to_dict()
    return lookup


def _render_top_kpis(
    role: RoleConfig,
    kpis: Dict[str, float],
    seg_df: pd.DataFrame,
    strategies_df: pd.DataFrame,
) -> None:
    """Baris KPI terpenting di kiri atas (Prinsip 2 & 5 Pertemuan 14)."""
    top_rev = seg_df.sort_values("total_revenue", ascending=False).iloc[0]
    top_aov = seg_df.sort_values("aov", ascending=False).iloc[0]
    dissat_rows = seg_df[seg_df["segment_persona"].str.contains("Dissatisfied", na=False)]
    dissat = dissat_rows.iloc[0] if not dissat_rows.empty else seg_df.sort_values("avg_review_score").iloc[0]

    platform_aov = float(kpis.get("aov", 1.0)) or 1.0
    platform_late = float(kpis.get("late_delivery_rate_pct", 0.0))
    aov_ratio = float(top_aov["aov"]) / platform_aov
    pending_count = (
        int((strategies_df["status"] == "Menunggu Persetujuan").sum())
        if not strategies_df.empty
        else 0
    )

    c1, c2, c3, c4 = st.columns(4, gap="small")
    if role.key == "executive":
        with c1:
            render_kpi_card(
                "Kontributor omzet utama",
                business_segment_name(str(top_rev["segment_persona"])),
                f"{float(top_rev['revenue_share_pct']):.1f}% omzet",
                "positive",
                f"dari {float(top_rev['customer_share_pct']):.1f}% populasi",
            )
        with c2:
            render_kpi_card(
                "AOV klaster tertinggi",
                format_brl(float(top_aov["aov"])),
                f"{aov_ratio:.2f}x rata-rata",
                "info",
                business_segment_name(str(top_aov["segment_persona"])),
            )
        with c3:
            render_kpi_card(
                "Omzet klaster kurang puas",
                format_compact_brl(float(dissat["total_revenue"])),
                f"telat {float(dissat['late_rate_pct']):.1f}%",
                "negative",
                f"vs rata-rata {platform_late:.1f}%",
            )
        with c4:
            render_kpi_card(
                "Pengajuan menunggu keputusan",
                str(pending_count),
                "Perlu ditinjau" if pending_count > 0 else "Semua sudah ditinjau",
                "warning" if pending_count > 0 else "positive",
                f"{len(strategies_df)} total program",
            )
    else:
        with c1:
            render_kpi_card(
                "Pelanggan terklaster",
                format_int(kpis["total_customers"]),
                f"{len(seg_df)} klaster aktif",
                "info",
                "Champion Model",
            )
        with c2:
            render_kpi_card(
                "Kontributor omzet utama",
                business_segment_name(str(top_rev["segment_persona"])),
                f"{float(top_rev['revenue_share_pct']):.1f}% omzet",
                "positive",
                f"{format_int(top_rev['total_customers'])} pelanggan",
            )
        with c3:
            render_kpi_card(
                "AOV klaster tertinggi",
                format_brl(float(top_aov["aov"])),
                f"{aov_ratio:.2f}x rata-rata",
                "info",
                business_segment_name(str(top_aov["segment_persona"])),
            )
        with c4:
            render_kpi_card(
                "Populasi kurang puas",
                format_int(dissat["total_customers"]),
                f"telat {float(dissat['late_rate_pct']):.1f}%",
                "negative",
                f"vs rata-rata {platform_late:.1f}%",
            )


def _render_executive_cluster_overview(seg_df: pd.DataFrame, kpis: Dict[str, float]) -> None:
    """Ringkasan 5 klaster dalam 1 pandangan ringkas khusus Eksekutif (tanpa duplikasi grafik Ringkasan Kinerja)."""
    plot_df = seg_df.copy()
    plot_df["Kelompok"] = plot_df["segment_persona"].map(business_segment_name)
    biz_color_map = {business_segment_name(k): v for k, v in SEGMENT_COLORS.items()}

    platform_aov = float(kpis.get("aov", 0.0))
    platform_review = float(kpis.get("avg_review_score", 0.0))

    col_chart, col_table = st.columns([1.0, 1.35], gap="medium")
    with col_chart:
        with st.container(key="card_exec_seg_map"):
            render_section_header(
                "Peta Nilai Belanja vs Kepuasan 5 Klaster",
                "Garis putus-putus menunjukkan rata-rata platform. Ukuran lingkaran menunjukkan jumlah pelanggan.",
            )
            fig_sc = px.scatter(
                plot_df,
                x="aov",
                y="avg_review_score",
                size="total_customers",
                color="Kelompok",
                color_discrete_map=biz_color_map,
                custom_data=["segment_persona", "total_customers", "revenue_share_pct", "late_rate_pct"],
                labels={
                    "aov": "Rata-Rata Belanja / AOV (R$)",
                    "avg_review_score": "Skor Kepuasan (1-5)",
                    "Kelompok": "Klaster",
                },
            )
            fig_sc.update_traces(
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "<span style='color:#6B7280'>%{customdata[0]}</span><br>"
                    "Rata-rata belanja (AOV): <b>R$ %{x:,.2f}</b><br>"
                    "Skor kepuasan: <b>%{y:.2f} / 5.00</b><br>"
                    "Jumlah pelanggan: %{customdata[1]:,}<br>"
                    "Porsi omzet: %{customdata[2]:.1f}%<br>"
                    "Tingkat keterlambatan: %{customdata[3]:.1f}%<extra></extra>"
                )
            )
            fig_sc.add_vline(
                x=platform_aov,
                line_dash="dot",
                line_color="#9CA3AF",
                annotation_text=f"Rata-rata AOV (R$ {platform_aov:.0f})",
                annotation_position="top right",
                annotation_font_size=10,
                annotation_font_color=INK_MUTED,
            )
            fig_sc.add_hline(
                y=platform_review,
                line_dash="dot",
                line_color="#9CA3AF",
                annotation_text=f"Rata-rata Kepuasan ({platform_review:.2f})",
                annotation_position="bottom right",
                annotation_font_size=10,
                annotation_font_color=INK_MUTED,
            )
            st.plotly_chart(style_fig(fig_sc, height=300, show_legend=False), width="stretch")

    with col_table:
        with st.container(key="card_exec_seg_summary"):
            render_section_header(
                "Ringkasan Kebijakan 5 Klaster Pelanggan",
                "Gunakan angka pembanding ini untuk menilai kelayakan diskon dan syarat minimum belanja pada pengajuan di bawah.",
            )
            compact_df = plot_df[
                [
                    "Kelompok",
                    "revenue_share_pct",
                    "aov",
                    "avg_review_score",
                    "late_rate_pct",
                    "strategic_objective",
                ]
            ].rename(
                columns={
                    "Kelompok": "Klaster Pelanggan",
                    "revenue_share_pct": "Omzet (%)",
                    "aov": "AOV (R$)",
                    "avg_review_score": "Kepuasan",
                    "late_rate_pct": "Telat (%)",
                    "strategic_objective": "Arah Kebijakan",
                }
            )
            st.dataframe(compact_df, width="stretch", hide_index=True, height=265)


def _render_marketing_cluster_insights(seg_df: pd.DataFrame, kpis: Dict[str, float]) -> None:
    """Analisis mendalam 5 klaster pelanggan untuk Manajer Pemasaran & Admin (Data -> Wawasan)."""
    artifact = load_predictor_artifact()
    plot_df = seg_df.copy()
    plot_df["Kelompok"] = plot_df["segment_persona"].map(business_segment_name)
    biz_color_map = {business_segment_name(k): v for k, v in SEGMENT_COLORS.items()}

    platform_aov = float(kpis.get("aov", 1.0)) or 1.0
    platform_review = float(kpis.get("avg_review_score", 0.0))
    platform_late = float(kpis.get("late_delivery_rate_pct", 0.0))

    # Baris 1: Kontribusi Populasi vs Omzet + Karakteristik Pembeda Hasil Model (Centroid)
    r1_left, r1_right = st.columns([1.0, 1.15], gap="medium")
    with r1_left:
        with st.container(key="card_seg_share_compare"):
            render_section_header(
                "Porsi Populasi vs Porsi Omzet per Klaster",
                "Membandingkan seberapa besar kontribusi pendapatan tiap klaster dibanding jumlah pelanggannya.",
            )
            share_long = plot_df.melt(
                id_vars="Kelompok",
                value_vars=["customer_share_pct", "revenue_share_pct"],
                var_name="Ukuran",
                value_name="Persentase",
            )
            share_long["Ukuran"] = share_long["Ukuran"].map(
                {
                    "customer_share_pct": "Porsi Pelanggan (%)",
                    "revenue_share_pct": "Porsi Omzet (%)",
                }
            )
            fig_share = px.bar(
                share_long,
                y="Kelompok",
                x="Persentase",
                color="Ukuran",
                barmode="group",
                orientation="h",
                color_discrete_map={
                    "Porsi Pelanggan (%)": PRIMARY_BLUE_MID,
                    "Porsi Omzet (%)": PRIMARY_BLUE,
                },
                labels={"Kelompok": "", "Persentase": "Persentase (%)"},
            )
            fig_share.update_yaxes(
                categoryorder="array",
                categoryarray=list(reversed(plot_df["Kelompok"].tolist())),
            )
            fig_share.update_traces(
                hovertemplate="<b>%{y}</b><br>%{fullData.name}: <b>%{x:.1f}%</b><extra></extra>"
            )
            st.plotly_chart(style_fig(fig_share, height=320, show_legend=True), width="stretch")

    with r1_right:
        with st.container(key="card_seg_centroid_profile"):
            render_section_header(
                "Karakteristik Pembeda 5 Klaster Hasil Model",
                f"Posisi tiap klaster terhadap rata-rata platform (garis 0) pada {len(artifact.feature_cols)} fitur utama Champion Model.",
            )
            prof_long = artifact.segment_profiles.melt(
                id_vars="segment_persona",
                var_name="Fitur",
                value_name="Skor Relatif",
            )
            prof_long["Klaster"] = prof_long["segment_persona"].map(business_segment_name)
            prof_long["Fitur"] = prof_long["Fitur"].map(lambda c: FEATURE_BUSINESS_LABELS.get(c, c))
            fig_centroid = px.line(
                prof_long,
                x="Fitur",
                y="Skor Relatif",
                color="Klaster",
                markers=True,
                color_discrete_map=biz_color_map,
                labels={
                    "Fitur": "",
                    "Skor Relatif": "Di atas (+) / di bawah (-) rata-rata",
                    "Klaster": "Klaster",
                },
            )
            fig_centroid.add_hline(
                y=0.0,
                line_dash="dot",
                line_color="#9CA3AF",
                annotation_text="Rata-rata platform (0)",
                annotation_position="bottom right",
                annotation_font_size=10,
                annotation_font_color=INK_MUTED,
            )
            fig_centroid.update_traces(
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "Fitur: %{x}<br>"
                    "Posisi vs rata-rata platform: <b>%{y:+.2f}</b><extra></extra>"
                )
            )
            st.plotly_chart(style_fig(fig_centroid, height=320, show_legend=True), width="stretch")

    # Baris 2: Diagnosis Operasional (Keterlambatan vs Kepuasan) + Bedah 1 Klaster (Slice Produk)
    r2_left, r2_right = st.columns([1.0, 1.15], gap="medium")
    with r2_left:
        with st.container(key="card_seg_ops_diagnosis"):
            render_section_header(
                "Diagnosis Operasional: Keterlambatan vs Kepuasan",
                "Menjelaskan akar masalah klaster Kurang Puas dibanding rata-rata keterlambatan dan kepuasan platform.",
            )
            fig_ops = px.scatter(
                plot_df,
                x="late_rate_pct",
                y="avg_review_score",
                size="total_customers",
                color="Kelompok",
                color_discrete_map=biz_color_map,
                custom_data=["total_customers", "avg_delivery_days", "aov"],
                labels={
                    "late_rate_pct": "Tingkat Keterlambatan (%)",
                    "avg_review_score": "Skor Kepuasan (1-5)",
                    "Kelompok": "Klaster",
                },
            )
            fig_ops.update_traces(
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "Tingkat keterlambatan: <b>%{x:.1f}%</b><br>"
                    "Skor kepuasan: <b>%{y:.2f} / 5.00</b><br>"
                    "Jumlah pelanggan: %{customdata[0]:,}<br>"
                    "Rata-rata lama kirim: %{customdata[1]:.1f} hari<br>"
                    "Rata-rata belanja (AOV): R$ %{customdata[2]:,.2f}<extra></extra>"
                )
            )
            fig_ops.add_vline(
                x=platform_late,
                line_dash="dot",
                line_color="#9CA3AF",
                annotation_text=f"Rata-rata telat ({platform_late:.1f}%)",
                annotation_position="top right",
                annotation_font_size=10,
                annotation_font_color=INK_MUTED,
            )
            fig_ops.add_hline(
                y=platform_review,
                line_dash="dot",
                line_color="#9CA3AF",
                annotation_text=f"Rata-rata kepuasan ({platform_review:.2f})",
                annotation_position="bottom right",
                annotation_font_size=10,
                annotation_font_color=INK_MUTED,
            )
            st.plotly_chart(style_fig(fig_ops, height=360, show_legend=False), width="stretch")

    with r2_right:
        with st.container(key="card_seg_inspector"):
            render_section_header(
                "Bedah Mendalam 1 Klaster & Produk Favorit",
                "Pilih klaster untuk melihat perbandingan metrik terhadap rata-rata platform dan kategori produk terlarisnya.",
            )
            seg_options = seg_df["segment_persona"].tolist()
            selected_seg = st.selectbox(
                "Pilih klaster untuk dibedah",
                options=seg_options,
                format_func=business_segment_name,
                key="seg_inspector_choice",
            )
            sel_row = seg_df.loc[seg_df["segment_persona"] == selected_seg].iloc[0]
            sel_color = SEGMENT_COLORS.get(selected_seg, PRIMARY_BLUE)
            sel_biz = business_segment_name(selected_seg)
            sel_aov_ratio = float(sel_row["aov"]) / platform_aov
            sel_late_diff = float(sel_row["late_rate_pct"]) - platform_late

            st.html(
                f"<div style='padding:10px 12px;border:1px solid {BORDER_COLOR};border-radius:11px;background:#FAFBFD;margin-bottom:10px;'>"
                f"<div style='display:flex;justify-content:space-between;align-items:baseline;gap:8px;flex-wrap:wrap;'>"
                f"<span style='font-size:1.0rem;font-weight:800;color:{sel_color};'>{html.escape(sel_biz)}</span>"
                f"<span style='font-size:0.75rem;color:{INK_MUTED};'>{html.escape(selected_seg)}</span>"
                f"</div>"
                f"<div style='display:flex;flex-wrap:wrap;gap:14px;font-size:0.8rem;color:{INK_PRIMARY};margin-top:6px;'>"
                f"<span><b>Pelanggan:</b> {format_int(sel_row['total_customers'])} ({float(sel_row['customer_share_pct']):.1f}%)</span>"
                f"<span><b>AOV:</b> {format_brl(float(sel_row['aov']))} ({sel_aov_ratio:.2f}x rata-rata)</span>"
                f"<span><b>Telat:</b> {float(sel_row['late_rate_pct']):.1f}% ({sel_late_diff:+.1f} poin)</span>"
                f"<span><b>Kirim:</b> {float(sel_row['avg_delivery_days']):.1f} hari</span>"
                f"</div>"
                f"<div style='font-size:0.82rem;color:#374151;margin-top:8px;line-height:1.45;'>"
                f"<b>Fokus strategi:</b> {html.escape(str(sel_row['strategic_objective']))}<br/>"
                f"<b>Rekomendasi pendekatan:</b> {html.escape(str(sel_row['recommended_action']))}"
                f"</div>"
                f"</div>"
            )

            top_cats = load_slice_by_segment(selected_seg, top_n=5)
            if top_cats.empty:
                render_empty_state(
                    "Kategori Produk Belum Tersedia",
                    "Belum ada data transaksi item untuk klaster yang dipilih.",
                )
            else:
                fig_cat = px.bar(
                    top_cats.sort_values("total_revenue", ascending=True),
                    x="total_revenue",
                    y="category",
                    orientation="h",
                    custom_data=["total_orders", "avg_item_price"],
                    labels={"total_revenue": "Pendapatan Kategori (R$)", "category": ""},
                )
                fig_cat.update_traces(
                    marker_color=sel_color,
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Total pendapatan: <b>R$ %{x:,.2f}</b><br>"
                        "Jumlah pesanan: %{customdata[0]:,}<br>"
                        "Rata-rata harga barang: R$ %{customdata[1]:,.2f}<extra></extra>"
                    ),
                )
                st.plotly_chart(style_fig(fig_cat, height=205, show_legend=False, margin_top=6), width="stretch")

    # Baris 3: Matriks Lengkap 5 Klaster
    with st.container(key="card_seg_table"):
        render_section_header(
            "Matriks Lengkap Karakteristik & Arah Pendekatan 5 Klaster",
            "Gunakan profil ini sebagai dasar penentuan besaran diskon, syarat minimum belanja, dan prioritas kampanye.",
        )
        display_df = plot_df[
            [
                "Kelompok",
                "total_customers",
                "customer_share_pct",
                "total_revenue",
                "revenue_share_pct",
                "aov",
                "avg_delivery_days",
                "late_rate_pct",
                "avg_review_score",
                "strategic_objective",
                "recommended_action",
            ]
        ].rename(
            columns={
                "Kelompok": "Klaster Pelanggan",
                "total_customers": "Jumlah Pelanggan",
                "customer_share_pct": "Porsi Pelanggan (%)",
                "total_revenue": "Total Pendapatan (R$)",
                "revenue_share_pct": "Porsi Omzet (%)",
                "aov": "AOV (R$)",
                "avg_delivery_days": "Durasi Kirim (Hari)",
                "late_rate_pct": "Telat (%)",
                "avg_review_score": "Kepuasan (1-5)",
                "strategic_objective": "Fokus Strategi",
                "recommended_action": "Rekomendasi Pendekatan",
            }
        )
        st.dataframe(display_df, width="stretch", hide_index=True)


def _render_strategy_workflow(
    role: RoleConfig,
    seg_df: pd.DataFrame,
    kpis: Dict[str, float],
    show_status_summary: bool = True,
) -> None:
    """Alur tindak lanjut: pengajuan, persetujuan berbasis bukti klaster, dan ekspor target kampanye."""
    strategies_df = list_marketing_strategies()
    seg_list = seg_df["segment_persona"].tolist()
    seg_lookup = _build_segment_lookup(seg_df)
    platform_aov = float(kpis.get("aov", 1.0)) or 1.0

    if show_status_summary:
        s_counts = strategies_df["status"].value_counts() if not strategies_df.empty else pd.Series(dtype=int)
        c1, c2, c3, c4 = st.columns(4, gap="small")
        with c1:
            render_kpi_card("Menunggu Persetujuan", str(int(s_counts.get("Menunggu Persetujuan", 0))), "Perlu ditinjau Eksekutif", "warning")
        with c2:
            render_kpi_card("Disetujui", str(int(s_counts.get("Disetujui", 0))), "Siap dijalankan", "info")
        with c3:
            render_kpi_card("Sedang Berjalan", str(int(s_counts.get("Sedang Berjalan", 0))), "Kampanye aktif", "warning")
        with c4:
            render_kpi_card("Selesai", str(int(s_counts.get("Selesai", 0))), "Kampanye tuntas", "positive")

    # Form Pengajuan Strategi (khusus Manajer Pemasaran & Admin)
    if role.can_propose_strategy:
        with st.container(key="card_propose_wrapper"):
            with st.expander("Ajukan Strategi Pemasaran Baru ke Eksekutif", expanded=False):
                with st.form("propose_strategy_form", clear_on_submit=True):
                    p1, p2 = st.columns([1.2, 1.0])
                    prop_seg = p1.selectbox(
                        "Target Klaster Pelanggan",
                        seg_list,
                        format_func=business_segment_name,
                    )
                    prop_title = p2.text_input("Nama Program / Kampanye", placeholder="Contoh: Voucher Pembelian Kedua")
                    prop_obj = st.text_input("Tujuan Program", placeholder="Contoh: Mendorong pembeli partai besar agar kembali bertransaksi")
                    prop_plan = st.text_area(
                        "Rencana Pelaksanaan",
                        placeholder="Jelaskan mekanisme promo, produk prioritas, dan saluran pengiriman pesan.",
                    )
                    d1, d2 = st.columns(2)
                    prop_disc = d1.number_input("Usulan Diskon (%)", min_value=0.0, max_value=70.0, value=10.0, step=1.0)
                    prop_min = d2.number_input("Syarat Minimum Belanja (R$)", min_value=0.0, max_value=2000.0, value=150.0, step=10.0)

                    if st.form_submit_button("Kirim Pengajuan ke Eksekutif", type="primary"):
                        if not prop_title.strip() or not prop_obj.strip() or not prop_plan.strip():
                            st.error("Lengkapi nama program, tujuan, dan rencana pelaksanaan terlebih dahulu.")
                        else:
                            new_id = create_strategy_proposal(
                                segment_persona=prop_seg,
                                title=prop_title,
                                objective=prop_obj,
                                action_plan=prop_plan,
                                discount_pct=prop_disc,
                                min_spend_brl=prop_min,
                                proposed_by=role.label,
                            )
                            st.success(f"Pengajuan #{new_id} berhasil dikirim untuk ditinjau Eksekutif.")
                            st.rerun()

    status_options = ["Semua Status", "Menunggu Persetujuan", "Disetujui", "Perlu Revisi", "Sedang Berjalan", "Selesai"]
    default_status_idx = 1 if role.key == "executive" else 0
    sel_status = st.selectbox("Tampilkan Status Pengajuan", status_options, index=default_status_idx)

    filtered = strategies_df if sel_status == "Semua Status" else strategies_df[strategies_df["status"] == sel_status]
    if filtered.empty:
        render_empty_state("Tidak Ada Pengajuan pada Status Ini", "Ubah filter status di atas untuk melihat daftar program lainnya.")
    else:
        for _, row in filtered.iterrows():
            sid = int(row["strategy_id"])
            seg_persona = str(row["segment_persona"])
            seg_color = SEGMENT_COLORS.get(seg_persona, PRIMARY_BLUE)
            biz_seg = business_segment_name(seg_persona)
            seg_info = seg_lookup.get(seg_persona)

            evidence_html = ""
            if seg_info:
                seg_aov = float(seg_info["aov"])
                aov_ratio = seg_aov / platform_aov
                late_val = float(seg_info["late_rate_pct"])
                late_style = f"color:{STATUS_RED};font-weight:700;" if late_val >= 15.0 else ""
                evidence_html = (
                    f"<div style='padding:7px 10px;border-radius:9px;background:{PRIMARY_BLUE_SOFT};"
                    f"font-size:0.79rem;color:#1E3A8A;margin-bottom:8px;display:flex;flex-wrap:wrap;gap:12px;'>"
                    f"<span><b>Konteks klaster:</b> {format_int(seg_info['total_customers'])} pelanggan ({float(seg_info['customer_share_pct']):.1f}%)</span>"
                    f"<span><b>Omzet:</b> {float(seg_info['revenue_share_pct']):.1f}%</span>"
                    f"<span><b>AOV:</b> {format_brl(seg_aov)} ({aov_ratio:.2f}x rata-rata)</span>"
                    f"<span><b>Kepuasan:</b> {float(seg_info['avg_review_score']):.2f}/5</span>"
                    f"<span style='{late_style}'><b>Telat:</b> {late_val:.1f}%</span>"
                    f"</div>"
                )

            with st.container(key=f"card_strat_item_{sid}"):
                st.html(
                    f"<div style='display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap;margin-bottom:8px;'>"
                    f"<div>"
                    f"<div style='font-size:0.78rem;font-weight:700;color:{seg_color};'>{html.escape(biz_seg)}</div>"
                    f"<div style='font-size:1.05rem;font-weight:700;color:{INK_PRIMARY};margin-top:2px;'>#{sid} | {html.escape(str(row['title']))}</div>"
                    f"</div>"
                    f"<div>{status_pill_html(str(row['status']))}</div>"
                    f"</div>"
                    f"{evidence_html}"
                    f"<div style='font-size:0.89rem;color:#374151;margin-bottom:8px;line-height:1.5;'>"
                    f"<b>Tujuan:</b> {html.escape(str(row['objective']))}<br/>"
                    f"<b>Rencana Pelaksanaan:</b> {html.escape(str(row['action_plan']))}"
                    f"</div>"
                    f"<div style='display:flex;flex-wrap:wrap;gap:16px;font-size:0.82rem;color:{INK_MUTED};margin-bottom:8px;'>"
                    f"<span><b>Diskon:</b> {float(row['discount_pct']):.1f}%</span>"
                    f"<span><b>Min. Belanja:</b> R$ {float(row['min_spend_brl']):,.2f}</span>"
                    f"<span><b>Diajukan oleh:</b> {html.escape(str(row['proposed_by']))}</span>"
                    f"<span><b>Diperbarui:</b> {html.escape(str(row['updated_at']))} UTC</span>"
                    f"</div>"
                )

                if row["executive_notes"]:
                    st.info(f"Catatan Eksekutif: {row['executive_notes']}")
                if row["execution_notes"]:
                    st.success(f"Progres Tim Pemasaran: {row['execution_notes']}")

                if role.can_approve_strategy and row["status"] in ("Menunggu Persetujuan", "Perlu Revisi", "Disetujui"):
                    with st.expander(f"Tinjau, Sesuaikan Diskon, atau Setujui (#{sid})", expanded=row["status"] == "Menunggu Persetujuan"):
                        with st.form(f"exec_review_{sid}"):
                            ec1, ec2, ec3 = st.columns([1.0, 1.0, 1.2])
                            adj_disc = ec1.number_input(
                                "Sesuaikan Diskon (%)",
                                min_value=0.0,
                                max_value=70.0,
                                value=float(row["discount_pct"]),
                                step=1.0,
                                key=f"disc_{sid}",
                            )
                            adj_min = ec2.number_input(
                                "Sesuaikan Min. Belanja (R$)",
                                min_value=0.0,
                                max_value=2000.0,
                                value=float(row["min_spend_brl"]),
                                step=10.0,
                                key=f"min_{sid}",
                            )
                            decision = ec3.selectbox(
                                "Keputusan",
                                ["Disetujui", "Perlu Revisi"],
                                index=0,
                                key=f"dec_{sid}",
                            )
                            exec_note = st.text_input(
                                "Catatan untuk Manajer Pemasaran",
                                value=str(row["executive_notes"]),
                                placeholder="Contoh: Diskon disesuaikan menjadi 10% agar margin tetap terjaga.",
                                key=f"enote_{sid}",
                            )
                            if st.form_submit_button("Simpan Keputusan", type="primary"):
                                review_strategy_by_executive(
                                    strategy_id=sid,
                                    new_status=decision,
                                    discount_pct=adj_disc,
                                    min_spend_brl=adj_min,
                                    executive_notes=exec_note or f"Keputusan ditetapkan: {decision}.",
                                )
                                st.success(f"Keputusan untuk program #{sid} berhasil disimpan ({decision}).")
                                st.rerun()

                if role.can_execute_strategy and row["status"] in ("Disetujui", "Sedang Berjalan", "Selesai"):
                    with st.expander(f"Perbarui Progres Pelaksanaan (#{sid})", expanded=False):
                        with st.form(f"mkt_exec_{sid}"):
                            next_status = st.selectbox(
                                "Status Pelaksanaan",
                                ["Disetujui", "Sedang Berjalan", "Selesai"],
                                index=["Disetujui", "Sedang Berjalan", "Selesai"].index(str(row["status"])),
                                key=f"mstat_{sid}",
                            )
                            exec_log = st.text_input(
                                "Catatan Pelaksanaan",
                                value=str(row["execution_notes"]),
                                placeholder="Contoh: Voucher sudah dikirimkan ke 500 pelanggan prioritas.",
                                key=f"mlog_{sid}",
                            )
                            if st.form_submit_button("Simpan Progres", type="primary"):
                                update_strategy_execution(
                                    strategy_id=sid,
                                    new_status=next_status,
                                    execution_notes=exec_log,
                                )
                                st.success(f"Status program #{sid} diperbarui ke {next_status}.")
                                st.rerun()

    if role.can_export_crm:
        with st.container(key="card_export_crm"):
            render_section_header(
                "Unduh Daftar Target Pelanggan untuk Kampanye",
                "Pilih klaster pelanggan untuk mengunduh daftar sasaran kampanye (diurutkan dari nilai belanja tertinggi).",
            )
            e1, e2 = st.columns([2.0, 1.0])
            export_seg = e1.selectbox(
                "Pilih Klaster Target",
                seg_list,
                format_func=business_segment_name,
                key="export_crm_seg",
            )
            export_limit = e2.number_input("Jumlah Pelanggan Maksimal", min_value=50, max_value=5000, value=500, step=50)
            cust_df = load_customers_by_segment(export_seg, limit=int(export_limit))
            st.dataframe(
                cust_df.head(15).rename(
                    columns={
                        "customer_unique_id": "ID Pelanggan",
                        "customer_region": "Wilayah",
                        "customer_state": "Negara Bagian",
                        "customer_city": "Kota",
                        "recency_days": "Hari Sejak Belanja",
                        "frequency": "Jumlah Pesanan",
                        "monetary_brl": "Total Belanja (R$)",
                    }
                )[["ID Pelanggan", "Wilayah", "Negara Bagian", "Kota", "Hari Sejak Belanja", "Jumlah Pesanan", "Total Belanja (R$)"]],
                width="stretch",
                hide_index=True,
            )
            st.download_button(
                f"Unduh {len(cust_df):,} Daftar Target Pelanggan (CSV)",
                cust_df.to_csv(index=False).encode("utf-8"),
                file_name=f"target_kampanye_{business_segment_name(export_seg).lower().replace(' ', '_')}.csv",
                mime="text/csv",
            )


def _render_prediction_tab(role: RoleConfig) -> None:
    artifact = load_predictor_artifact()

    input_mode = (
        st.segmented_control(
            "Metode Input Pelanggan Baru",
            options=[
                "Input Manual (1 Pelanggan)",
                "Unggah CSV (Banyak Pelanggan)",
            ],
            default="Input Manual (1 Pelanggan)",
            key="pred_input_mode",
        )
        or "Input Manual (1 Pelanggan)"
    )

    if input_mode == "Input Manual (1 Pelanggan)":
        col_form, col_result = st.columns([0.95, 1.3], gap="medium")
        with col_form:
            with st.container(key="card_pred_form"):
                render_section_header(
                    "Cek Klaster untuk 1 Pelanggan Baru",
                    f"Menggunakan Champion Model {artifact.model_display_name} ({len(artifact.feature_cols)} fitur aktif).",
                )
                input_values: Dict[str, float] = {}
                with st.form("single_predict_form"):
                    for col in artifact.feature_cols:
                        cfg = INPUT_CONSTRAINTS.get(col, {})
                        label = cfg.get("label", col)
                        if col == "avg_review_score":
                            input_values[col] = st.slider(
                                label,
                                min_value=float(cfg.get("ui_min", 1.0)),
                                max_value=float(cfg.get("ui_max", 5.0)),
                                value=float(cfg.get("default", 4.5)),
                                step=float(cfg.get("step", 0.1)),
                            )
                        else:
                            input_values[col] = st.number_input(
                                label,
                                min_value=float(cfg.get("ui_min", 0.0)),
                                max_value=float(cfg.get("ui_max", 15000.0)),
                                value=float(cfg.get("default", 1.0)),
                                step=float(cfg.get("step", 1.0)),
                            )
                    predict_clicked = st.form_submit_button("Lihat Hasil Klaster", type="primary")

        if predict_clicked or "last_single_pred" not in st.session_state:
            st.session_state["last_single_pred"] = predict_single_customer(
                features=input_values,
                artifact=artifact,
            )
            st.session_state["last_single_inputs"] = dict(input_values)

        pred = st.session_state["last_single_pred"]
        used_inputs = st.session_state.get("last_single_inputs", input_values)

        with col_result:
            with st.container(key="card_pred_result"):
                seg_color = SEGMENT_COLORS.get(pred["segment_persona"], PRIMARY_BLUE)
                biz_label = business_segment_name(pred["segment_persona"])
                st.html(
                    f"<div style='margin-bottom:10px;'>"
                    f"<div style='font-size:0.8rem;font-weight:700;color:{INK_MUTED};'>Klaster Pelanggan Terdekat</div>"
                    f"<div style='font-size:1.45rem;font-weight:800;color:{seg_color};margin-top:4px;'>{html.escape(biz_label)}</div>"
                    f"<div style='font-size:0.78rem;color:{INK_MUTED};margin-top:2px;'>{html.escape(str(pred['segment_persona']))}</div>"
                    f"<div style='font-size:0.89rem;color:#374151;margin-top:8px;line-height:1.5;'>"
                    f"<b>Fokus Strategi:</b> {html.escape(str(pred['strategic_objective']))}<br/>"
                    f"<b>Saran Pendekatan:</b> {html.escape(str(pred['recommended_action']))}"
                    f"</div>"
                    f"</div>"
                )

                ch_left, ch_right = st.columns(2, gap="small")
                with ch_left:
                    st.caption("Tingkat kecocokan ke tiap klaster (%)")
                    dist_df = pred["distances"].copy()
                    dist_df["Kelompok"] = dist_df["segment_persona"].map(business_segment_name)
                    biz_color_map = {business_segment_name(k): v for k, v in SEGMENT_COLORS.items()}
                    fig_prox = px.bar(
                        dist_df.sort_values("relative_affinity_pct", ascending=True),
                        x="relative_affinity_pct",
                        y="Kelompok",
                        orientation="h",
                        color="Kelompok",
                        color_discrete_map=biz_color_map,
                        labels={"relative_affinity_pct": "Kecocokan (%)", "Kelompok": ""},
                    )
                    fig_prox.update_traces(
                        hovertemplate="<b>%{y}</b><br>Tingkat kecocokan: <b>%{x:.1f}%</b><extra></extra>"
                    )
                    st.plotly_chart(style_fig(fig_prox, height=230, show_legend=False, margin_top=6), width="stretch")

                with ch_right:
                    st.caption("Alasan model: profil input vs rata-rata klaster terpilih")
                    raw_row = [float(used_inputs[c]) for c in artifact.feature_cols]
                    scaled_cust = artifact.preprocessor.transform([raw_row])[0]
                    cluster_prof_row = artifact.segment_profiles.loc[
                        artifact.segment_profiles["segment_persona"] == pred["segment_persona"]
                    ]
                    if not cluster_prof_row.empty:
                        comp_rows = []
                        for idx, col in enumerate(artifact.feature_cols):
                            feat_label = FEATURE_BUSINESS_LABELS.get(col, col)
                            comp_rows.append(
                                {"Fitur": feat_label, "Sumber": "Pelanggan Input", "Skor": float(scaled_cust[idx])}
                            )
                            comp_rows.append(
                                {
                                    "Fitur": feat_label,
                                    "Sumber": f"Rata-rata {biz_label}",
                                    "Skor": float(cluster_prof_row.iloc[0][col]),
                                }
                            )
                        comp_df = pd.DataFrame(comp_rows)
                        fig_why = px.bar(
                            comp_df,
                            x="Fitur",
                            y="Skor",
                            color="Sumber",
                            barmode="group",
                            color_discrete_map={
                                "Pelanggan Input": PRIMARY_BLUE,
                                f"Rata-rata {biz_label}": PRIMARY_BLUE_MID,
                            },
                            labels={"Fitur": "", "Skor": "Relatif vs platform (0)"},
                        )
                        fig_why.add_hline(y=0.0, line_dash="dot", line_color="#9CA3AF")
                        fig_why.update_traces(
                            hovertemplate=(
                                "<b>%{fullData.name}</b><br>"
                                "Fitur: %{x}<br>"
                                "Skor vs rata-rata platform: <b>%{y:+.2f}</b><extra></extra>"
                            )
                        )
                        st.plotly_chart(style_fig(fig_why, height=230, show_legend=True, margin_top=6), width="stretch")

                if len(dist_df) > 1:
                    next_biz = business_segment_name(str(dist_df.iloc[1]["segment_persona"]))
                    st.caption(f"Alternatif klaster terdekat berikutnya: {next_biz}.")
    else:
        render_batch_scoring_panel(
            artifact=artifact,
            key_prefix="seg_batch",
            actor_label=role.label,
            use_business_labels=True,
        )

        with st.container(key="card_pred_batch"):
            render_section_header(
                "Riwayat & Hasil Batch Scoring Pelanggan Baru",
                "Menampilkan gelombang data pelanggan baru yang telah diproses melalui unggah CSV maupun data sampel.",
            )
            runs_df = get_batch_scoring_runs(limit=10)
            if runs_df.empty:
                render_empty_state(
                    "Belum Ada Data Pelanggan Baru",
                    "Unggah file CSV atau klik tombol data sampel pada bagian di atas untuk melihat hasil pengelompokan batch.",
                )
            else:
                batch_options = runs_df["batch_id"].astype(int).tolist()
                run_lookup = runs_df.set_index("batch_id").to_dict(orient="index")
                selected_batch_id = st.selectbox(
                    "Pilih Gelombang Batch Scoring",
                    options=batch_options,
                    index=0,
                    format_func=lambda bid: (
                        f"Batch #{bid} | {run_lookup[bid]['source_filename']} "
                        f"({int(run_lookup[bid]['total_customers']):,} pelanggan)"
                    ),
                    key="seg_batch_history_select",
                )
                chosen_run = run_lookup[selected_batch_id]
                st.caption(
                    f"Waktu proses: {chosen_run['run_timestamp_utc']} UTC | {chosen_run['notes']}"
                )
                batch_res = get_latest_batch_scoring_results(batch_id=int(selected_batch_id))
                batch_res["Klaster Pelanggan"] = batch_res["segment_persona"].map(business_segment_name)
                seg_counts = batch_res["Klaster Pelanggan"].value_counts().reset_index()
                seg_counts.columns = ["Klaster", "Jumlah Pelanggan"]
                biz_color_map = {business_segment_name(k): v for k, v in SEGMENT_COLORS.items()}
                fig_b = px.bar(
                    seg_counts,
                    x="Klaster",
                    y="Jumlah Pelanggan",
                    color="Klaster",
                    color_discrete_map=biz_color_map,
                )
                fig_b.update_traces(
                    hovertemplate="<b>%{x}</b><br>Jumlah pelanggan baru: <b>%{y:,}</b><extra></extra>"
                )
                st.plotly_chart(style_fig(fig_b, height=250, show_legend=False), width="stretch")
                st.dataframe(
                    batch_res[["customer_ref", "monetary", "avg_basket_size", "avg_review_score", "Klaster Pelanggan", "recommended_action"]].rename(
                        columns={
                            "customer_ref": "ID Pelanggan",
                            "monetary": "Total Belanja (R$)",
                            "avg_basket_size": "Barang/Pesanan",
                            "avg_review_score": "Kepuasan",
                            "recommended_action": "Saran Pendekatan",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )


def render_segmentation_page(role: RoleConfig) -> None:
    kpis = load_executive_kpis()
    seg_df = load_segment_matrix()
    strategies_df = list_marketing_strategies()

    dissat_rows = seg_df[seg_df["segment_persona"].str.contains("Dissatisfied", na=False)]
    dissat_n = int(dissat_rows["total_customers"].sum()) if not dissat_rows.empty else 0
    dissat_late = float(dissat_rows["late_rate_pct"].iloc[0]) if not dissat_rows.empty else 0.0
    bulk_rows = seg_df[seg_df["segment_persona"].str.contains("Bulk", na=False)]
    bulk_n = int(bulk_rows["total_customers"].sum()) if not bulk_rows.empty else 0
    bulk_aov = float(bulk_rows["aov"].iloc[0]) if not bulk_rows.empty else 0.0

    if role.key == "executive":
        page_sub = "Ringkasan nilai dan risiko 5 klaster pelanggan sebagai dasar persetujuan strategi pemasaran."
        insight_kicker = "Wawasan Strategis Klaster"
        insight_title = "Tiga prioritas alokasi anggaran berdasarkan hasil pengelompokan pelanggan"
        insight_highlights = [
            f"Pembeli Partai Besar ({format_int(bulk_n)} pelanggan) mencatat AOV tertinggi ({format_brl(bulk_aov)}) dan paling layak didorong ke pembelian kedua.",
            f"Pelanggan Kurang Puas ({format_int(dissat_n)} pelanggan) mengalami keterlambatan {dissat_late:.1f}% sehingga lebih tepat ditangani lewat perbaikan layanan, bukan iklan massal.",
            "Gunakan strip konteks klaster pada setiap kartu pengajuan di bawah untuk memvalidasi besaran diskon dan syarat minimum belanja.",
        ]
    else:
        page_sub = "Pahami karakter 5 klaster hasil model, prediksi klaster pelanggan baru, lalu susun pengajuan strategi kampanye."
        insight_kicker = "Wawasan Hasil Model Segmentasi"
        insight_title = f"{len(seg_df)} klaster pelanggan terbentuk dengan perbedaan nilai belanja dan kepuasan yang tajam"
        insight_highlights = [
            f"Pembeli Partai Besar ({format_int(bulk_n)} pelanggan) memiliki AOV {format_brl(bulk_aov)} dan potensial dikonversi melalui promo pembelian kedua.",
            f"Pelanggan Kurang Puas ({format_int(dissat_n)} pelanggan) mencatat keterlambatan {dissat_late:.1f}% (jauh di atas rata-rata {float(kpis['late_delivery_rate_pct']):.1f}%) dan sebaiknya dikeluarkan dari iklan reguler.",
        ]

    render_role_header(
        role=role,
        page_title=PAGE_TITLES["segmentation"],
        page_subtitle=page_sub,
        order_count_label=f"{format_int(kpis['total_customers'])} Pelanggan",
    )

    _render_top_kpis(role=role, kpis=kpis, seg_df=seg_df, strategies_df=strategies_df)

    render_insight_card(
        kicker=insight_kicker,
        title=insight_title,
        highlights=insight_highlights,
        variant="blue",
    )

    if role.key == "executive":
        # Eksekutif: 1 alur baca langsung (Wawasan Ringkas -> Persetujuan Berbasis Bukti), tanpa bolak-balik tab
        _render_executive_cluster_overview(seg_df=seg_df, kpis=kpis)

        render_section_header(
            "Persetujuan Strategi Pemasaran",
            "Tinjau usulan program dari Manajer Pemasaran berdasarkan konteks klaster target yang tertera pada tiap kartu.",
        )
        _render_strategy_workflow(
            role=role,
            seg_df=seg_df,
            kpis=kpis,
            show_status_summary=False,
        )
    else:
        # Manajer Pemasaran & Admin: alur lengkap Data -> Wawasan -> Prediksi -> Tindakan
        tab_prof, tab_pred, tab_strat = st.tabs(
            [
                "Pemahaman & Profil Klaster",
                "Prediksi Pelanggan Baru",
                "Pengajuan Strategi & Target Kampanye",
            ]
        )
        with tab_prof:
            _render_marketing_cluster_insights(seg_df=seg_df, kpis=kpis)
        with tab_pred:
            _render_prediction_tab(role)
        with tab_strat:
            _render_strategy_workflow(
                role=role,
                seg_df=seg_df,
                kpis=kpis,
                show_status_summary=True,
            )
