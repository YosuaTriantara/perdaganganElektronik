"""Halaman Ringkasan Kinerja (Proporsi Compact 4 Baris sesuai Referensi & Pertemuan 14)."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.data_loader import (
    load_executive_kpis,
    load_quarter_comparison,
    load_rollup_geography,
    load_rollup_time,
    load_segment_matrix,
)
from components.theme import (
    INK_MUTED,
    INK_PRIMARY,
    PRIMARY_BLUE,
    PRIMARY_BLUE_MID,
    SEGMENT_COLORS,
    STATUS_RED,
    business_segment_name,
    format_brl,
    format_compact_brl,
    format_int,
    style_fig,
)
from components.ui import (
    render_insight_card,
    render_kpi_card,
    render_role_header,
    render_section_header,
    status_pill_html,
)
from config.roles import PAGE_TITLES, RoleConfig
from src.olap.workflow_store import list_marketing_strategies


def render_executive_page(role: RoleConfig) -> None:
    kpis = load_executive_kpis()
    q_comp = load_quarter_comparison()
    seg_df = load_segment_matrix()
    strategies_df = list_marketing_strategies()

    render_role_header(
        role=role,
        page_title=PAGE_TITLES["executive"],
        page_subtitle="Kinerja penjualan, kontribusi kelompok pelanggan, dan status pengajuan strategi.",
    )

    # ---------------- BARIS 1: 5 KARTU KPI COMPACT DI PALING ATAS (PRINSIP 2) ----------------
    k1, k2, k3, k4, k5 = st.columns(5, gap="small")
    with k1:
        rev_delta = q_comp.get("revenue_pct", 0.0)
        render_kpi_card(
            "Total pendapatan",
            format_compact_brl(kpis["total_revenue"]),
            f"{rev_delta:+.2f}% vs kuartal lalu",
            "positive" if rev_delta >= 0 else "negative",
        )
    with k2:
        ord_delta = q_comp.get("orders_pct", 0.0)
        render_kpi_card(
            "Total pesanan",
            format_int(kpis["total_orders"]),
            f"{ord_delta:+.1f}% vs kuartal lalu",
            "positive" if ord_delta >= 0 else "warning",
        )
    with k3:
        aov_delta = q_comp.get("aov_pct", 0.0)
        render_kpi_card(
            "Nilai pesanan rata-rata",
            format_brl(kpis["aov"]),
            f"{aov_delta:+.1f}% vs kuartal lalu",
            "positive" if aov_delta >= 0 else "negative",
        )
    with k4:
        render_kpi_card(
            "Pelanggan belanja ulang",
            f"{kpis['repeat_purchase_rate_pct']:.2f}%",
            "Perlu ditingkatkan",
            "warning",
        )
    with k5:
        rev_diff = q_comp.get("review_diff", 0.0)
        render_kpi_card(
            "Kepuasan",
            f"{kpis['avg_review_score']:.2f} / 5,00",
            f"{rev_diff:+.2f} poin",
            "positive" if rev_diff >= 0 else "negative",
            f"telat {kpis['late_delivery_rate_pct']:.2f}%",
        )

    # ---------------- BARIS 2: PERKEMBANGAN PENJUALAN (KIRI) + SOROTAN BIRU LEMBUT (KANAN) ----------------
    top_seg = seg_df.sort_values("total_revenue", ascending=False).iloc[0]
    dissat_row = seg_df[seg_df["segment_persona"].str.contains("Dissatisfied", na=False)]
    dissat_rev = float(dissat_row["total_revenue"].iloc[0]) if not dissat_row.empty else 0.0
    pending_count = int((strategies_df["status"] == "Menunggu Persetujuan").sum()) if not strategies_df.empty else 0

    col_trend, col_sorotan = st.columns([1.62, 1.0], gap="medium")

    with col_trend:
        with st.container(key="card_exec_trend"):
            t_hdr, t_ctrl = st.columns([1.15, 1.25], vertical_alignment="center")
            with t_hdr:
                render_section_header(
                    "Perkembangan penjualan",
                    "Tren per bulan, Sep 2016 - Agu 2018",
                )
            with t_ctrl:
                metric_choice = st.segmented_control(
                    "Metrik perkembangan",
                    options=["Pendapatan", "Pesanan", "Kepuasan"],
                    default="Pendapatan",
                    label_visibility="collapsed",
                ) or "Pendapatan"

            monthly_df = load_rollup_time("year_month")
            if metric_choice == "Pendapatan":
                fig_t = go.Figure()
                fig_t.add_trace(
                    go.Scatter(
                        x=monthly_df["time_period"],
                        y=monthly_df["total_revenue"],
                        mode="lines",
                        line=dict(color=PRIMARY_BLUE, width=2.4),
                        fill="tozeroy",
                        fillcolor="rgba(37, 99, 235, 0.08)",
                        hovertemplate="<b>%{x}</b><br>Pendapatan: R$ %{y:,.0f}<extra></extra>",
                    )
                )
                st.plotly_chart(style_fig(fig_t, height=220, show_legend=False, margin_top=10), width="stretch")
            elif metric_choice == "Pesanan":
                fig_t = go.Figure()
                fig_t.add_trace(
                    go.Scatter(
                        x=monthly_df["time_period"],
                        y=monthly_df["total_orders"],
                        mode="lines",
                        line=dict(color="#0F766E", width=2.4),
                        fill="tozeroy",
                        fillcolor="rgba(15, 118, 110, 0.08)",
                        hovertemplate="<b>%{x}</b><br>Pesanan: %{y:,.0f}<extra></extra>",
                    )
                )
                st.plotly_chart(style_fig(fig_t, height=220, show_legend=False, margin_top=10), width="stretch")
            else:
                fig_t = go.Figure()
                fig_t.add_trace(
                    go.Scatter(
                        x=monthly_df["time_period"],
                        y=monthly_df["avg_review_score"],
                        name="Kepuasan (1-5)",
                        mode="lines+markers",
                        line=dict(color=PRIMARY_BLUE, width=2.3),
                        marker=dict(size=4),
                        yaxis="y1",
                        hovertemplate="<b>%{x}</b><br>Skor kepuasan: <b>%{y:.2f} / 5.00</b><extra></extra>",
                    )
                )
                fig_t.add_trace(
                    go.Scatter(
                        x=monthly_df["time_period"],
                        y=monthly_df["late_rate_pct"],
                        name="Telat (%)",
                        mode="lines",
                        line=dict(color=STATUS_RED, width=2.0, dash="dot"),
                        yaxis="y2",
                        hovertemplate="<b>%{x}</b><br>Keterlambatan: <b>%{y:.1f}%</b><extra></extra>",
                    )
                )
                fig_t.update_layout(
                    yaxis=dict(title="Kepuasan", range=[1, 5.2]),
                    yaxis2=dict(title="Telat (%)", overlaying="y", side="right", range=[0, 28], showgrid=False),
                )
                st.plotly_chart(style_fig(fig_t, height=220, show_legend=True, margin_top=24), width="stretch")

    with col_sorotan:
        action_line = (
            f"{pending_count} pengajuan strategi menunggu persetujuan Anda."
            if role.can_approve_strategy
            else f"{pending_count} pengajuan strategi sedang menunggu persetujuan Eksekutif."
        )
        render_insight_card(
            kicker="Sorotan",
            title=f"Penjualan besar, tetapi {100.0 - kpis['repeat_purchase_rate_pct']:.1f}% pelanggan baru belanja satu kali",
            highlights=[
                f"{business_segment_name(str(top_seg['segment_persona']))} menyumbang {top_seg['revenue_share_pct']:.1f}% dari total omzet.",
                f"Kelompok Kurang Puas menyumbang {format_compact_brl(dissat_rev)} dan perlu penanganan khusus, bukan iklan massal.",
                action_line,
            ],
            variant="blue",
        )

    # ---------------- BARIS 3: KONTRIBUSI 5 KELOMPOK + PENGAJUAN STRATEGI ----------------
    col_seg, col_strat = st.columns([1.05, 1.0], gap="medium")

    with col_seg:
        with st.container(key="card_exec_segments"):
            render_section_header(
                "Kontribusi 5 kelompok pelanggan",
                "Perbandingan porsi pelanggan dan porsi pendapatan",
            )
            seg_plot = seg_df.copy()
            seg_plot["biz_name"] = seg_plot["segment_persona"].map(business_segment_name)
            seg_long = seg_plot.melt(
                id_vars="biz_name",
                value_vars=["customer_share_pct", "revenue_share_pct"],
                var_name="Kategori",
                value_name="Persentase",
            )
            seg_long["Kategori"] = seg_long["Kategori"].map(
                {
                    "customer_share_pct": "Porsi pelanggan (%)",
                    "revenue_share_pct": "Porsi pendapatan (%)",
                }
            )
            fig_seg = px.bar(
                seg_long,
                y="biz_name",
                x="Persentase",
                color="Kategori",
                barmode="group",
                orientation="h",
                color_discrete_map={
                    "Porsi pelanggan (%)": PRIMARY_BLUE_MID,
                    "Porsi pendapatan (%)": PRIMARY_BLUE,
                },
                labels={"biz_name": "", "Persentase": ""},
            )
            fig_seg.update_yaxes(
                categoryorder="array",
                categoryarray=list(reversed(seg_plot["biz_name"].tolist())),
                showgrid=False,
            )
            fig_seg.update_xaxes(showgrid=False, visible=False)
            fig_seg.update_traces(
                hovertemplate="<b>%{y}</b><br>%{fullData.name}: <b>%{x:.1f}%</b><extra></extra>"
            )
            st.plotly_chart(style_fig(fig_seg, height=260, show_legend=True, margin_top=26), width="stretch")

    with col_strat:
        with st.container(key="card_exec_strategies"):
            sh_left, sh_right = st.columns([1.5, 0.9], vertical_alignment="center")
            with sh_left:
                render_section_header("Pengajuan strategi pemasaran")
            with sh_right:
                btn_lbl = "Tinjau pengajuan" if role.key == "executive" else "Ajukan kampanye"
                if st.button(btn_lbl, type="primary", width="stretch"):
                    st.session_state["active_page"] = "segmentation"
                    st.rerun()

            if strategies_df.empty:
                st.info("Belum ada pengajuan strategi pemasaran.")
            else:
                s_counts = strategies_df["status"].value_counts()
                n_wait = int(s_counts.get("Menunggu Persetujuan", 0))
                n_run = int(s_counts.get("Disetujui", 0) + s_counts.get("Sedang Berjalan", 0))
                n_done = int(s_counts.get("Selesai", 0))

                st.html(
                    f"<div style='display:flex;gap:28px;margin:4px 0 10px 0;'>"
                    f"<div><div style='font-size:1.3rem;font-weight:800;color:{INK_PRIMARY};line-height:1.1;'>{n_wait}</div>"
                    f"<div style='font-size:0.75rem;color:{INK_MUTED};'>Menunggu</div></div>"
                    f"<div><div style='font-size:1.3rem;font-weight:800;color:{INK_PRIMARY};line-height:1.1;'>{n_run}</div>"
                    f"<div style='font-size:0.75rem;color:{INK_MUTED};'>Berjalan</div></div>"
                    f"<div><div style='font-size:1.3rem;font-weight:800;color:{INK_PRIMARY};line-height:1.1;'>{n_done}</div>"
                    f"<div style='font-size:0.75rem;color:{INK_MUTED};'>Selesai</div></div>"
                    f"</div>"
                )

                for _, row in strategies_df.head(3).iterrows():
                    seg_color = SEGMENT_COLORS.get(str(row["segment_persona"]), PRIMARY_BLUE)
                    biz_seg = business_segment_name(str(row["segment_persona"]))
                    st.html(
                        f"<div style='padding:9px 11px;border:1px solid #EDF0F5;border-radius:11px;margin-top:7px;background:#FAFBFD;'>"
                        f"<div style='display:flex;justify-content:space-between;align-items:center;gap:8px;'>"
                        f"<span style='font-weight:700;font-size:0.83rem;color:{INK_PRIMARY};'>{row['title']}</span>"
                        f"{status_pill_html(str(row['status']))}"
                        f"</div>"
                        f"<div style='font-size:0.76rem;color:{INK_MUTED};margin-top:3px;'>"
                        f"<span style='color:{seg_color};font-weight:700;'>{biz_seg}</span>"
                        f" &nbsp;|&nbsp; Diskon {row['discount_pct']:.0f}% &nbsp;|&nbsp; Min. belanja R$ {row['min_spend_brl']:,.0f}"
                        f"</div>"
                        f"</div>"
                    )

    # ---------------- BARIS 4: WILAYAH TERATAS (FULL-WIDTH COMPACT) ----------------
    with st.container(key="card_exec_geo"):
        g_info, g_chart = st.columns([0.65, 2.35], vertical_alignment="center")
        with g_info:
            render_section_header(
                "Wilayah teratas",
                "Omzet dan persentase telat kirim",
            )
            geo_scope = st.radio(
                "Cakupan",
                ["5 Wilayah", "Top 6 Negara Bagian"],
                label_visibility="collapsed",
            )

        with g_chart:
            geo_df = (
                load_rollup_geography("customer_region", limit=5)
                if geo_scope == "5 Wilayah"
                else load_rollup_geography("customer_state", limit=6)
            )
            geo_sorted = geo_df.sort_values("total_revenue", ascending=True).copy()
            bar_colors = [
                STATUS_RED if float(r) >= 12.0 else PRIMARY_BLUE
                for r in geo_sorted["late_rate_pct"]
            ]
            bar_labels = [f"{r:.0f}% telat" for r in geo_sorted["late_rate_pct"]]

            fig_geo = go.Figure(
                go.Bar(
                    x=geo_sorted["total_revenue"],
                    y=geo_sorted["geo_unit"],
                    orientation="h",
                    marker=dict(color=bar_colors, cornerradius=4),
                    text=bar_labels,
                    textposition="outside",
                    textfont=dict(size=11, color=INK_MUTED),
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Pendapatan: R$ %{x:,.0f}<br>"
                        "Keterlambatan: %{text}<extra></extra>"
                    ),
                )
            )
            max_rev = float(geo_sorted["total_revenue"].max()) if not geo_sorted.empty else 1.0
            fig_geo.update_xaxes(visible=False, range=[0, max_rev * 1.18])
            fig_geo.update_yaxes(showgrid=False)
            st.plotly_chart(style_fig(fig_geo, height=175, show_legend=False, margin_top=6), width="stretch")
