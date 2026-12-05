"""Halaman Analisis Pasar & Penjualan (Bahasa Bisnis Non-Teknis di atas 4 Operasi OLAP)."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.data_loader import (
    load_dice_sales,
    load_drilldown_delivery,
    load_executive_kpis,
    load_filter_options,
    load_pivot_revenue_month,
    load_slice_by_segment,
)
from components.theme import (
    PRIMARY_BLUE,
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
)
from config.roles import PAGE_TITLES, RoleConfig


def render_olap_page(role: RoleConfig) -> None:
    kpis = load_executive_kpis()
    opts = load_filter_options()

    render_role_header(
        role=role,
        page_title=PAGE_TITLES["olap"],
        page_subtitle="Telusuri produk unggulan tiap kelompok pelanggan, perbandingan wilayah dan cara bayar, peta omzet bulanan, serta penyebab ketidakpuasan.",
        order_count_label=f"{format_int(kpis['total_orders'])} Pesanan",
    )

    render_insight_card(
        kicker="Analisis Pasar & Perilaku Belanja",
        title="Pahami produk terlaris dan pola transaksi sebelum menyusun promo",
        summary=(
            "Gunakan empat tab di bawah untuk melihat kategori produk yang paling diminati tiap kelompok pelanggan, "
            "membandingkan metode pembayaran antarwilayah, memantau tren bulanan, serta melacak wilayah dengan keluhan tertinggi."
        ),
    )

    tab_slice, tab_dice, tab_pivot, tab_drill = st.tabs(
        [
            "Produk Unggulan per Kelompok",
            "Perbandingan Wilayah & Pembayaran",
            "Peta Pendapatan Bulanan",
            "Penelusuran Kepuasan & Pengiriman",
        ]
    )

    # ---------------- TAB 1: PRODUK UNGGULAN PER KELOMPOK (SLICE) ----------------
    with tab_slice:
        with st.container(key="card_olap_slice"):
            render_section_header(
                "Kategori Produk Terlaris per Kelompok Pelanggan",
                "Pilih satu kelompok pelanggan untuk melihat produk penyumbang pendapatan terbesar.",
            )
            c1, c2 = st.columns([2.2, 1.0])
            selected_seg = c1.selectbox(
                "Pilih Kelompok Pelanggan",
                opts["segments"],
                index=0,
                format_func=business_segment_name,
            )
            top_n = c2.slider("Jumlah Kategori Ditampilkan", min_value=5, max_value=15, value=10)

            slice_df = load_slice_by_segment(selected_seg, top_n=top_n)
            if slice_df.empty:
                render_empty_state("Data Produk Kosong", "Tidak ditemukan transaksi kategori pada kelompok terpilih.")
            else:
                top_cat = slice_df.iloc[0]
                m1, m2, m3 = st.columns(3)
                with m1:
                    render_kpi_card("Kategori Terlaris", str(top_cat["category"]), format_compact_brl(float(top_cat["total_revenue"])), "info")
                with m2:
                    render_kpi_card(f"Total Omzet Top {top_n}", format_compact_brl(float(slice_df["total_revenue"].sum())), business_segment_name(selected_seg), "neutral")
                with m3:
                    render_kpi_card("Rata-Rata Harga Produk Terlaris", format_brl(float(top_cat["avg_item_price"])), f"{format_int(top_cat['total_items'])} barang terjual", "neutral")

                seg_color = SEGMENT_COLORS.get(selected_seg, PRIMARY_BLUE)
                fig_slice = px.bar(
                    slice_df.sort_values("total_revenue", ascending=True),
                    x="total_revenue",
                    y="category",
                    orientation="h",
                    custom_data=["total_orders", "total_items", "avg_item_price"],
                    labels={"total_revenue": "Total Pendapatan (R$)", "category": "Kategori Produk"},
                )
                fig_slice.update_traces(
                    marker_color=seg_color,
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Total pendapatan: <b>R$ %{x:,.2f}</b><br>"
                        "Jumlah pesanan: %{customdata[0]:,}<br>"
                        "Jumlah barang terjual: %{customdata[1]:,}<br>"
                        "Rata-rata harga: R$ %{customdata[2]:,.2f}<extra></extra>"
                    ),
                )
                st.plotly_chart(style_fig(fig_slice, height=350, show_legend=False), width="stretch")

                with st.expander("Lihat tabel rincian kategori produk", expanded=False):
                    st.dataframe(
                        slice_df.rename(
                            columns={
                                "category": "Kategori Produk",
                                "total_orders": "Jumlah Pesanan",
                                "total_items": "Jumlah Barang",
                                "total_revenue": "Total Pendapatan (R$)",
                                "avg_item_price": "Rata-Rata Harga (R$)",
                            }
                        ),
                        width="stretch",
                        hide_index=True,
                    )

    # ---------------- TAB 2: WILAYAH & PEMBAYARAN (DICE) ----------------
    with tab_dice:
        with st.container(key="card_olap_dice"):
            render_section_header(
                "Perbandingan Transaksi Lintas Tahun, Wilayah, Kelompok & Cara Bayar",
                "Saring beberapa kriteria sekaligus untuk menemukan kantong pasar dengan nilai belanja tertinggi.",
            )
            f1, f2, f3, f4 = st.columns(4)
            sel_years = f1.multiselect("Tahun", opts["years"], default=[2018] if 2018 in opts["years"] else opts["years"])
            sel_regions = f2.multiselect("Wilayah", opts["regions"], default=opts["regions"][:2] if len(opts["regions"]) >= 2 else opts["regions"])
            sel_segments = f3.multiselect(
                "Kelompok Pelanggan",
                opts["segments"],
                default=opts["segments"],
                format_func=business_segment_name,
            )
            sel_payments = f4.multiselect(
                "Cara Bayar",
                opts["payment_types"],
                default=[p for p in ["credit_card", "boleto"] if p in opts["payment_types"]],
            )

            dice_df = load_dice_sales(
                years=tuple(sel_years) if sel_years else None,
                regions=tuple(sel_regions) if sel_regions else None,
                segments=tuple(sel_segments) if sel_segments else None,
                payment_types=tuple(sel_payments) if sel_payments else None,
            )

            if dice_df.empty:
                render_empty_state(
                    "Tidak Ada Transaksi pada Kombinasi Ini",
                    "Perluas pilihan tahun, wilayah, kelompok pelanggan, atau cara bayar untuk melihat hasilnya.",
                )
            else:
                metric_opt = st.radio(
                    "Ukuran yang Dibandingkan",
                    ["Total Pendapatan (R$)", "Rata-Rata Nilai Pesanan (R$)", "Skor Kepuasan (1-5)"],
                    horizontal=True,
                )
                metric_col = {
                    "Total Pendapatan (R$)": "total_revenue",
                    "Rata-Rata Nilai Pesanan (R$)": "aov",
                    "Skor Kepuasan (1-5)": "avg_review_score",
                }[metric_opt]

                plot_dice = dice_df.head(20).copy()
                plot_dice["Kelompok"] = plot_dice["segment_persona"].map(business_segment_name)
                plot_dice["combo"] = plot_dice["customer_region"] + " | " + plot_dice["primary_payment_type"]

                fig_dice = px.bar(
                    plot_dice,
                    x="Kelompok",
                    y=metric_col,
                    color="combo",
                    barmode="group",
                    labels={"Kelompok": "Kelompok Pelanggan", metric_col: metric_opt, "combo": "Wilayah | Cara Bayar"},
                )
                y_fmt = "R$ %{y:,.2f}" if metric_col in ("total_revenue", "aov") else "%{y:.2f} / 5.00"
                fig_dice.update_traces(
                    hovertemplate=(
                        "<b>%{x}</b><br>"
                        "Wilayah & bayar: %{fullData.name}<br>"
                        f"{metric_opt}: <b>{y_fmt}</b><extra></extra>"
                    )
                )
                st.plotly_chart(style_fig(fig_dice, height=350, show_legend=True), width="stretch")

                show_dice = dice_df.copy()
                show_dice["segment_persona"] = show_dice["segment_persona"].map(business_segment_name)
                with st.expander("Lihat tabel rincian & unduh CSV", expanded=False):
                    st.dataframe(
                        show_dice.rename(
                            columns={
                                "year": "Tahun",
                                "customer_region": "Wilayah",
                                "segment_persona": "Kelompok Pelanggan",
                                "primary_payment_type": "Cara Bayar",
                                "total_orders": "Jumlah Pesanan",
                                "total_revenue": "Pendapatan (R$)",
                                "aov": "Rata-Rata Belanja (R$)",
                                "avg_review_score": "Kepuasan (1-5)",
                            }
                        ),
                        width="stretch",
                        hide_index=True,
                    )
                    st.download_button(
                        "Unduh Tabel Perbandingan (CSV)",
                        show_dice.to_csv(index=False).encode("utf-8"),
                        file_name="olist_perbandingan_pasar.csv",
                        mime="text/csv",
                    )

    # ---------------- TAB 3: PETA PENDAPATAN BULANAN (PIVOT) ----------------
    with tab_pivot:
        with st.container(key="card_olap_pivot"):
            render_section_header(
                "Peta Pendapatan Bulanan per Kelompok Pelanggan",
                "Bandingkan tren omzet bulanan, porsi kontribusi, atau matriks angka dalam Real Brasil (R$ / BRL).",
            )
            pivot_df = load_pivot_revenue_month()
            if pivot_df.empty:
                render_empty_state("Data Bulanan Kosong", "Tidak ada data pendapatan bulanan.")
            else:
                seg_cols = [c for c in pivot_df.columns if c != "Total"]
                biz_color_map = {business_segment_name(k): v for k, v in SEGMENT_COLORS.items()}

                ctrl_l, ctrl_r = st.columns([1.0, 1.4], vertical_alignment="bottom")
                with ctrl_l:
                    n_months = st.slider(
                        "Tampilkan N Bulan Terakhir",
                        min_value=6,
                        max_value=len(pivot_df),
                        value=min(12, len(pivot_df)),
                        key="pivot_n_months",
                    )
                with ctrl_r:
                    view_mode = (
                        st.segmented_control(
                            "Mode Tampilan",
                            options=[
                                "Tren Garis per Kelompok",
                                "Porsi Omzet (%)",
                                "Matriks Angka (Heatmap)",
                            ],
                            default="Tren Garis per Kelompok",
                            key="pivot_view_mode",
                        )
                        or "Tren Garis per Kelompok"
                    )

                p_sub = pivot_df.tail(n_months)
                period_total = float(p_sub["Total"].sum())
                peak_month = str(p_sub["Total"].idxmax())
                peak_val = float(p_sub["Total"].max())
                seg_totals = p_sub[seg_cols].sum()
                top_seg_raw = str(seg_totals.idxmax())
                top_seg_share = (float(seg_totals.max()) / period_total * 100.0) if period_total > 0 else 0.0

                k1, k2, k3 = st.columns(3, gap="small")
                with k1:
                    render_kpi_card(
                        f"Total Pendapatan ({n_months} Bulan)",
                        format_compact_brl(period_total),
                        f"{p_sub.index[0]} s/d {p_sub.index[-1]}",
                        "info",
                    )
                with k2:
                    render_kpi_card(
                        "Bulan Tertinggi",
                        peak_month,
                        format_compact_brl(peak_val),
                        "positive",
                    )
                with k3:
                    render_kpi_card(
                        "Penyumbang Terbesar",
                        business_segment_name(top_seg_raw),
                        f"{top_seg_share:.1f}% dari total omzet",
                        "neutral",
                    )

                p_long = (
                    p_sub[seg_cols]
                    .reset_index()
                    .melt(id_vars="year_month", var_name="SegmenRaw", value_name="Pendapatan")
                )
                p_long["Kelompok"] = p_long["SegmenRaw"].map(business_segment_name)

                if view_mode == "Tren Garis per Kelompok":
                    fig_line = px.line(
                        p_long,
                        x="year_month",
                        y="Pendapatan",
                        color="Kelompok",
                        markers=True,
                        color_discrete_map=biz_color_map,
                        labels={"year_month": "Bulan", "Pendapatan": "Pendapatan (R$)", "Kelompok": ""},
                    )
                    fig_line.update_traces(
                        line=dict(width=2.5),
                        marker=dict(size=6),
                        hovertemplate="<b>%{fullData.name}</b>: R$ %{y:,.0f}<extra></extra>",
                    )
                    fig_line.update_layout(hovermode="x unified")
                    st.plotly_chart(style_fig(fig_line, height=340, show_legend=True), width="stretch")

                elif view_mode == "Porsi Omzet (%)":
                    month_totals = p_sub["Total"].replace(0, 1.0)
                    share_df = p_sub[seg_cols].div(month_totals, axis=0) * 100.0
                    share_long = (
                        share_df.reset_index()
                        .melt(id_vars="year_month", var_name="SegmenRaw", value_name="Porsi (%)")
                    )
                    share_long["Kelompok"] = share_long["SegmenRaw"].map(business_segment_name)
                    share_long["Pendapatan"] = p_long["Pendapatan"].values

                    fig_share = px.bar(
                        share_long,
                        x="year_month",
                        y="Porsi (%)",
                        color="Kelompok",
                        color_discrete_map=biz_color_map,
                        custom_data=["Pendapatan"],
                        labels={"year_month": "Bulan", "Porsi (%)": "Porsi Omzet (%)", "Kelompok": ""},
                    )
                    fig_share.update_traces(
                        hovertemplate="<b>%{fullData.name}</b><br>Bulan: %{x}<br>Porsi: %{y:.1f}%<br>Omzet: R$ %{customdata[0]:,.0f}<extra></extra>"
                    )
                    fig_share.update_yaxes(range=[0, 100])
                    st.plotly_chart(style_fig(fig_share, height=340, show_legend=True), width="stretch")

                else:
                    heat_z = p_sub[seg_cols].T
                    text_matrix = [
                        [
                            "0"
                            if val < 500
                            else (f"{val / 1_000_000:.2f}M" if val >= 1_000_000 else f"{val / 1_000:.0f}K")
                            for val in row
                        ]
                        for row in heat_z.values
                    ]
                    fig_heat = go.Figure(
                        data=go.Heatmap(
                            z=heat_z.values,
                            x=p_sub.index.tolist(),
                            y=[business_segment_name(c) for c in seg_cols],
                            text=text_matrix,
                            texttemplate="%{text}",
                            textfont=dict(size=11),
                            colorscale=[[0.0, "#F8FAFC"], [0.35, "#BFDBFE"], [0.7, "#3B82F6"], [1.0, "#1E3A8A"]],
                            hovertemplate="<b>%{y}</b><br>Bulan: %{x}<br>Pendapatan: R$ %{z:,.0f}<extra></extra>",
                            colorbar=dict(title="R$", thickness=12),
                        )
                    )
                    fig_heat.update_yaxes(autorange="reversed")
                    st.plotly_chart(style_fig(fig_heat, height=320, show_legend=False), width="stretch")

                st.caption(
                    "Catatan konteks: Kelompok Pelanggan Pasif Lama bernilai R$ 0 pada tahun 2018 karena "
                    "terdiri dari pelanggan yang transaksi terakhirnya terjadi pada periode 2016-2017 (recency tinggi)."
                )

                renamed_pivot = p_sub.rename(columns={c: business_segment_name(c) for c in seg_cols}).reset_index()
                renamed_pivot = renamed_pivot.rename(columns={"year_month": "Bulan"})
                with st.expander("Lihat tabel rekap bulanan & unduh CSV", expanded=False):
                    st.dataframe(renamed_pivot, width="stretch", hide_index=True)
                    st.download_button(
                        "Unduh Rekap Pendapatan Bulanan (CSV)",
                        renamed_pivot.to_csv(index=False).encode("utf-8"),
                        file_name="olist_rekap_bulanan_kelompok.csv",
                        mime="text/csv",
                    )

    # ---------------- TAB 4: PENELUSURAN KEPUASAN & PENGIRIMAN (DRILL-DOWN) ----------------
    with tab_drill:
        with st.container(key="card_olap_drill"):
            render_section_header(
                "Penelusuran Penyebab Ketidakpuasan Pelanggan",
                "Pilih bulan dan wilayah untuk melihat area mana yang mengalami keterlambatan pengiriman dan penurunan ulasan.",
            )
            d1, d2 = st.columns(2)
            ym_choices = ["Semua Bulan"] + list(reversed(opts["year_months"]))
            reg_choices = ["Semua Wilayah"] + opts["regions"]
            default_ym_idx = ym_choices.index("2018-03") if "2018-03" in ym_choices else 0

            sel_ym = d1.selectbox("Pilih Bulan", ym_choices, index=default_ym_idx)
            sel_reg = d2.selectbox("Pilih Wilayah", reg_choices, index=0)

            drill_df = load_drilldown_delivery(
                year_month=None if sel_ym == "Semua Bulan" else sel_ym,
                region=None if sel_reg == "Semua Wilayah" else sel_reg,
            )

            if drill_df.empty:
                render_empty_state("Data Tidak Ditemukan", "Tidak ada transaksi pada kombinasi bulan dan wilayah tersebut.")
            else:
                hover_col = drill_df.columns[1] if len(drill_df.columns) > 1 else drill_df.columns[0]
                fig_scatter = px.scatter(
                    drill_df,
                    x="avg_delivery_days",
                    y="avg_review_score",
                    size="total_orders",
                    color="late_rate_pct",
                    color_continuous_scale=["#93C5FD", PRIMARY_BLUE, STATUS_RED],
                    custom_data=[hover_col, "total_orders", "late_rate_pct"],
                    labels={
                        "avg_delivery_days": "Rata-Rata Lama Pengiriman (Hari)",
                        "avg_review_score": "Skor Kepuasan (1-5)",
                        "late_rate_pct": "Terlambat (%)",
                    },
                )
                fig_scatter.update_traces(
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Lama pengiriman: <b>%{x:.1f} hari</b><br>"
                        "Skor kepuasan: <b>%{y:.2f} / 5.00</b><br>"
                        "Tingkat keterlambatan: <b>%{customdata[2]:.1f}%</b><br>"
                        "Jumlah pesanan: %{customdata[1]:,}<extra></extra>"
                    )
                )
                fig_scatter.add_hline(y=3.0, line_dash="dot", line_color=STATUS_RED, annotation_text="Batas Kepuasan 3,0")
                st.plotly_chart(style_fig(fig_scatter, height=330, show_legend=False), width="stretch")

                critical_df = drill_df[(drill_df["late_rate_pct"] >= 15.0) | (drill_df["avg_review_score"] < 3.0)]
                st.caption(
                    f"Menampilkan {len(drill_df):,} rincian area. Ditemukan {len(critical_df):,} area dengan keterlambatan >= 15% atau skor kepuasan < 3,0."
                )
                show_drill = drill_df.copy()
                if "segment_persona" in show_drill.columns:
                    show_drill["segment_persona"] = show_drill["segment_persona"].map(business_segment_name)
                with st.expander("Lihat tabel rincian area & keterlambatan", expanded=False):
                    st.dataframe(
                        show_drill.rename(
                            columns={
                                "year_month": "Bulan",
                                "customer_region": "Wilayah",
                                "customer_state": "Negara Bagian",
                                "segment_persona": "Kelompok Pelanggan",
                                "total_orders": "Pesanan",
                                "total_revenue": "Pendapatan (R$)",
                                "avg_delivery_days": "Lama Kirim (Hari)",
                                "late_rate_pct": "Terlambat (%)",
                                "avg_review_score": "Kepuasan (1-5)",
                            }
                        ),
                        width="stretch",
                        hide_index=True,
                    )
