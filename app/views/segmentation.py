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
    STATUS_GREEN,
    STATUS_GREEN_BG,
    STATUS_RED,
    STATUS_RED_BG,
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


def _enrich_segment_with_model_meta(seg_df: pd.DataFrame, artifact: Any) -> pd.DataFrame:
    """Menggabungkan metrik DW per klaster dengan fitur aktual & ciri khas dari Champion Model."""
    meta_by_persona: Dict[str, Dict[str, Any]] = {}
    for cid, meta in artifact.cluster_meta.items():
        persona = str(meta.get("segment_persona", ""))
        if persona:
            meta_by_persona[persona] = {"cluster_id": int(cid), **meta}

    prof_by_persona: Dict[str, Dict[str, Any]] = {}
    if hasattr(artifact, "segment_profiles") and not artifact.segment_profiles.empty:
        for _, prow in artifact.segment_profiles.iterrows():
            prof_by_persona[str(prow["segment_persona"])] = prow.to_dict()

    enriched = seg_df.copy()
    recencies = []
    baskets = []
    repeats = []
    signatures = []

    for _, row in enriched.iterrows():
        persona = str(row["segment_persona"])
        m = meta_by_persona.get(persona, {})
        p = prof_by_persona.get(persona, {})

        avg_rec = float(m.get("avg_recency", 0.0))
        avg_bsk = float(m.get("avg_basket_size", 1.0))
        rep_pct = float(m.get("repeat_ratio_pct", 0.0))

        z_rec = float(p.get("recency", 0.0))
        z_mon = float(p.get("monetary", 0.0))
        z_bsk = float(p.get("avg_basket_size", 0.0))
        z_rev = float(p.get("avg_review_score", 0.0))

        aov_str = format_brl(float(row["aov"]))
        rev_score = float(row["avg_review_score"])
        late_pct = float(row["late_rate_pct"])
        deliv_days = float(row["avg_delivery_days"])
        rev_share = float(row["revenue_share_pct"])
        cust_share = float(row["customer_share_pct"])

        if z_bsk >= 1.0:
            sig = (
                f"Membeli rata-rata {avg_bsk:.2f} barang per pesanan (tertinggi di platform) "
                f"dengan AOV {aov_str}, namun kepuasan berada di level sedang ({rev_score:.2f}/5)."
            )
        elif z_rev <= -1.0:
            sig = (
                f"Skor kepuasan terendah ({rev_score:.2f}/5) dengan keterlambatan {late_pct:.1f}% "
                f"dan lama kirim {deliv_days:.1f} hari, meski AOV tergolong menengah ({aov_str})."
            )
        elif z_rec >= 0.8:
            sig = (
                f"Lama tidak bertransaksi (jeda rata-rata {avg_rec:.0f} hari), "
                f"padahal riwayat kepuasan sebelumnya tinggi ({rev_score:.2f}/5) dengan AOV {aov_str}."
            )
        elif z_mon >= 0.5:
            sig = (
                f"Kontributor omzet terbesar ({rev_share:.1f}% omzet dari {cust_share:.1f}% pelanggan) "
                f"dengan AOV {aov_str}, kepuasan tinggi ({rev_score:.2f}/5), dan belanja ulang {rep_pct:.2f}%."
            )
        else:
            sig = (
                f"Kelompok pelanggan terbesar ({cust_share:.1f}% pelanggan) yang relatif baru bertransaksi "
                f"(jeda {avg_rec:.0f} hari) dan puas ({rev_score:.2f}/5), tetapi AOV masih rendah ({aov_str})."
            )

        recencies.append(round(avg_rec, 1))
        baskets.append(round(avg_bsk, 2))
        repeats.append(round(rep_pct, 2))
        signatures.append(sig)

    enriched["avg_recency"] = recencies
    enriched["avg_basket_size"] = baskets
    enriched["repeat_ratio_pct"] = repeats
    enriched["model_signature"] = signatures
    return enriched


def _build_centroid_bar_fig(
    enriched_df: pd.DataFrame,
    artifact: Any,
    height: int = 340,
) -> Any:
    """Grafik batang berkelompok 4 fitur utama Champion Model dengan nilai aktual pada hover."""
    biz_color_map = {business_segment_name(k): v for k, v in SEGMENT_COLORS.items()}
    ordered_personas = (
        enriched_df.sort_values("revenue_share_pct", ascending=False)["segment_persona"].tolist()
    )
    ordered_biz = [business_segment_name(p) for p in ordered_personas]
    row_lookup = {str(r["segment_persona"]): r for _, r in enriched_df.iterrows()}

    def _actual_text(persona: str, col: str) -> str:
        r = row_lookup.get(persona)
        if r is None:
            return "-"
        if col == "recency":
            return f"{float(r['avg_recency']):.0f} hari"
        if col == "monetary":
            return f"{format_brl(float(r['aov']))} (AOV)"
        if col == "avg_basket_size":
            return f"{float(r['avg_basket_size']):.2f} barang/pesanan"
        if col == "avg_review_score":
            return f"{float(r['avg_review_score']):.2f} / 5,00"
        return "-"

    prof_long = artifact.segment_profiles.melt(
        id_vars="segment_persona",
        var_name="FiturKode",
        value_name="Skor Relatif",
    )
    prof_long["Klaster"] = prof_long["segment_persona"].map(business_segment_name)
    prof_long["Fitur"] = prof_long["FiturKode"].map(lambda c: FEATURE_BUSINESS_LABELS.get(c, c))
    prof_long["Nilai Aktual"] = [
        _actual_text(str(p), str(c))
        for p, c in zip(prof_long["segment_persona"], prof_long["FiturKode"])
    ]

    fig = px.bar(
        prof_long,
        x="Fitur",
        y="Skor Relatif",
        color="Klaster",
        barmode="group",
        color_discrete_map=biz_color_map,
        category_orders={"Klaster": ordered_biz},
        custom_data=["Nilai Aktual"],
        labels={
            "Fitur": "",
            "Skor Relatif": "Di atas (+) / di bawah (-) rata-rata",
            "Klaster": "Klaster",
        },
    )
    fig.add_hline(
        y=0.0,
        line_dash="dot",
        line_color="#9CA3AF",
        annotation_text="Rata-rata platform (0)",
        annotation_position="bottom right",
        annotation_font_size=10,
        annotation_font_color=INK_MUTED,
    )
    fig.update_traces(
        hovertemplate=(
            "<b>%{fullData.name}</b><br>"
            "Fitur: %{x}<br>"
            "Nilai aktual: <b>%{customdata[0]}</b><br>"
            "Posisi vs rata-rata platform: <b>%{y:+.2f}</b><extra></extra>"
        )
    )
    return style_fig(fig, height=height, show_legend=True)


def _render_compact_strategy_rows(
    enriched_df: pd.DataFrame,
    two_col_grid: bool = False,
) -> None:
    """Daftar ringkas arah strategi baseline 5 klaster hasil model (bebas duplikasi metrik grafik)."""
    ordered_df = enriched_df.sort_values("revenue_share_pct", ascending=False).reset_index(drop=True)
    wrapper_style = (
        "display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:8px;margin-top:6px;"
        if two_col_grid
        else "display:flex;flex-direction:column;gap:8px;margin-top:6px;"
    )
    items = [f"<div style='{wrapper_style}'>"]
    for idx, row in ordered_df.iterrows():
        persona = str(row["segment_persona"])
        biz_name = business_segment_name(persona)
        seg_color = SEGMENT_COLORS.get(persona, PRIMARY_BLUE)
        span_css = "grid-column:1 / -1;" if (two_col_grid and idx == 0) else ""
        items.append(
            f"<div style='padding:9px 11px;border:1px solid {BORDER_COLOR};border-radius:10px;background:#F8FAFC;{span_css}'>"
            f"<div style='display:flex;justify-content:space-between;align-items:baseline;gap:8px;flex-wrap:wrap;'>"
            f"<span style='font-size:0.86rem;font-weight:800;color:{seg_color};'>{html.escape(biz_name)}</span>"
            f"<span style='font-size:0.73rem;font-weight:600;color:{INK_MUTED};'>"
            f"{float(row['revenue_share_pct']):.1f}% omzet | {float(row['customer_share_pct']):.1f}% pelanggan"
            f"</span>"
            f"</div>"
            f"<div style='font-size:0.79rem;color:{INK_PRIMARY};font-weight:600;margin-top:3px;line-height:1.38;'>"
            f"{html.escape(str(row['strategic_objective']))}"
            f"</div>"
            f"<div style='font-size:0.76rem;color:#4B5563;margin-top:2px;line-height:1.4;'>"
            f"{html.escape(str(row['recommended_action']))}"
            f"</div>"
            f"</div>"
        )
    items.append("</div>")
    st.html("".join(items))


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
                f"dari {float(top_rev['customer_share_pct']):.1f}% pelanggan",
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
                "Pelanggan kurang puas",
                format_int(dissat["total_customers"]),
                f"telat {float(dissat['late_rate_pct']):.1f}%",
                "negative",
                f"vs rata-rata {platform_late:.1f}%",
            )


def _build_executive_cluster_brief(row: pd.Series) -> Dict[str, Any]:
    """Ringkasan super-ringkas 1-lirik (1 angka hero + 1 pembanding + 1 baris fokus) untuk Eksekutif."""
    persona = str(row["segment_persona"])
    aov_str = format_brl(float(row["aov"]))
    rev_share = float(row["revenue_share_pct"])
    cust_share = float(row["customer_share_pct"])
    avg_rec = float(row["avg_recency"])
    avg_bsk = float(row["avg_basket_size"])
    rev_score = float(row["avg_review_score"])
    late_pct = float(row["late_rate_pct"])

    if "Satisfied Spenders" in persona:
        return {
            "tag": "Retensi VIP",
            "pill_fg": STATUS_GREEN,
            "pill_bg": STATUS_GREEN_BG,
            "hero": f"{rev_share:.1f}% Omzet",
            "side": f"Rata-rata belanja {aov_str} | Kepuasan {rev_score:.2f}/5",
            "action": "Program VIP, poin referral, dan prioritas ongkir tanpa diskon besar.",
        }
    if "Bulk Buyers" in persona:
        return {
            "tag": "Dorong Belanja Ulang",
            "pill_fg": PRIMARY_BLUE,
            "pill_bg": PRIMARY_BLUE_SOFT,
            "hero": f"{avg_bsk:.2f} Barang/Pesanan",
            "side": f"Rata-rata belanja {aov_str} | {rev_share:.1f}% Omzet",
            "action": "Voucher pembelian ulang 30 hari, bundling grosir, dan cicilan 0%.",
        }
    if "Hibernating" in persona:
        return {
            "tag": "Reaktivasi",
            "pill_fg": "#4B5563",
            "pill_bg": "#F3F4F6",
            "hero": f"{avg_rec:.0f} Hari Tidak Belanja",
            "side": f"Kepuasan {rev_score:.2f}/5 | {rev_share:.1f}% Omzet",
            "action": "Email reaktivasi musiman dan kupon kategori favorit secara selektif.",
        }
    if "Dissatisfied" in persona:
        return {
            "tag": "Pulihkan Layanan",
            "pill_fg": STATUS_RED,
            "pill_bg": STATUS_RED_BG,
            "hero": f"Kepuasan {rev_score:.2f} / 5",
            "side": f"Telat {late_pct:.1f}% | {rev_share:.1f}% Omzet",
            "action": "Hentikan iklan reguler; kirim voucher kompensasi dan perbaikan pengiriman.",
        }
    return {
        "tag": "Naikkan Belanja",
        "pill_fg": PRIMARY_BLUE,
        "pill_bg": PRIMARY_BLUE_SOFT,
        "hero": f"{cust_share:.1f}% Pelanggan",
        "side": f"Rata-rata belanja {aov_str} | Terakhir {avg_rec:.0f} hari lalu",
        "action": "Cross-sell H+14 dan gratis ongkir bersyarat minimum belanja.",
    }


def _render_executive_cluster_overview(seg_df: pd.DataFrame, kpis: Dict[str, float]) -> None:
    """Tampilan ringkas Eksekutif: 1 grafik kontribusi omzet + 5 kartu 1-lirik tanpa teks panjang."""
    artifact = load_predictor_artifact()
    enriched_df = _enrich_segment_with_model_meta(seg_df, artifact)
    ordered_df = enriched_df.sort_values("revenue_share_pct", ascending=False).reset_index(drop=True)
    plot_df = ordered_df.copy()
    plot_df["Kelompok"] = plot_df["segment_persona"].map(business_segment_name)

    # 1. Grafik bisnis sederhana: Kontribusi Omzet vs Jumlah Pelanggan (%)
    with st.container(key="card_exec_share_chart"):
        render_section_header(
            "Kontribusi Omzet vs Jumlah Pelanggan (5 Kelompok)",
            "Perbandingan porsi pendapatan terhadap porsi jumlah pelanggan tiap kelompok.",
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
        st.plotly_chart(style_fig(fig_share, height=225, show_legend=True), width="stretch")

    # 2. 5 Kartu Eksekutif 1-lirik (grid 1 utama + 2x2): Nama + Tag | 1 Angka Hero | 1 Baris Arah Strategi
    with st.container(key="card_exec_cluster_cards"):
        render_section_header(
            "Profil 5 Kelompok Pelanggan & Arah Strateginya",
            "Diurutkan dari penyumbang omzet terbesar.",
        )
        cards_html = [
            "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:10px;margin-top:6px;'>"
        ]
        for idx, row in ordered_df.iterrows():
            persona = str(row["segment_persona"])
            biz_name = business_segment_name(persona)
            seg_color = SEGMENT_COLORS.get(persona, PRIMARY_BLUE)
            brief = _build_executive_cluster_brief(row)
            span_css = "grid-column:1 / -1;" if idx == 0 else ""

            cards_html.append(
                f"<div style='padding:12px 14px;border:1px solid {BORDER_COLOR};border-radius:11px;background:#FFFFFF;{span_css}display:flex;flex-direction:column;gap:6px;'>"
                f"<div style='display:flex;justify-content:space-between;align-items:center;gap:8px;'>"
                f"<span style='font-size:0.94rem;font-weight:800;color:{seg_color};'>{html.escape(biz_name)}</span>"
                f"<span style='padding:2px 8px;border-radius:999px;font-size:0.71rem;font-weight:700;color:{brief['pill_fg']};background:{brief['pill_bg']};white-space:nowrap;'>"
                f"{html.escape(brief['tag'])}</span>"
                f"</div>"
                f"<div style='display:flex;justify-content:space-between;align-items:baseline;gap:10px;flex-wrap:wrap;padding:2px 0;'>"
                f"<span style='font-size:1.25rem;font-weight:800;color:{INK_PRIMARY};letter-spacing:-0.02em;'>{html.escape(brief['hero'])}</span>"
                f"<span style='font-size:0.77rem;color:{INK_MUTED};font-weight:500;'>{html.escape(brief['side'])}</span>"
                f"</div>"
                f"<div style='font-size:0.8rem;color:#374151;line-height:1.4;padding-top:6px;border-top:1px solid {BORDER_COLOR};'>"
                f"<b style='color:{INK_PRIMARY};'>Arah:</b> {html.escape(brief['action'])}"
                f"</div>"
                f"</div>"
            )
        cards_html.append("</div>")
        st.html("".join(cards_html))


def _render_marketing_cluster_insights(seg_df: pd.DataFrame, kpis: Dict[str, float]) -> None:
    """Analisis mendalam 5 klaster pelanggan untuk Manajer Pemasaran & Admin (Data -> Wawasan)."""
    artifact = load_predictor_artifact()
    enriched_df = _enrich_segment_with_model_meta(seg_df, artifact)
    plot_df = enriched_df.copy()
    plot_df["Kelompok"] = plot_df["segment_persona"].map(business_segment_name)
    biz_color_map = {business_segment_name(k): v for k, v in SEGMENT_COLORS.items()}

    platform_aov = float(kpis.get("aov", 1.0)) or 1.0
    platform_review = float(kpis.get("avg_review_score", 0.0))
    platform_late = float(kpis.get("late_delivery_rate_pct", 0.0))

    # Baris 1: Kontribusi Pelanggan vs Omzet + Karakteristik Pembeda Hasil Model (Centroid)
    r1_left, r1_right = st.columns([1.0, 1.15], gap="medium")
    with r1_left:
        with st.container(key="card_seg_share_compare"):
            render_section_header(
                "Porsi Pelanggan vs Porsi Omzet per Klaster",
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
            fm = artifact.full_metrics or {}
            render_section_header(
                "Karakteristik Pembeda 5 Klaster Hasil Model",
                (
                    f"{artifact.model_display_name} (Silhouette {float(fm.get('silhouette', 0.0)):.3f}, "
                    f"DBI {float(fm.get('dbi', 0.0)):.3f}). Arahkan kursor untuk nilai aktual tiap fitur."
                ),
            )
            fig_centroid = _build_centroid_bar_fig(enriched_df=enriched_df, artifact=artifact, height=320)
            st.plotly_chart(fig_centroid, width="stretch")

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
                "Pilih klaster untuk melihat fitur utama hasil model, arah strategi, dan kategori produk terlarisnya.",
            )
            seg_options = enriched_df["segment_persona"].tolist()
            selected_seg = st.selectbox(
                "Pilih klaster untuk dibedah",
                options=seg_options,
                format_func=business_segment_name,
                key="seg_inspector_choice",
            )
            sel_row = enriched_df.loc[enriched_df["segment_persona"] == selected_seg].iloc[0]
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
                f"<div style='display:flex;flex-wrap:wrap;gap:12px;font-size:0.79rem;color:{INK_PRIMARY};margin-top:6px;'>"
                f"<span><b>Pelanggan:</b> {format_int(sel_row['total_customers'])} ({float(sel_row['customer_share_pct']):.1f}%)</span>"
                f"<span><b>AOV:</b> {format_brl(float(sel_row['aov']))} ({sel_aov_ratio:.2f}x rata-rata)</span>"
                f"<span><b>Jeda:</b> {float(sel_row['avg_recency']):.0f} hari</span>"
                f"<span><b>Barang/pesanan:</b> {float(sel_row['avg_basket_size']):.2f}</span>"
                f"<span><b>Repeat:</b> {float(sel_row['repeat_ratio_pct']):.2f}%</span>"
                f"<span><b>Telat:</b> {float(sel_row['late_rate_pct']):.1f}% ({sel_late_diff:+.1f} poin)</span>"
                f"</div>"
                f"<div style='font-size:0.82rem;color:#374151;margin-top:8px;line-height:1.48;'>"
                f"<b>Ciri hasil model:</b> {html.escape(str(sel_row['model_signature']))}<br/>"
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

    # Baris 3: Arah Strategi Baseline 5 Klaster (tanpa duplikasi tabel metrik; angka detail tersedia di expander)
    with st.container(key="card_seg_strategy_guide"):
        render_section_header(
            "Arah Strategi Baseline 5 Klaster (Hasil Model)",
            "Ringkasan fokus strategi dan pendekatan tiap klaster sebagai dasar penyusunan kampanye pada tab Pengajuan Strategi.",
        )
        _render_compact_strategy_rows(enriched_df=enriched_df, two_col_grid=True)

        with st.expander("Lihat Tabel Angka Detail 5 Klaster", expanded=False):
            display_df = plot_df.sort_values("revenue_share_pct", ascending=False)[
                [
                    "Kelompok",
                    "total_customers",
                    "customer_share_pct",
                    "total_revenue",
                    "revenue_share_pct",
                    "aov",
                    "avg_recency",
                    "avg_basket_size",
                    "repeat_ratio_pct",
                    "avg_delivery_days",
                    "late_rate_pct",
                    "avg_review_score",
                ]
            ].rename(
                columns={
                    "Kelompok": "Klaster Pelanggan",
                    "total_customers": "Pelanggan",
                    "customer_share_pct": "Porsi Pelanggan (%)",
                    "total_revenue": "Total Omzet (R$)",
                    "revenue_share_pct": "Omzet (%)",
                    "aov": "AOV (R$)",
                    "avg_recency": "Jeda (Hari)",
                    "avg_basket_size": "Barang/Pesan",
                    "repeat_ratio_pct": "Repeat (%)",
                    "avg_delivery_days": "Kirim (Hari)",
                    "late_rate_pct": "Telat (%)",
                    "avg_review_score": "Kepuasan",
                }
            )
            st.dataframe(
                display_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Pelanggan": st.column_config.NumberColumn(format="%d"),
                    "Porsi Pelanggan (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "Total Omzet (R$)": st.column_config.NumberColumn(format="R$ %,.2f"),
                    "Omzet (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "AOV (R$)": st.column_config.NumberColumn(format="R$ %.2f"),
                    "Jeda (Hari)": st.column_config.NumberColumn(format="%.0f"),
                    "Barang/Pesan": st.column_config.NumberColumn(format="%.2f"),
                    "Repeat (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "Kirim (Hari)": st.column_config.NumberColumn(format="%.1f"),
                    "Telat (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "Kepuasan": st.column_config.NumberColumn(format="%.2f"),
                },
            )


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

            ref_note = ""
            if seg_info:
                seg_aov = float(seg_info["aov"])
                late_val = float(seg_info["late_rate_pct"])
                late_style = f"color:{STATUS_RED};font-weight:700;" if late_val >= 15.0 else ""
                ref_note = (
                    f"<span style='color:{INK_MUTED};'>| AOV klaster {format_brl(seg_aov)}</span> "
                    f"<span style='{late_style}'>| Telat {late_val:.1f}%</span>"
                )

            with st.container(key=f"card_strat_item_{sid}"):
                st.html(
                    f"<div style='display:flex;justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap;'>"
                    f"<div>"
                    f"<div style='font-size:0.76rem;font-weight:700;color:{seg_color};'>"
                    f"{html.escape(biz_seg)} {ref_note}"
                    f"</div>"
                    f"<div style='font-size:1.0rem;font-weight:700;color:{INK_PRIMARY};margin-top:2px;'>#{sid} {html.escape(str(row['title']))}</div>"
                    f"</div>"
                    f"<div>{status_pill_html(str(row['status']))}</div>"
                    f"</div>"
                    f"<div style='display:flex;flex-wrap:wrap;gap:14px;font-size:0.82rem;color:{INK_PRIMARY};margin:6px 0;'>"
                    f"<span>Diskon <b>{float(row['discount_pct']):.0f}%</b></span>"
                    f"<span>Min. Belanja <b>R$ {float(row['min_spend_brl']):,.0f}</b></span>"
                    f"<span style='color:{INK_MUTED};'>Usulan {html.escape(str(row['proposed_by']))}</span>"
                    f"</div>"
                    f"<div style='font-size:0.83rem;color:#374151;line-height:1.45;margin-bottom:6px;'>"
                    f"{html.escape(str(row['action_plan']))}"
                    f"</div>"
                )

                if row["executive_notes"]:
                    st.info(f"Catatan Eksekutif: {row['executive_notes']}")
                if row["execution_notes"]:
                    st.success(f"Progres Pemasaran: {row['execution_notes']}")

                if role.can_approve_strategy and row["status"] in ("Menunggu Persetujuan", "Perlu Revisi", "Disetujui"):
                    with st.expander(f"Tinjau & Putuskan (#{sid})", expanded=False):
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

    top_rev_row = seg_df.sort_values("total_revenue", ascending=False).iloc[0]
    top_rev_name = business_segment_name(str(top_rev_row["segment_persona"]))
    top_rev_share = float(top_rev_row["revenue_share_pct"])
    top_rev_cust_share = float(top_rev_row["customer_share_pct"])

    dissat_rows = seg_df[seg_df["segment_persona"].str.contains("Dissatisfied", na=False)]
    dissat_n = int(dissat_rows["total_customers"].sum()) if not dissat_rows.empty else 0
    dissat_late = float(dissat_rows["late_rate_pct"].iloc[0]) if not dissat_rows.empty else 0.0
    bulk_rows = seg_df[seg_df["segment_persona"].str.contains("Bulk", na=False)]
    bulk_n = int(bulk_rows["total_customers"].sum()) if not bulk_rows.empty else 0
    bulk_aov = float(bulk_rows["aov"].iloc[0]) if not bulk_rows.empty else 0.0

    if role.key == "executive":
        page_sub = "Ringkasan hasil 5 klaster model, arah kebijakan tiap klaster, dan persetujuan strategi pemasaran."
        insight_kicker = "Wawasan Strategis Klaster"
        insight_title = "Prioritas alokasi anggaran berdasarkan hasil pengelompokan 5 klaster pelanggan"
        insight_highlights = [
            f"{top_rev_name} menyumbang {top_rev_share:.1f}% omzet dari {top_rev_cust_share:.1f}% pelanggan sehingga menjadi prioritas retensi VIP tanpa diskon margin besar.",
            f"Pembeli Partai Besar ({format_int(bulk_n)} pelanggan) mencatat AOV tinggi ({format_brl(bulk_aov)}) dan paling layak didorong ke pembelian kedua lewat voucher bundling.",
            f"Pelanggan Kurang Puas ({format_int(dissat_n)} pelanggan) mengalami keterlambatan {dissat_late:.1f}% sehingga perlu pemulihan layanan, bukan iklan reguler.",
        ]
    else:
        page_sub = "Pahami karakter 5 klaster hasil model, arah strateginya, prediksi pelanggan baru, lalu susun pengajuan kampanye."
        insight_kicker = "Wawasan Hasil Model Segmentasi"
        insight_title = f"{len(seg_df)} klaster pelanggan terbentuk dengan perbedaan nilai belanja, jumlah barang, dan kepuasan yang jelas"
        insight_highlights = [
            f"{top_rev_name} menghasilkan {top_rev_share:.1f}% total omzet dari {top_rev_cust_share:.1f}% pelanggan dan menjadi tulang punggung program retensi.",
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
        # Eksekutif: Profil & Arah 5 Klaster -> Pemisah Tegas -> Persetujuan Strategi Pemasaran (collapsible)
        _render_executive_cluster_overview(seg_df=seg_df, kpis=kpis)

        pending_n = int((strategies_df["status"] == "Menunggu Persetujuan").sum()) if not strategies_df.empty else 0
        approved_n = int((strategies_df["status"] == "Disetujui").sum()) if not strategies_df.empty else 0
        total_prog = len(strategies_df)

        st.html("<div style='margin:16px 0 6px 0;border-top:2px solid #D1D5DB;'></div>")
        with st.container(key="card_exec_approval_collapsible"):
            with st.expander(
                f"Persetujuan Strategi Pemasaran ({pending_n} Menunggu | {approved_n} Disetujui)",
                expanded=False,
            ):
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
