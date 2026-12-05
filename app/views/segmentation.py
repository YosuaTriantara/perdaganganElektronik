"""Halaman Segmentasi & Strategi Pemasaran (Non-Teknis untuk Eksekutif & Manajer Pemasaran)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from components.batch_scoring import render_batch_scoring_panel
from components.data_loader import (
    load_customers_by_segment,
    load_executive_kpis,
    load_predictor_artifact,
    load_segment_matrix,
)
from components.theme import (
    INK_MUTED,
    INK_PRIMARY,
    PRIMARY_BLUE,
    SEGMENT_COLORS,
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


def _render_business_segment_profiles(seg_df: pd.DataFrame) -> None:
    """Profil 5 kelompok pelanggan dalam bahasa bisnis yang mudah dipahami (tanpa istilah ML)."""
    plot_df = seg_df.copy()
    plot_df["Kelompok"] = plot_df["segment_persona"].map(business_segment_name)
    biz_color_map = {
        business_segment_name(k): v for k, v in SEGMENT_COLORS.items()
    }

    c_left, c_right = st.columns([1.1, 1.0], gap="medium")
    with c_left:
        with st.container(key="card_seg_rev_bar"):
            render_section_header(
                "Total Pendapatan per Kelompok Pelanggan",
                "Menunjukkan kelompok mana yang menjadi sumber omzet terbesar perusahaan.",
            )
            fig_rev = px.bar(
                plot_df.sort_values("total_revenue", ascending=True),
                x="total_revenue",
                y="Kelompok",
                orientation="h",
                color="Kelompok",
                color_discrete_map=biz_color_map,
                labels={"total_revenue": "Total Pendapatan (R$)", "Kelompok": ""},
                hover_data={"total_customers": ":,", "revenue_share_pct": ":.1f", "aov": ":.2f"},
            )
            st.plotly_chart(style_fig(fig_rev, height=320, show_legend=False), width="stretch")

    with c_right:
        with st.container(key="card_seg_aov_sat"):
            render_section_header(
                "Nilai Belanja vs Kepuasan Pelanggan",
                "Ukuran lingkaran menunjukkan jumlah pelanggan pada tiap kelompok.",
            )
            fig_sc = px.scatter(
                plot_df,
                x="aov",
                y="avg_review_score",
                size="total_customers",
                color="Kelompok",
                color_discrete_map=biz_color_map,
                labels={
                    "aov": "Rata-Rata Belanja per Pesanan (R$)",
                    "avg_review_score": "Skor Kepuasan (1-5)",
                    "Kelompok": "Kelompok",
                },
                hover_data={"total_customers": ":,", "late_rate_pct": ":.1f"},
            )
            st.plotly_chart(style_fig(fig_sc, height=320, show_legend=False), width="stretch")

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    with st.container(key="card_seg_table"):
        render_section_header(
            "Ringkasan Karakteristik & Arah Pendekatan 5 Kelompok Pelanggan",
            "Gunakan profil ini sebagai dasar penentuan besaran diskon, voucher, dan prioritas kampanye.",
        )
        display_df = plot_df[
            [
                "Kelompok",
                "total_customers",
                "customer_share_pct",
                "total_revenue",
                "revenue_share_pct",
                "aov",
                "avg_review_score",
                "strategic_objective",
                "recommended_action",
            ]
        ].rename(
            columns={
                "Kelompok": "Kelompok Pelanggan",
                "total_customers": "Jumlah Pelanggan",
                "customer_share_pct": "Porsi Pelanggan (%)",
                "total_revenue": "Total Pendapatan (R$)",
                "revenue_share_pct": "Porsi Omzet (%)",
                "aov": "Rata-Rata Belanja (R$)",
                "avg_review_score": "Kepuasan (1-5)",
                "strategic_objective": "Fokus Strategi",
                "recommended_action": "Rekomendasi Pendekatan",
            }
        )
        st.dataframe(display_df, width="stretch", hide_index=True)


def _render_strategy_workflow(role: RoleConfig, seg_df: pd.DataFrame) -> None:
    strategies_df = list_marketing_strategies()
    seg_list = seg_df["segment_persona"].tolist()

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

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # Form Pengajuan Strategi (khusus Manajer Pemasaran & Admin)
    if role.can_propose_strategy:
        with st.container(key="card_propose_wrapper"):
            with st.expander("Ajukan Strategi Pemasaran Baru ke Eksekutif", expanded=False):
                with st.form("propose_strategy_form", clear_on_submit=True):
                    p1, p2 = st.columns([1.2, 1.0])
                    prop_seg = p1.selectbox(
                        "Target Kelompok Pelanggan",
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

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    status_options = ["Semua Status", "Menunggu Persetujuan", "Disetujui", "Perlu Revisi", "Sedang Berjalan", "Selesai"]
    default_status_idx = 1 if role.key == "executive" else 0
    sel_status = st.selectbox("Tampilkan Status Pengajuan", status_options, index=default_status_idx)

    filtered = strategies_df if sel_status == "Semua Status" else strategies_df[strategies_df["status"] == sel_status]
    if filtered.empty:
        render_empty_state("Tidak Ada Pengajuan pada Status Ini", "Ubah filter status di atas untuk melihat daftar program lainnya.")
    else:
        for _, row in filtered.iterrows():
            sid = int(row["strategy_id"])
            seg_color = SEGMENT_COLORS.get(str(row["segment_persona"]), PRIMARY_BLUE)
            biz_seg = business_segment_name(str(row["segment_persona"]))

            with st.container(key=f"card_strat_item_{sid}"):
                st.html(
                    f"<div style='display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap;margin-bottom:8px;'>"
                    f"<div>"
                    f"<div style='font-size:0.78rem;font-weight:700;color:{seg_color};'>{biz_seg}</div>"
                    f"<div style='font-size:1.05rem;font-weight:700;color:{INK_PRIMARY};margin-top:2px;'>#{sid} | {row['title']}</div>"
                    f"</div>"
                    f"<div>{status_pill_html(str(row['status']))}</div>"
                    f"</div>"
                    f"<div style='font-size:0.89rem;color:#374151;margin-bottom:8px;line-height:1.5;'>"
                    f"<b>Tujuan:</b> {row['objective']}<br/>"
                    f"<b>Rencana Pelaksanaan:</b> {row['action_plan']}"
                    f"</div>"
                    f"<div style='display:flex;flex-wrap:wrap;gap:16px;font-size:0.82rem;color:{INK_MUTED};margin-bottom:8px;'>"
                    f"<span><b>Diskon:</b> {row['discount_pct']:.1f}%</span>"
                    f"<span><b>Min. Belanja:</b> R$ {row['min_spend_brl']:,.2f}</span>"
                    f"<span><b>Diajukan oleh:</b> {row['proposed_by']}</span>"
                    f"<span><b>Diperbarui:</b> {row['updated_at']} UTC</span>"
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

            st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    if role.can_export_crm:
        with st.container(key="card_export_crm"):
            render_section_header(
                "Unduh Daftar Target Pelanggan untuk Kampanye",
                "Pilih kelompok pelanggan untuk mengunduh daftar sasaran kampanye (diurutkan dari nilai belanja tertinggi).",
            )
            e1, e2 = st.columns([2.0, 1.0])
            export_seg = e1.selectbox(
                "Pilih Kelompok Target",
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

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    if input_mode == "Input Manual (1 Pelanggan)":
        col_form, col_result = st.columns([1.0, 1.25], gap="medium")
        with col_form:
            with st.container(key="card_pred_form"):
                render_section_header(
                    "Cek Kelompok untuk 1 Pelanggan Baru",
                    f"Menggunakan Champion Model {artifact.model_display_name} ({len(artifact.feature_cols)} fitur aktif).",
                )
                input_values = {}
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
                    predict_clicked = st.form_submit_button("Lihat Hasil Kelompok", type="primary")

        if predict_clicked or "last_single_pred" not in st.session_state:
            st.session_state["last_single_pred"] = predict_single_customer(
                features=input_values,
                artifact=artifact,
            )

        pred = st.session_state["last_single_pred"]
        with col_result:
            with st.container(key="card_pred_result"):
                seg_color = SEGMENT_COLORS.get(pred["segment_persona"], PRIMARY_BLUE)
                biz_label = business_segment_name(pred["segment_persona"])
                st.html(
                    f"<div style='margin-bottom:10px;'>"
                    f"<div style='font-size:0.8rem;font-weight:700;color:{INK_MUTED};'>Kelompok Pelanggan Terdekat</div>"
                    f"<div style='font-size:1.45rem;font-weight:800;color:{seg_color};margin-top:4px;'>{biz_label}</div>"
                    f"<div style='font-size:0.89rem;color:#374151;margin-top:8px;line-height:1.5;'>"
                    f"<b>Fokus Strategi:</b> {pred['strategic_objective']}<br/>"
                    f"<b>Saran Pendekatan:</b> {pred['recommended_action']}"
                    f"</div>"
                    f"</div>"
                )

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
                    labels={"relative_affinity_pct": "Tingkat Kecocokan (%)", "Kelompok": ""},
                )
                st.plotly_chart(style_fig(fig_prox, height=240, show_legend=False), width="stretch")

                if len(dist_df) > 1:
                    next_biz = business_segment_name(str(dist_df.iloc[1]["segment_persona"]))
                    st.caption(f"Alternatif kelompok terdekat berikutnya: {next_biz}.")
    else:
        render_batch_scoring_panel(
            artifact=artifact,
            key_prefix="seg_batch",
            actor_label=role.label,
            use_business_labels=True,
        )

        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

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
                batch_res["Kelompok Pelanggan"] = batch_res["segment_persona"].map(business_segment_name)
                seg_counts = batch_res["Kelompok Pelanggan"].value_counts().reset_index()
                seg_counts.columns = ["Kelompok", "Jumlah Pelanggan"]
                biz_color_map = {business_segment_name(k): v for k, v in SEGMENT_COLORS.items()}
                fig_b = px.bar(
                    seg_counts,
                    x="Kelompok",
                    y="Jumlah Pelanggan",
                    color="Kelompok",
                    color_discrete_map=biz_color_map,
                )
                st.plotly_chart(style_fig(fig_b, height=250, show_legend=False), width="stretch")
                st.dataframe(
                    batch_res[["customer_ref", "monetary", "avg_basket_size", "avg_review_score", "Kelompok Pelanggan", "recommended_action"]].rename(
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

    if role.key == "executive":
        page_sub = "Tinjau pengajuan strategi pemasaran, sesuaikan besaran diskon atau syarat belanja, serta lihat ringkasan 5 kelompok pelanggan."
        insight_kicker = "Keputusan Strategi Pemasaran"
        insight_title = "Fokus persetujuan anggaran promo berdasarkan karakter tiap kelompok pelanggan"
        insight_sum = (
            "Daripada memberikan diskon seragam ke semua pembeli, Anda dapat menyesuaikan besaran diskon pada tiap pengajuan "
            "agar anggaran terserap optimal pada kelompok berpotensi tinggi."
        )
    else:
        dissat_n = int(
            seg_df.loc[seg_df["segment_persona"].str.contains("Dissatisfied", na=False), "total_customers"].sum()
        )
        bulk_n = int(
            seg_df.loc[seg_df["segment_persona"].str.contains("Bulk", na=False), "total_customers"].sum()
        )
        page_sub = "Lihat hasil pengelompokan pelanggan, ajukan strategi kampanye ke Eksekutif, dan unduh daftar target pelanggan."
        insight_kicker = "Hasil Pengelompokan Pelanggan"
        insight_title = f"{len(seg_df)} kelompok pelanggan dengan kebutuhan pendekatan yang berbeda"
        insight_sum = (
            f"Pelanggan terbagi menjadi {len(seg_df)} kelompok utama dari Champion Model, termasuk "
            f"{format_int(dissat_n)} Pelanggan Kurang Puas yang sebaiknya tidak diberi iklan massal serta "
            f"{format_int(bulk_n)} Pembeli Partai Besar yang sangat potensial didorong ke pembelian berikutnya."
        )

    render_role_header(
        role=role,
        page_title=PAGE_TITLES["segmentation"],
        page_subtitle=page_sub,
        order_count_label=f"{format_int(kpis['total_customers'])} Pelanggan",
    )

    render_insight_card(
        kicker=insight_kicker,
        title=insight_title,
        summary=insight_sum,
    )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    if role.can_predict:
        tab_prof, tab_strat, tab_pred = st.tabs(
            [
                "Profil 5 Kelompok Pelanggan",
                "Pengajuan & Eksekusi Strategi",
                "Cek Pelanggan Baru",
            ]
        )
        with tab_prof:
            _render_business_segment_profiles(seg_df)
        with tab_strat:
            _render_strategy_workflow(role, seg_df)
        with tab_pred:
            _render_prediction_tab(role)
    else:
        tab_strat, tab_prof = st.tabs(
            [
                "Persetujuan Pengajuan Strategi",
                "Ringkasan 5 Kelompok Pelanggan",
            ]
        )
        with tab_strat:
            _render_strategy_workflow(role, seg_df)
        with tab_prof:
            _render_business_segment_profiles(seg_df)
