"""Palet warna Light Mode (referensi desain), CSS global, dan helper styling Plotly."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

# Palet utama Light Mode (R-29: 2 inti + 1 aksen + status semantik)
BG_CANVAS = "#F3F4F8"
BG_SURFACE = "#FFFFFF"
BG_SUBTLE = "#F8FAFC"
BORDER_COLOR = "#E5E7EB"
INK_PRIMARY = "#111827"
INK_SECONDARY = "#4B5563"
INK_MUTED = "#6B7280"

PRIMARY_BLUE = "#2563EB"
PRIMARY_BLUE_SOFT = "#EFF6FF"
PRIMARY_BLUE_MID = "#93C5FD"

STATUS_GREEN = "#059669"
STATUS_GREEN_BG = "#ECFDF5"
STATUS_AMBER = "#B45309"
STATUS_AMBER_BG = "#FFFBEB"
STATUS_RED = "#DC2626"
STATUS_RED_BG = "#FEF2F2"

# Palet konsisten untuk 5 Persona Champion Model (CRISP-DM)
SEGMENT_COLORS = {
    "1. High-Value Bulk Buyers (Multi-Item)": "#2563EB",
    "2. High-Value Satisfied Spenders": "#0F766E",
    "3. Recent Active Regulars (Promising)": "#60A5FA",
    "4. Hibernating / Dormant Value Buyers": "#94A3B8",
    "5. Dissatisfied / At-Risk Service Recovery": "#DC2626",
}

SEGMENT_SHORT_LABELS = {
    "1. High-Value Bulk Buyers (Multi-Item)": "1. Bulk Buyers",
    "2. High-Value Satisfied Spenders": "2. High-Value Satisfied",
    "3. Recent Active Regulars (Promising)": "3. Recent Active",
    "4. Hibernating / Dormant Value Buyers": "4. Hibernating",
    "5. Dissatisfied / At-Risk Service Recovery": "5. Dissatisfied",
}

SEGMENT_BUSINESS_LABELS = {
    "1. High-Value Bulk Buyers (Multi-Item)": "Pembeli Partai Besar",
    "2. High-Value Satisfied Spenders": "Pelanggan Bernilai Tinggi",
    "3. Recent Active Regulars (Promising)": "Pelanggan Aktif Baru",
    "4. Hibernating / Dormant Value Buyers": "Pelanggan Pasif Lama",
    "5. Dissatisfied / At-Risk Service Recovery": "Pelanggan Kurang Puas",
}

STATUS_STYLES = {
    "Menunggu Persetujuan": (STATUS_AMBER, STATUS_AMBER_BG),
    "Disetujui": (PRIMARY_BLUE, PRIMARY_BLUE_SOFT),
    "Perlu Revisi": (STATUS_RED, STATUS_RED_BG),
    "Sedang Berjalan": (STATUS_AMBER, STATUS_AMBER_BG),
    "Selesai": (STATUS_GREEN, STATUS_GREEN_BG),
    "SUCCESS": (STATUS_GREEN, STATUS_GREEN_BG),
}


def format_brl(value: float) -> str:
    return f"R$ {value:,.2f}"


def format_compact_brl(value: float) -> str:
    abs_val = abs(value)
    if abs_val >= 1_000_000:
        return f"R$ {value / 1_000_000:.2f}M"
    if abs_val >= 1_000:
        return f"R$ {value / 1_000:.1f}K"
    return f"R$ {value:,.0f}"


def format_int(value: float | int) -> str:
    return f"{int(round(value)):,}"


def short_segment_name(persona: str) -> str:
    return SEGMENT_SHORT_LABELS.get(persona, persona)


def business_segment_name(persona: str) -> str:
    """Nama kelompok pelanggan dalam bahasa bisnis yang ramah untuk Eksekutif & Pemasaran."""
    return SEGMENT_BUSINESS_LABELS.get(persona, persona)


def inject_theme_css() -> None:
    """Menyuntikkan CSS Light Mode bersih sesuai referensi visual & standar aksesibilitas."""
    st.markdown(
        f"""<style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {INK_PRIMARY};
            font-variant-numeric: tabular-nums;
        }}

        .stApp {{
            background-color: {BG_CANVAS};
            color: {INK_PRIMARY};
        }}

        /* Sembunyikan hanya tombol Deploy & menu kanan atas agar tombol buka sidebar di kiri tetap muncul */
        [data-testid="stToolbarActions"],
        [data-testid="stAppDeployButton"],
        [data-testid="stMainMenu"],
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"] {{
            display: none !important;
        }}

        [data-testid="stHeader"],
        [data-testid="stToolbar"] {{
            background: transparent !important;
            pointer-events: none !important;
            z-index: 1000002 !important;
        }}

        [data-testid="stHeader"] {{
            height: 2.75rem !important;
            min-height: 2.75rem !important;
            overflow: visible !important;
        }}

        [data-testid="stExpandSidebarButton"],
        [data-testid="collapsedControl"],
        [data-testid="stExpandSidebarButton"] button,
        [data-testid="collapsedControl"] button {{
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            visibility: visible !important;
            pointer-events: auto !important;
            z-index: 1000003 !important;
        }}

        /* Hilangkan celah kosong di atas halaman akibat blok <style> */
        div[data-testid="stElementContainer"]:has(style) {{
            display: none !important;
            margin: 0 !important;
            padding: 0 !important;
        }}

        .block-container,
        [data-testid="stMainBlockContainer"] {{
            padding: 0 1.25rem 1.25rem 1.25rem !important;
            max-width: 100% !important;
            width: 100% !important;
        }}

        /* Ritme jarak vertikal proporsional tanpa celah ganda */
        [data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] {{
            gap: 0.7rem !important;
        }}

        [class*="st-key-card_"] [data-testid="stVerticalBlock"],
        [data-baseweb="tab-panel"] [data-testid="stVerticalBlock"] {{
            gap: 0.55rem !important;
        }}

        /* Samakan tinggi seluruh KPI card dan container card yang sejajar dalam st.columns */
        [data-testid="stHorizontalBlock"]:has(.kpi-card),
        [data-testid="stHorizontalBlock"]:has(.insight-card-blue),
        [data-testid="stHorizontalBlock"]:has(.surface-card),
        [data-testid="stHorizontalBlock"]:has([class*="st-key-card_"]) {{
            align-items: stretch !important;
        }}

        [data-testid="stHorizontalBlock"]:has(.kpi-card) > [data-testid="stColumn"],
        [data-testid="stHorizontalBlock"]:has(.insight-card-blue) > [data-testid="stColumn"],
        [data-testid="stHorizontalBlock"]:has(.surface-card) > [data-testid="stColumn"],
        [data-testid="stHorizontalBlock"]:has([class*="st-key-card_"]) > [data-testid="stColumn"],
        [data-testid="stHorizontalBlock"]:has(.kpi-card) > [data-testid="column"],
        [data-testid="stHorizontalBlock"]:has(.insight-card-blue) > [data-testid="column"],
        [data-testid="stHorizontalBlock"]:has(.surface-card) > [data-testid="column"],
        [data-testid="stHorizontalBlock"]:has([class*="st-key-card_"]) > [data-testid="column"] {{
            display: flex !important;
            flex-direction: column !important;
        }}

        [data-testid="stHorizontalBlock"]:has(.kpi-card) > [data-testid="stColumn"] > div,
        [data-testid="stHorizontalBlock"]:has(.insight-card-blue) > [data-testid="stColumn"] > div,
        [data-testid="stHorizontalBlock"]:has(.surface-card) > [data-testid="stColumn"] > div,
        [data-testid="stHorizontalBlock"]:has([class*="st-key-card_"]) > [data-testid="stColumn"] > div,
        [data-testid="stHorizontalBlock"]:has(.kpi-card) > [data-testid="stColumn"] [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"]:has(.insight-card-blue) > [data-testid="stColumn"] [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"]:has(.surface-card) > [data-testid="stColumn"] [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"]:has([class*="st-key-card_"]) > [data-testid="stColumn"] [data-testid="stVerticalBlock"] {{
            flex: 1 1 auto !important;
            height: 100% !important;
        }}

        [data-testid="stHorizontalBlock"] [data-testid="stElementContainer"]:has(.kpi-card),
        [data-testid="stHorizontalBlock"] [data-testid="stElementContainer"]:has(.insight-card-blue),
        [data-testid="stHorizontalBlock"] [data-testid="stElementContainer"]:has(.surface-card),
        [data-testid="stHorizontalBlock"] [data-testid="stHtml"]:has(.kpi-card),
        [data-testid="stHorizontalBlock"] [data-testid="stHtml"]:has(.insight-card-blue),
        [data-testid="stHorizontalBlock"] [data-testid="stHtml"]:has(.surface-card),
        [data-testid="stHorizontalBlock"] [class*="st-key-card_"] {{
            flex: 1 1 auto !important;
            height: 100% !important;
            display: flex !important;
            flex-direction: column !important;
        }}

        /* Pastikan area konten utama otomatis melebar 100% saat sidebar ditutup */
        [data-testid="stMain"],
        section.main {{
            flex: 1 1 auto !important;
            width: 100% !important;
            max-width: 100% !important;
            overflow-x: hidden !important;
        }}

        /* Sidebar putih bersih khusus menu navigasi (responsif saat dibuka & ditutup) */
        [data-testid="stSidebar"] {{
            background-color: {BG_SURFACE};
            border-right: 1px solid {BORDER_COLOR};
            z-index: 1000001;
        }}

        [data-testid="stSidebar"][aria-expanded="true"] {{
            min-width: 225px !important;
            max-width: 245px !important;
        }}

        [data-testid="stSidebar"][aria-expanded="false"] {{
            min-width: 0px !important;
            max-width: 0px !important;
            width: 0px !important;
            border-right: none !important;
        }}

        [data-testid="stSidebarHeader"] {{
            padding: 0.65rem 0.85rem 0 0.85rem !important;
            margin-bottom: 0 !important;
            height: 2.6rem !important;
            min-height: 2.6rem !important;
        }}

        [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
            padding-top: 0 !important;
            margin-top: -1.85rem !important;
        }}

        .sidebar-brand {{
            padding: 0 2.2rem 0.75rem 0;
            border-bottom: 1px solid {BORDER_COLOR};
            margin-bottom: 0.65rem;
        }}

        /* Styling tombol menu navigasi di sidebar (rata kiri penuh & aktif biru lembut seperti referensi) */
        [data-testid="stSidebar"] [class*="st-key-nav_item_"] button {{
            display: flex !important;
            justify-content: flex-start !important;
            align-items: center !important;
            text-align: left !important;
            width: 100% !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 0.52rem 0.85rem !important;
            min-height: 40px !important;
            background-color: transparent !important;
            color: {INK_SECONDARY} !important;
            font-weight: 500 !important;
            box-shadow: none !important;
        }}

        [data-testid="stSidebar"] [class*="st-key-nav_item_"] button > div,
        [data-testid="stSidebar"] [class*="st-key-nav_item_"] button p {{
            width: 100% !important;
            text-align: left !important;
            justify-content: flex-start !important;
            margin: 0 !important;
        }}

        [data-testid="stSidebar"] [class*="st-key-nav_item_"] button:hover {{
            background-color: #F3F4F8 !important;
            color: {INK_PRIMARY} !important;
        }}

        [data-testid="stSidebar"] [class*="st-key-nav_item_active_"] button {{
            background-color: {PRIMARY_BLUE_SOFT} !important;
            color: {INK_PRIMARY} !important;
            font-weight: 700 !important;
        }}

        /* Topbar putih penuh menempel 100% atas, kiri, dan kanan */
        [class*="st-key-topbar_header"] {{
            position: sticky !important;
            top: 0 !important;
            z-index: 999 !important;
            background-color: {BG_SURFACE} !important;
            border-bottom: 1px solid {BORDER_COLOR} !important;
            border-radius: 0 !important;
            padding: 0.45rem 1.25rem 0.45rem 3.0rem !important;
            margin: 0 -1.25rem 0.25rem -1.25rem !important;
            width: calc(100% + 2.5rem) !important;
            max-width: none !important;
            box-shadow: 0 1px 2px rgba(17, 24, 39, 0.03) !important;
        }}

        .topbar-period {{
            font-size: 0.84rem;
            font-weight: 500;
            color: {INK_MUTED};
            display: inline-flex;
            align-items: center;
            gap: 8px;
        }}

        .topbar-role-pill {{
            display: flex;
            align-items: center;
            justify-content: flex-end;
            gap: 10px;
        }}

        .page-title-block {{
            margin: 0 0 2px 0;
        }}

        .page-title-main {{
            font-size: 1.55rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            color: {INK_PRIMARY};
            margin: 0 0 3px 0;
            line-height: 1.2;
        }}

        .page-title-sub {{
            font-size: 0.86rem;
            color: {INK_MUTED};
            margin: 0;
        }}

        [data-testid="stSidebar"] * {{
            color: {INK_PRIMARY};
        }}

        /* Interaktif affordance (R-39) & focus indicator jelas (R-32) */
        button, [role="button"], [role="tab"], select, a[href], label[for] {{
            cursor: pointer;
        }}

        button:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible, [role="tab"]:focus-visible {{
            outline: 2px solid {PRIMARY_BLUE} !important;
            outline-offset: 2px !important;
        }}

        /* Tombol utama */
        .stButton > button[kind="primary"], .stFormSubmitButton > button {{
            background-color: {PRIMARY_BLUE};
            color: #FFFFFF;
            border: 1px solid {PRIMARY_BLUE};
            border-radius: 10px;
            font-weight: 600;
            min-height: 44px;
            padding: 0.45rem 1.1rem;
        }}

        .stButton > button[kind="primary"]:hover, .stFormSubmitButton > button:hover {{
            background-color: #1D4ED8;
            border-color: #1D4ED8;
            color: #FFFFFF;
        }}

        .stButton > button[kind="secondary"], .stDownloadButton > button {{
            background-color: {BG_SURFACE};
            color: {INK_PRIMARY};
            border: 1px solid {BORDER_COLOR};
            border-radius: 10px;
            font-weight: 600;
            min-height: 44px;
            padding: 0.45rem 1rem;
        }}

        .stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {{
            border-color: {PRIMARY_BLUE};
            color: {PRIMARY_BLUE};
            background-color: {PRIMARY_BLUE_SOFT};
        }}

        /* Tabs rapi */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 6px;
            background-color: {BG_SURFACE};
            padding: 4px;
            border-radius: 11px;
            border: 1px solid {BORDER_COLOR};
            width: fit-content;
            flex-wrap: wrap;
        }}

        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px;
            padding: 6px 14px;
            font-weight: 600;
            color: {INK_SECONDARY};
            min-height: 36px;
        }}

        .stTabs [data-baseweb="tab-panel"] {{
            padding-top: 0.65rem !important;
        }}

        .stTabs [aria-selected="true"] {{
            background-color: {PRIMARY_BLUE_SOFT} !important;
            color: {PRIMARY_BLUE} !important;
        }}

        .stTabs [data-baseweb="tab-highlight"] {{
            display: none;
        }}

        /* Kartu putih solid untuk seluruh container section (kompatibel Streamlit 1.38 - 1.53+) */
        [data-testid="stVerticalBlockBorderWrapper"],
        [class*="st-key-card_"] {{
            background-color: {BG_SURFACE} !important;
            border: 1px solid {BORDER_COLOR} !important;
            border-radius: 14px !important;
            padding: 14px 16px !important;
            box-shadow: 0 1px 2px rgba(17, 24, 39, 0.03);
        }}

        [class*="st-key-card_"] [data-testid="stVerticalBlockBorderWrapper"] {{
            border: none !important;
            padding: 0 !important;
            box-shadow: none !important;
        }}

        /* Komponen kartu kustom */
        .role-header-wrap {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 16px;
            margin-bottom: 1.25rem;
            padding-bottom: 1rem;
            border-bottom: 1px solid {BORDER_COLOR};
        }}

        .role-greeting {{
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            color: {INK_PRIMARY};
            margin: 0 0 4px 0;
            line-height: 1.2;
        }}

        .role-subtitle {{
            font-size: 0.94rem;
            color: {INK_MUTED};
            margin: 0;
            max-width: 720px;
        }}

        .header-meta-group {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 10px;
        }}

        .meta-chip {{
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_COLOR};
            border-radius: 999px;
            padding: 8px 14px;
            font-size: 0.82rem;
            font-weight: 600;
            color: {INK_SECONDARY};
            white-space: nowrap;
        }}

        .role-avatar-badge {{
            display: inline-flex;
            align-items: center;
            gap: 10px;
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_COLOR};
            border-radius: 999px;
            padding: 5px 14px 5px 6px;
        }}

        .role-avatar-circle {{
            width: 32px;
            height: 32px;
            border-radius: 999px;
            background-color: {PRIMARY_BLUE};
            color: #FFFFFF;
            font-size: 0.78rem;
            font-weight: 700;
            display: inline-flex;
            align-items: center;
            justify-content: center;
        }}

        .role-avatar-text {{
            display: flex;
            flex-direction: column;
            line-height: 1.15;
        }}

        .role-avatar-name {{
            font-size: 0.82rem;
            font-weight: 700;
            color: {INK_PRIMARY};
        }}

        .role-avatar-level {{
            font-size: 0.72rem;
            color: {INK_MUTED};
        }}

        .surface-card {{
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_COLOR};
            border-radius: 14px;
            padding: 13px 16px;
            height: 100%;
        }}

        .insight-card-blue {{
            background-color: #F3F7FF;
            border: 1px solid #DBEAFE;
            border-radius: 14px;
            padding: 13px 16px;
            height: 100%;
        }}

        .card-kicker {{
            font-size: 0.76rem;
            font-weight: 700;
            color: {PRIMARY_BLUE};
            margin-bottom: 4px;
        }}

        .card-title {{
            font-size: 0.98rem;
            font-weight: 700;
            color: {INK_PRIMARY};
            margin: 0 0 6px 0;
            line-height: 1.3;
        }}

        .card-body {{
            font-size: 0.87rem;
            color: {INK_SECONDARY};
            line-height: 1.5;
            margin: 0;
        }}

        .kpi-card {{
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_COLOR};
            border-radius: 13px;
            padding: 12px 14px;
            min-height: 112px;
            height: 100%;
            box-sizing: border-box;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: 0 1px 2px rgba(17, 24, 39, 0.02);
        }}

        .kpi-label {{
            font-size: 0.76rem;
            font-weight: 600;
            color: {INK_MUTED};
            margin-bottom: 4px;
        }}

        .kpi-value {{
            font-size: 1.28rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: {INK_PRIMARY};
            line-height: 1.2;
        }}

        .kpi-footer {{
            margin-top: 6px;
            display: flex;
            align-items: center;
            justify-content: flex-start;
            gap: 6px;
            flex-wrap: wrap;
        }}

        .delta-pill {{
            display: inline-block;
            border-radius: 999px;
            padding: 2px 9px;
            font-size: 0.73rem;
            font-weight: 700;
        }}

        .kpi-sub {{
            font-size: 0.73rem;
            color: {INK_MUTED};
        }}

        .status-pill {{
            display: inline-block;
            border-radius: 999px;
            padding: 4px 11px;
            font-size: 0.76rem;
            font-weight: 700;
            white-space: nowrap;
        }}

        .section-heading {{
            font-size: 1.02rem;
            font-weight: 700;
            color: {INK_PRIMARY};
            margin: 0 0 2px 0;
        }}

        .section-caption {{
            font-size: 0.81rem;
            color: {INK_MUTED};
            margin: 0 0 2px 0;
        }}

        .sidebar-brand-title {{
            font-size: 1.15rem;
            font-weight: 800;
            color: {INK_PRIMARY};
            letter-spacing: -0.02em;
        }}

        .sidebar-brand-sub {{
            font-size: 0.76rem;
            color: {INK_MUTED};
            margin-top: 2px;
        }}

        div[data-testid="stDataFrame"] {{
            border: 1px solid {BORDER_COLOR};
            border-radius: 12px;
            overflow: hidden;
        }}

        @media (max-width: 768px) {{
            .block-container,
            [data-testid="stMainBlockContainer"] {{
                padding: 0 0.85rem 1rem 0.85rem !important;
            }}
            [class*="st-key-topbar_header"] {{
                padding: 0.45rem 0.85rem 0.45rem 2.85rem !important;
                margin: 0 -0.85rem 0.25rem -0.85rem !important;
                width: calc(100% + 1.7rem) !important;
            }}
            .role-greeting {{
                font-size: 1.38rem;
            }}
            .kpi-value {{
                font-size: 1.24rem;
            }}
        }}
        </style>""",
        unsafe_allow_html=True,
    )


def style_fig(
    fig: go.Figure,
    height: int = 330,
    show_legend: bool = True,
    margin_top: int | None = None,
) -> go.Figure:
    """Menerapkan tata letak Plotly Light Mode yang seragam dan mudah dibaca."""
    resolved_top = margin_top if margin_top is not None else (24 if show_legend else 8)
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color=INK_PRIMARY, size=12),
        margin=dict(l=6, r=10, t=resolved_top, b=8),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11, color=INK_SECONDARY),
        ),
        hoverlabel=dict(
            bgcolor=BG_SURFACE,
            bordercolor=BORDER_COLOR,
            align="left",
            font=dict(family="Plus Jakarta Sans, sans-serif", color=INK_PRIMARY, size=12),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=BORDER_COLOR,
        tickfont=dict(color=INK_MUTED, size=11),
        title_font=dict(color=INK_SECONDARY, size=12),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#EDF0F5",
        zerolinecolor="#E5E7EB",
        linecolor="rgba(0,0,0,0)",
        tickfont=dict(color=INK_MUTED, size=11),
        title_font=dict(color=INK_SECONDARY, size=12),
    )
    return fig
