"""Komponen UI reusable untuk seluruh halaman dashboard Olist (menggunakan st.html)."""

from __future__ import annotations

import html
from typing import List, Optional

import streamlit as st

from components.theme import (
    INK_SECONDARY,
    PRIMARY_BLUE,
    PRIMARY_BLUE_SOFT,
    STATUS_AMBER,
    STATUS_AMBER_BG,
    STATUS_GREEN,
    STATUS_GREEN_BG,
    STATUS_RED,
    STATUS_RED_BG,
    STATUS_STYLES,
)
from config.roles import ROLE_ORDER, ROLES, RoleConfig


def _on_header_role_change(widget_key: str) -> None:
    new_role = st.session_state.get(widget_key)
    if new_role in ROLES:
        st.session_state["active_role"] = new_role


def render_role_header(
    role: RoleConfig,
    page_title: Optional[str] = None,
    page_subtitle: Optional[str] = None,
    period_label: str = "Sep 2016 - Agu 2018",
    order_count_label: Optional[str] = None,
) -> None:
    """Topbar putih penuh (periode di kiri, pemilih peran di kanan) diikuti judul halaman di kanvas."""
    title_text = page_title or role.greeting
    subtitle = page_subtitle or role.subtitle

    with st.container(key=f"topbar_header_{role.key}"):
        col_left, col_badge, col_select = st.columns([2.5, 0.25, 1.05], vertical_alignment="center")
        with col_left:
            st.html(f"<div class='topbar-period'>Data periode {html.escape(period_label)}</div>")
        with col_badge:
            st.html(
                f"<div style='display:flex;justify-content:flex-end;'>"
                f"<span class='role-avatar-circle'>{html.escape(role.initials)}</span>"
                f"</div>"
            )
        with col_select:
            role_keys = list(ROLE_ORDER)
            current_idx = role_keys.index(role.key) if role.key in role_keys else 0
            widget_key = f"header_role_select_{role.key}"
            st.selectbox(
                "Peran aktif",
                options=role_keys,
                index=current_idx,
                format_func=lambda k: ROLES[k].label,
                key=widget_key,
                label_visibility="collapsed",
                on_change=_on_header_role_change,
                args=(widget_key,),
            )

    st.html(
        f"<div class='page-title-block'>"
        f"<h1 class='page-title-main'>{html.escape(title_text)}</h1>"
        f"<p class='page-title-sub'>{html.escape(subtitle)}</p>"
        f"</div>"
    )


def render_insight_card(
    kicker: str,
    title: str,
    summary: str = "",
    highlights: Optional[List[str]] = None,
    variant: str = "blue",
) -> None:
    """Kartu ringkasan sorotan halaman menggunakan st.html (bebas parser Markdown)."""
    card_cls = "insight-card-blue" if variant == "blue" else "surface-card"
    parts = [
        f"<div class='{card_cls}'>",
        f"<div class='card-kicker'>{html.escape(kicker)}</div>",
        f"<div class='card-title'>{html.escape(title)}</div>",
    ]
    if summary:
        parts.append(f"<p class='card-body' style='margin-bottom:4px;'>{html.escape(summary)}</p>")
    if highlights:
        for item in highlights:
            parts.append(
                f"<div style='margin-top:5px;color:{INK_SECONDARY};font-size:0.83rem;line-height:1.42;'>"
                f"{html.escape(item)}</div>"
            )
    parts.append("</div>")
    st.html("".join(parts))


def render_kpi_card(
    label: str,
    value: str,
    delta_text: str = "",
    tone: str = "neutral",
    subtext: str = "",
) -> None:
    """Kartu KPI compact dengan pil pembanding menggunakan st.html."""
    tone_map = {
        "positive": (STATUS_GREEN, STATUS_GREEN_BG),
        "negative": (STATUS_RED, STATUS_RED_BG),
        "warning": (STATUS_AMBER, STATUS_AMBER_BG),
        "info": (PRIMARY_BLUE, PRIMARY_BLUE_SOFT),
        "neutral": ("#4B5563", "#F3F4F6"),
    }
    fg, bg = tone_map.get(tone, tone_map["neutral"])
    delta_html = (
        f"<span class='delta-pill' style='color:{fg};background:{bg};'>{html.escape(delta_text)}</span>"
        if delta_text
        else ""
    )
    sub_html = f"<span class='kpi-sub'>{html.escape(subtext)}</span>" if subtext else ""

    st.html(
        f"<div class='kpi-card'>"
        f"<div>"
        f"<div class='kpi-label'>{html.escape(label)}</div>"
        f"<div class='kpi-value'>{html.escape(value)}</div>"
        f"</div>"
        f"<div class='kpi-footer'>{delta_html}{sub_html}</div>"
        f"</div>"
    )


def status_pill_html(status: str) -> str:
    fg, bg = STATUS_STYLES.get(status, ("#4B5563", "#F3F4F6"))
    return f"<span class='status-pill' style='color:{fg};background:{bg};'>{html.escape(status)}</span>"


def render_section_header(title: str, caption: str = "") -> None:
    caption_html = (
        f"<div class='section-caption' style='margin:0 0 2px 0;font-size:0.8rem;'>{html.escape(caption)}</div>"
        if caption
        else ""
    )
    st.html(
        f"<div class='section-heading' style='margin:0 0 2px 0;font-size:0.98rem;'>{html.escape(title)}</div>"
        f"{caption_html}"
    )


def render_empty_state(title: str, message: str) -> None:
    """Empty state informatif ketika filter tidak menghasilkan data (R-27)."""
    st.html(
        f"<div class='surface-card' style='text-align:center;padding:24px 18px;'>"
        f"<div class='card-title' style='margin-bottom:6px;'>{html.escape(title)}</div>"
        f"<p class='card-body'>{html.escape(message)}</p>"
        f"</div>"
    )
