"""Dataset inventory card component."""
from __future__ import annotations

import streamlit as st


def render_dataset_card(ds: dict) -> None:
    """Render a styled HTML card for one dataset entry."""
    status = ds.get("status", "unknown").lower()
    accent = "#34D87E" if status == "active" else "#5EADF5"

    tags_html = "".join(
        f'<span style="background:#1C2438;border:1px solid #2B3A55;border-radius:4px;'
        f'padding:2px 8px;font-size:11px;color:#7A90B4;margin-right:4px;">{t}</span>'
        for t in ds.get("tags", [])
    )

    stat_parts: list[str] = []
    for key in ("clips", "frames", "deliveries", "matches"):
        if key in ds:
            stat_parts.append(
                f"<b style='color:#DDE8F8'>{ds[key]:,}</b>&nbsp;{key}"
            )
    stats_html = "&nbsp;&nbsp;·&nbsp;&nbsp;".join(stat_parts)

    st.markdown(
        f'<div style="background:#141928;border:1px solid #2B3A55;border-radius:10px;'
        f'padding:16px;margin-bottom:12px;border-top:3px solid {accent};">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
        f'<span style="font-family:Rajdhani,sans-serif;font-size:20px;font-weight:700;'
        f'color:#DDE8F8;">{ds["name"]}</span>'
        f'<span style="background:{accent}22;color:{accent};border-radius:12px;'
        f'padding:2px 10px;font-size:11px;font-weight:600;border:1px solid {accent}55;">'
        f'{status.upper()}</span></div>'
        f'<p style="color:#7A90B4;font-size:13px;margin:0 0 10px 0;'
        f'overflow:hidden;display:-webkit-box;-webkit-line-clamp:2;'
        f'-webkit-box-orient:vertical;">{ds.get("description","")}</p>'
        f'<div style="margin-bottom:8px;">{tags_html}</div>'
        f'<div style="font-size:12px;color:#7A90B4;">{stats_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
