"""KPI card row component."""
from __future__ import annotations

import streamlit as st

_ACCENT = {
    "green": "#34D87E",
    "red":   "#F0614A",
    "blue":  "#5EADF5",
    "gold":  "#F5C842",
}


def render_kpi_row(metrics: list[dict]) -> None:
    """Render a horizontal row of KPI cards.

    Each metric dict: {label, value, delta, delta_dir ("up"/"down"), accent ("green"/"red"/"blue"/"gold")}
    """
    cols = st.columns(len(metrics))
    for col, m in zip(cols, metrics):
        color = _ACCENT.get(m.get("accent", "green"), "#34D87E")
        delta_color = color if m.get("delta_dir") == "up" else "#F0614A"
        with col:
            st.markdown(
                f'<div style="border-top:3px solid {color};background:#141928;'
                f'border:1px solid #2B3A55;border-radius:10px;padding:14px 16px;margin-bottom:8px;">'
                f'<p style="color:#7A90B4;font-size:12px;margin:0 0 4px 0;text-transform:uppercase;'
                f'letter-spacing:0.5px;">{m["label"]}</p>'
                f'<p style="color:#DDE8F8;font-size:24px;font-weight:700;margin:0 0 4px 0;'
                f'font-family:Rajdhani,sans-serif;">{m["value"]}</p>'
                f'<p style="color:{delta_color};font-size:12px;margin:0;">{m.get("delta","")}</p>'
                f'</div>',
                unsafe_allow_html=True,
            )
