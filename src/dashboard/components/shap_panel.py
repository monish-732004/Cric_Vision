"""SHAP feature importance bar chart panel."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from theme import PITCH, BALL


def render_shap_panel(
    shap_values: list[float],
    feature_names: list[str],
    top_n: int = 10,
) -> None:
    """Horizontal bar chart of top-N SHAP values.

    Positive SHAP → --pitch (green); negative → --ball (red).
    """
    sv = np.array(shap_values, dtype=float)
    fn = list(feature_names)
    if len(sv) == 0:
        st.info("No SHAP values available.")
        return

    order = np.argsort(np.abs(sv))[::-1][:top_n]
    sv_top = sv[order][::-1]
    fn_top = [fn[i] for i in order][::-1]

    colors = [PITCH if v >= 0 else BALL for v in sv_top]

    fig = go.Figure(go.Bar(
        x=sv_top,
        y=fn_top,
        orientation="h",
        marker_color=colors,
        text=[f"{v:+.3f}" for v in sv_top],
        textposition="outside",
    ))
    fig.add_vline(x=0, line_color="#2B3A55", line_width=1)
    fig.update_layout(
        title="Feature Importance (SHAP)",
        xaxis_title="SHAP Value",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#DDE8F8"),
        height=360,
        margin=dict(l=160, r=60, t=40, b=40),
    )
    st.plotly_chart(fig, width='stretch')
