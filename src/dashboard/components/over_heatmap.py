"""Over-by-over runs heatmap component."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from theme import PITCH, BALL, GOLD


def render_over_heatmap(df: pd.DataFrame) -> None:
    """Render Plotly heatmap of runs per over per innings."""
    if df.empty or "over_number" not in df.columns:
        st.info("No over data available.")
        return

    innings_list = sorted(df["innings"].unique().tolist()) if "innings" in df.columns else [1]
    pivot: list[list[int]] = []
    for inn in innings_list:
        sub = df[df["innings"] == inn] if "innings" in df.columns else df
        runs_by_over = (
            sub.groupby("over_number")["runs"].sum()
            .reindex(range(1, 21), fill_value=0)
        )
        pivot.append(runs_by_over.values.tolist())

    colorscale = [
        [0.0,  "#1B3A2A"],
        [0.4,  PITCH],
        [0.7,  GOLD],
        [1.0,  BALL],
    ]

    fig = go.Figure(go.Heatmap(
        z=pivot,
        x=list(range(1, 21)),
        y=[f"Inn {i}" for i in innings_list],
        colorscale=colorscale,
        showscale=True,
        text=[[str(v) for v in row] for row in pivot],
        texttemplate="%{text}",
        textfont={"size": 11, "color": "#DDE8F8"},
    ))
    fig.update_layout(
        title="Runs Per Over",
        xaxis_title="Over",
        xaxis=dict(tickmode="linear", dtick=1),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#DDE8F8"),
        height=220,
        margin=dict(l=60, r=20, t=40, b=40),
    )
    st.plotly_chart(fig, width='stretch')
