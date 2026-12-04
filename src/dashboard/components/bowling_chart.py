"""Bowling analysis chart components."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from theme import PITCH, BALL, SKY, GOLD

_DELIVERY_PALETTE: dict[str, str] = {
    "outswing":     "#5EADF5",
    "inswing":      "#3E8DD5",
    "off_spin":     "#F5C842",
    "leg_spin":     "#D5A832",
    "yorker":       "#F0614A",
    "bouncer":      "#D04030",
    "slower_ball":  "#C03020",
    "seam_straight": "#34D87E",
}


def render_delivery_donut(df: pd.DataFrame) -> None:
    """Donut chart of delivery-type counts."""
    if df.empty or "delivery_class" not in df.columns:
        st.info("No delivery data.")
        return

    counts = df["delivery_class"].value_counts().reset_index()
    counts.columns = ["delivery_class", "count"]
    colors = [_DELIVERY_PALETTE.get(d, PITCH) for d in counts["delivery_class"]]

    fig = go.Figure(go.Pie(
        labels=counts["delivery_class"].str.replace("_", " ").str.title(),
        values=counts["count"],
        hole=0.6,
        marker=dict(colors=colors, line=dict(color="#0B0F19", width=2)),
    ))
    fig.update_layout(
        title="Delivery Type Distribution",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#DDE8F8"),
        legend=dict(orientation="v", x=1.02, y=0.5),
        height=350,
        margin=dict(l=20, r=120, t=40, b=20),
    )
    st.plotly_chart(fig, width='stretch')


def render_wicket_probability(df: pd.DataFrame) -> None:
    """Horizontal bar chart of wicket probability per delivery class."""
    if df.empty or "delivery_class" not in df.columns or "wicket_flag" not in df.columns:
        st.info("No wicket probability data.")
        return

    wk = (
        df.groupby("delivery_class")["wicket_flag"].mean()
        .reset_index()
        .sort_values("wicket_flag", ascending=True)
    )
    wk.columns = ["delivery_class", "prob"]
    n = len(wk)

    def _interp_color(ratio: float) -> str:
        # green → red gradient
        r = int(52  + (240 - 52)  * ratio)
        g = int(216 + (97  - 216) * ratio)
        b = int(126 + (74  - 126) * ratio)
        return f"rgb({r},{g},{b})"

    colors = [_interp_color(i / max(n - 1, 1)) for i in range(n)]

    fig = go.Figure(go.Bar(
        x=wk["prob"],
        y=wk["delivery_class"].str.replace("_", " ").str.title(),
        orientation="h",
        marker_color=colors,
        text=[f"{p:.1%}" for p in wk["prob"]],
        textposition="outside",
    ))
    fig.update_layout(
        title="Wicket Probability by Delivery",
        xaxis_title="Probability",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#DDE8F8"),
        height=350,
        margin=dict(l=130, r=60, t=40, b=40),
    )
    st.plotly_chart(fig, width='stretch')


def render_economy_chart(df: pd.DataFrame) -> None:
    """Line chart of economy rate by over, one trace per bowler (up to 4)."""
    if df.empty or "bowler" not in df.columns:
        st.info("No economy data.")
        return

    palette = [PITCH, BALL, SKY, GOLD]
    bowlers = df["bowler"].value_counts().head(4).index.tolist()

    fig = go.Figure()
    for i, bowler in enumerate(bowlers):
        bdf = df[df["bowler"] == bowler].sort_values("over_number")
        if "economy_rate" not in bdf.columns:
            continue
        economy_by_over = bdf.groupby("over_number")["economy_rate"].mean().reset_index()
        fig.add_trace(go.Scatter(
            x=economy_by_over["over_number"],
            y=economy_by_over["economy_rate"],
            mode="lines+markers",
            line=dict(color=palette[i % len(palette)], width=2),
            marker=dict(size=5),
            name=bowler,
        ))

    fig.update_layout(
        title="Economy Rate by Over",
        xaxis_title="Over",
        yaxis_title="Economy Rate",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#DDE8F8"),
        legend=dict(orientation="h", y=1.12, x=0),
        height=300,
        margin=dict(l=50, r=20, t=60, b=40),
    )
    st.plotly_chart(fig, width='stretch')
