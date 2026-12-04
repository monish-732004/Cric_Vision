"""Shot distribution bar chart and batter radar chart."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from theme import PITCH, BALL

_AGGRESSIVE = {"hook", "lofted", "pull"}


def render_shot_distribution(df: pd.DataFrame, match_id: str) -> None:
    """Horizontal bar chart of shot frequencies, sorted descending."""
    if df.empty or "shot_class" not in df.columns:
        st.info("No shot data available.")
        return

    counts = df["shot_class"].value_counts().reset_index()
    counts.columns = ["shot_class", "count"]
    total = counts["count"].sum()
    counts["pct"] = (counts["count"] / max(total, 1) * 100).round(1)
    counts = counts.sort_values("pct", ascending=True)

    colors = [BALL if s in _AGGRESSIVE else PITCH for s in counts["shot_class"]]

    fig = go.Figure(go.Bar(
        x=counts["pct"],
        y=counts["shot_class"].str.replace("_", " ").str.title(),
        orientation="h",
        marker_color=colors,
        text=[f"{p:.1f}%" for p in counts["pct"]],
        textposition="outside",
    ))
    fig.update_layout(
        title=f"Shot Distribution — {match_id}",
        xaxis_title="Frequency (%)",
        xaxis=dict(range=[0, counts["pct"].max() * 1.25]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#DDE8F8"),
        showlegend=False,
        height=400,
        margin=dict(l=120, r=60, t=40, b=40),
    )
    st.plotly_chart(fig, width='stretch')


def render_batter_radar(df: pd.DataFrame, batter: str) -> None:
    """Polar radar of shot proficiency scores (0–100) for a single batter."""
    cats    = ["cover_drive", "pull", "sweep", "flick", "square_cut", "straight_drive"]
    labels  = ["Cover Drive", "Pull", "Sweep", "Flick", "Cut", "Straight"]

    bdf = df[df["batter"] == batter] if "batter" in df.columns else df
    scores: list[float] = []
    for cat in cats:
        sub = bdf[bdf["shot_class"] == cat] if "shot_class" in bdf.columns else pd.DataFrame()
        if sub.empty:
            scores.append(0.0)
        else:
            freq = len(sub) / max(len(bdf), 1) * 100
            conf = float(sub["confidence"].mean()) if "confidence" in sub.columns else 0.5
            scores.append(min(100.0, freq * conf * 5))

    # Close the polygon
    r      = scores + [scores[0]]
    theta  = labels + [labels[0]]

    fig = go.Figure(go.Scatterpolar(
        r=r, theta=theta,
        fill="toself",
        fillcolor="rgba(52,216,126,0.18)",
        line=dict(color=PITCH, width=2),
        name=batter,
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], color="#7A90B4", gridcolor="#2B3A55"),
            angularaxis=dict(color="#7A90B4"),
            bgcolor="rgba(0,0,0,0)",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#DDE8F8"),
        title=f"{batter}",
        showlegend=False,
        height=350,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    st.plotly_chart(fig, width='stretch')
