"""Styled delivery log table component."""
from __future__ import annotations

import pandas as pd
import streamlit as st

_OUTCOME_ICON: dict[str, str] = {
    "BOUNDARY": "🟢",
    "WICKET":   "🔴",
    "SIX":      "🟡",
    "DOT":      "⚫",
}


def render_delivery_table(df: pd.DataFrame) -> None:
    """Display delivery-level predictions as a styled dataframe."""
    if df.empty:
        st.info("No deliveries to display.")
        return

    want = ["delivery_id", "batter", "shot_class", "confidence", "runs", "outcome"]
    cols = [c for c in want if c in df.columns]
    display = df[cols].copy()

    if "outcome" in display.columns:
        display["outcome"] = display["outcome"].apply(
            lambda o: f"{_OUTCOME_ICON.get(str(o).upper(), '⚪')} {o}" if pd.notna(o) else o
        )

    if "shot_class" in display.columns:
        display["shot_class"] = display["shot_class"].str.replace("_", " ").str.title()

    col_cfg: dict = {}
    if "confidence" in display.columns:
        col_cfg["confidence"] = st.column_config.ProgressColumn(
            "Confidence", min_value=0.0, max_value=1.0, format="%.0f%%"
        )
    if "delivery_id" in display.columns:
        col_cfg["delivery_id"] = st.column_config.TextColumn("Delivery ID", width="medium")

    st.dataframe(
        display,
        width='stretch',
        column_config=col_cfg,
        hide_index=True,
        height=300,
    )
