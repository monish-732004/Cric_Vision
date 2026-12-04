"""Dataset Explorer page."""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from components.kpi_tiles import render_kpi_row
from components.dataset_cards import render_dataset_card


def render(match_id: str, config: dict) -> None:
    st.markdown(
        '<h2 style="font-family:Rajdhani,sans-serif;">📦 Dataset Explorer</h2>',
        unsafe_allow_html=True,
    )

    datasets   = config.get("datasets", {})
    video_ds   = datasets.get("video",      [])
    struct_ds  = datasets.get("structured", [])
    all_ds     = video_ds + struct_ds

    total_clips      = sum(d.get("clips", d.get("frames", 0)) for d in video_ds)
    total_deliveries = sum(d.get("deliveries", 0) for d in struct_ds)
    shot_classes     = len(config.get("shot_classes",    []))
    delivery_classes = len(config.get("delivery_classes", []))

    render_kpi_row([
        {"label": "Total Video Clips",    "value": f"{total_clips:,}",      "delta": "", "delta_dir": "up", "accent": "green"},
        {"label": "Ball-by-Ball Records", "value": f"{total_deliveries:,}", "delta": "", "delta_dir": "up", "accent": "blue"},
        {"label": "Shot Classes",         "value": str(shot_classes),       "delta": "", "delta_dir": "up", "accent": "gold"},
        {"label": "Delivery Classes",     "value": str(delivery_classes),   "delta": "", "delta_dir": "up", "accent": "red"},
    ])

    st.markdown("---")

    if video_ds:
        st.subheader("Video Datasets")
        cols = st.columns(min(3, len(video_ds)))
        for i, ds in enumerate(video_ds):
            with cols[i % 3]:
                render_dataset_card(ds)
                with st.expander("Preview"):
                    st.dataframe(
                        pd.DataFrame({"Field": list(ds.keys()), "Value": [str(v) for v in ds.values()]}).head(5),
                        width='stretch', hide_index=True,
                    )

    if struct_ds:
        st.subheader("Structured Datasets")
        cols = st.columns(min(3, len(struct_ds)))
        for i, ds in enumerate(struct_ds):
            with cols[i % 3]:
                render_dataset_card(ds)
                with st.expander("Preview"):
                    st.dataframe(
                        pd.DataFrame({"Field": list(ds.keys()), "Value": [str(v) for v in ds.values()]}).head(5),
                        width='stretch', hide_index=True,
                    )

    st.markdown("---")

    st.subheader("Ingestion Status")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    rows = [
        {
            "Dataset":           ds["name"],
            "Last Ingested":     now,
            "Records Processed": f"{ds.get('clips', ds.get('deliveries', ds.get('frames', 0))):,}",
            "Pipeline Stage":    "✅ Complete" if ds.get("status") == "active" else "⏳ Pending",
            "Next Scheduled":    "Manual",
        }
        for ds in all_ds
    ]
    st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
