"""CricVision Analytics — main Streamlit entry point (7-page navigation)."""
from __future__ import annotations
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SRC  = _HERE.parent
_ROOT = _SRC.parent
for p in [str(_ROOT), str(_SRC)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st

st.set_page_config(
    page_title="CricVision Analytics",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="collapsed",
)

try:
    from src.dashboard.theme import inject_theme
    inject_theme()
except Exception:
    pass

try:
    import yaml
    _cfg_path = _ROOT / "configs" / "dashboard_config.yaml"
    with open(_cfg_path) as f:
        CONFIG = yaml.safe_load(f)
except Exception:
    CONFIG = {
        "matches": [{"id": "DEMO_MATCH_001", "label": "IND vs AUS — T20I 2025"}],
        "app": {"live_mode": False},
    }

PAGES = {
    "Shot Analysis":        "shot_analysis",
    "Bowling Analysis":     "bowling_analysis",
    "Dataset Explorer":     "dataset_explorer",
    "Algorithm Comparison": "algo_comparison",
    "Coaching Studio":      "coaching_studio",
    "Progression Tracker":  "progression_tracker",
}

ICONS = {
    "Shot Analysis":        "🏏",
    "Bowling Analysis":     "🎳",
    "Dataset Explorer":     "📂",
    "Algorithm Comparison": "🔬",
    "Coaching Studio":      "📹",
    "Progression Tracker":  "📈",
}

# ── Session-state defaults ────────────────────────────────────────────────
if "page" not in st.session_state:
    st.session_state["page"] = list(PAGES.keys())[0]
if "match_idx" not in st.session_state:
    st.session_state["match_idx"] = 0
if "model" not in st.session_state:
    st.session_state["model"] = "Shot Classifier"

matches      = CONFIG.get("matches", [{"id": "DEMO", "label": "Demo Match"}])
match_labels = [m["label"] for m in matches]
match_ids    = [m["id"]    for m in matches]
models       = ["Shot Classifier", "Delivery Classifier"]
live_mode    = CONFIG.get("app", {}).get("live_mode", False)

# ── Header nav rendered via Streamlit columns ─────────────────────────────
page_names = list(PAGES.keys())

# Top branding + controls row
brand_col, nav_col, sel_col = st.columns([2, 5, 3])

with brand_col:
    live_badge = (
        "<span style='background:#F0614A;color:#fff;padding:2px 7px;"
        "border-radius:4px;font-size:10px;font-weight:700;margin-left:8px'>● LIVE</span>"
        if live_mode else ""
    )
    st.markdown(
        f"<div style='font-family:Rajdhani,sans-serif;font-size:26px;font-weight:700;"
        f"color:#34D87E;line-height:1;padding-top:6px'>🏏 CricVision{live_badge}</div>"
        f"<div style='color:#7A90B4;font-size:10px;letter-spacing:0.5px'>v2.0 · MobileNetV2 + CricNet + CatBoost</div>",
        unsafe_allow_html=True,
    )

with nav_col:
    chosen = st.radio(
        "Navigation",
        page_names,
        index=page_names.index(st.session_state["page"]),
        horizontal=True,
        label_visibility="collapsed",
        key="_nav_radio",
        format_func=lambda x: f"{ICONS[x]}  {x}",
    )
    st.session_state["page"] = chosen

with sel_col:
    c1, c2 = st.columns(2)
    with c1:
        sel_idx = st.selectbox(
            "Match",
            range(len(match_labels)),
            index=st.session_state["match_idx"],
            format_func=lambda i: match_labels[i],
            key="_match_sel",
        )
        st.session_state["match_idx"] = sel_idx
    with c2:
        chosen_model = st.selectbox(
            "Model",
            models,
            index=models.index(st.session_state["model"]),
            key="_model_sel",
        )
        st.session_state["model"] = chosen_model

st.markdown(
    "<hr style='border:none;border-top:1px solid #2B3A55;margin:6px 0 18px 0'>",
    unsafe_allow_html=True,
)

# ── Render active page ────────────────────────────────────────────────────
page           = st.session_state["page"]
selected_match = match_ids[st.session_state["match_idx"]]
module_name    = PAGES[page]

try:
    mod = __import__(f"src.dashboard.page_modules.{module_name}", fromlist=["render"])
    mod.render(match_id=selected_match, config=CONFIG)
except Exception as exc:
    st.error(f"Page '{page}' failed to load: {exc}")
    st.exception(exc)
