"""CricVision color tokens and CSS injection."""
from __future__ import annotations

import streamlit as st

# Python color constants — import these into chart components; don't hardcode hex.
BG        = "#0B0F19"
SURFACE   = "#141928"
SURFACE_2 = "#1C2438"
BORDER    = "#2B3A55"
FG        = "#DDE8F8"
FG_MUTED  = "#7A90B4"
FG_SUBTLE = "#445876"
PITCH     = "#34D87E"
BALL      = "#F0614A"
SKY       = "#5EADF5"
GOLD      = "#F5C842"

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@600;700&display=swap');

:root {
    --bg:        #0B0F19;
    --surface:   #141928;
    --surface-2: #1C2438;
    --border:    #2B3A55;
    --fg:        #DDE8F8;
    --fg-muted:  #7A90B4;
    --fg-subtle: #445876;
    --pitch:     #34D87E;
    --ball:      #F0614A;
    --sky:       #5EADF5;
    --gold:      #F5C842;
    --radius-md: 10px;
}

#MainMenu, footer { visibility: hidden; }

/* Hide sidebar entirely — nav lives in the header now */
[data-testid="stSidebar"],
[data-testid="collapsedControl"] { display: none !important; }

/* Style nav radio as pill buttons */
div[data-testid="stHorizontalBlock"] div[role="radiogroup"] {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    padding-top: 4px;
}
div[data-testid="stHorizontalBlock"] div[role="radiogroup"] label {
    background: #1C2438;
    border: 1px solid #2B3A55;
    border-radius: 20px;
    padding: 5px 14px;
    font-size: 13px;
    font-weight: 600;
    font-family: 'Rajdhani', sans-serif;
    color: #DDE8F8;
    cursor: pointer;
    transition: all 0.18s ease;
    white-space: nowrap;
}
div[data-testid="stHorizontalBlock"] div[role="radiogroup"] label:has(input:checked) {
    background: #34D87E;
    border-color: #34D87E;
    color: #000;
}
div[data-testid="stHorizontalBlock"] div[role="radiogroup"] label:hover {
    border-color: #34D87E;
    color: #34D87E;
}
/* Hide the actual radio circle dots */
div[data-testid="stHorizontalBlock"] div[role="radiogroup"] input[type="radio"] {
    display: none;
}


h1, h2, h3 {
    font-family: 'Rajdhani', sans-serif !important;
    letter-spacing: 0.3px;
}

[data-testid="stSidebar"] {
    background-color: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="metric-container"] {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    border-top: 3px solid var(--pitch);
    padding: 16px;
}

[data-testid="stDataFrame"] {
    background-color: var(--surface) !important;
    border: 1px solid var(--border) !important;
}

[data-testid="stButton"] > button {
    background-color: var(--pitch);
    color: #000;
    font-weight: 600;
    border-radius: 8px;
    border: none;
}

[data-testid="stButton"] > button:hover {
    filter: brightness(1.1);
}

[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] > div > div {
    background-color: var(--surface-2) !important;
    border-color: var(--border) !important;
    color: var(--fg) !important;
}

[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    border-bottom: 2px solid var(--pitch) !important;
    color: var(--pitch) !important;
}

/* Make Plotly chart backgrounds transparent */
.js-plotly-plot .plotly .main-svg,
.stPlotlyChart {
    background-color: transparent !important;
}

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.4; }
}
</style>
"""


def inject_theme() -> None:
    """Call once at the top of every page."""
    st.markdown(_CSS, unsafe_allow_html=True)
