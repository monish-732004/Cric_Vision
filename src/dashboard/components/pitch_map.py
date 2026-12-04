"""SVG pitch heatmap component."""
from __future__ import annotations

import streamlit as st


def render_pitch_map(zones: dict[str, float] | None = None) -> None:
    """Render an SVG cricket pitch with coloured bowling-zone rectangles.

    zones: mapping of zone_id → intensity in [0, 1]
    """
    if zones is None:
        zones = {
            "full_off":   0.70,
            "full_mid":   0.40,
            "full_leg":   0.20,
            "good_off":   0.85,
            "good_mid":   0.60,
            "good_leg":   0.50,
            "short_off":  0.30,
            "short_mid":  0.25,
            "short_leg":  0.40,
        }

    def _color(v: float) -> str:
        """Blend #34D87E (low) → #F0614A (high)."""
        v = max(0.0, min(1.0, v))
        r = int(52  + (240 - 52)  * v)
        g = int(216 + (97  - 216) * v)
        b = int(126 + (74  - 126) * v)
        return f"rgb({r},{g},{b})"

    z = zones
    svg = f"""
<svg width="180" height="380" viewBox="0 0 180 380" xmlns="http://www.w3.org/2000/svg">
  <rect width="180" height="380" fill="#141928" rx="8"/>
  <rect x="60" y="40" width="60" height="300" fill="#2B5C3A" rx="4"/>
  <!-- crease lines -->
  <line x1="55" y1="105" x2="125" y2="105" stroke="#DDE8F8" stroke-width="1.5" opacity="0.5"/>
  <line x1="55" y1="280" x2="125" y2="280" stroke="#DDE8F8" stroke-width="1.5" opacity="0.5"/>
  <!-- zones: full -->
  <rect x="62" y="252" width="56" height="26" fill="{_color(z.get('full_off', .5))}" opacity="0.75" rx="2"/>
  <rect x="62" y="228" width="56" height="22" fill="{_color(z.get('full_mid', .5))}" opacity="0.75" rx="2"/>
  <rect x="62" y="205" width="56" height="21" fill="{_color(z.get('full_leg', .5))}" opacity="0.75" rx="2"/>
  <!-- zones: good length -->
  <rect x="62" y="172" width="56" height="31" fill="{_color(z.get('good_off', .5))}" opacity="0.75" rx="2"/>
  <rect x="62" y="147" width="56" height="23" fill="{_color(z.get('good_mid', .5))}" opacity="0.75" rx="2"/>
  <rect x="62" y="120" width="56" height="25" fill="{_color(z.get('good_leg', .5))}" opacity="0.75" rx="2"/>
  <!-- zones: short -->
  <rect x="62" y="112" width="30" height="6"  fill="{_color(z.get('short_off', .5))}" opacity="0.75" rx="2"/>
  <rect x="94" y="112" width="24" height="6"  fill="{_color(z.get('short_leg', .5))}" opacity="0.75" rx="2"/>
  <!-- labels -->
  <text x="90" y="25"  text-anchor="middle" fill="#7A90B4" font-size="10">BOWLER</text>
  <text x="90" y="370" text-anchor="middle" fill="#7A90B4" font-size="10">BATTER</text>
</svg>
"""
    st.markdown(svg, unsafe_allow_html=True)
