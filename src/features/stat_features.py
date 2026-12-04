"""Structured feature engineering from Cricsheet data."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_stat_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer additional statistical features from a Cricsheet feature DataFrame.

    Expects columns produced by CricsheetParser.build_match_level_features().
    Returns the same DataFrame with additional engineered columns.
    """
    out = df.copy()

    # Format one-hot
    for fmt in ["T20", "ODI", "Test"]:
        out[f"format_{fmt}"] = (out["format"] == fmt).astype(int)

    # Phase one-hot
    for phase in ["powerplay", "middle", "death"]:
        out[f"phase_{phase}"] = (out["over_phase"] == phase).astype(int)

    # Batting pressure index: dot_ball_pct * (1 - boundary_pct)
    if "dot_ball_pct" in out.columns and "boundary_pct" in out.columns:
        out["batting_pressure_idx"] = out["dot_ball_pct"] * (1 - out["boundary_pct"])

    # Bowling dominance index: dot_ball_pct_bowling * wickets_per_match
    if "dot_ball_pct_bowling" in out.columns:
        out["bowling_dominance"] = out["dot_ball_pct_bowling"] * np.log1p(out.get("wickets_per_match", 0))

    # Run rate efficiency: actual vs expected (6 r/o)
    if "avg_runs_per_over" in out.columns:
        out["run_rate_efficiency"] = out["avg_runs_per_over"] / 6.0

    logger.info("Stat features built — %d rows, %d cols.", len(out), len(out.columns))
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.data_utils.cricsheet_parser import _synthetic_cricsheet_df

    df = _synthetic_cricsheet_df(50)
    enriched = build_stat_features(df)
    print(enriched.columns.tolist())
    print(enriched.head())
