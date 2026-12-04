"""Visual (pose-derived) feature aggregation and merging with stat features."""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SHOT_CLASSES = [
    "cover_drive", "defensive", "flick", "hook", "late_cut",
    "lofted", "pull", "square_cut", "straight_drive", "sweep",
]
DELIVERY_CLASSES = [
    "outswing", "inswing", "off_spin", "leg_spin",
    "yorker", "bouncer", "slower_ball", "seam_straight",
]

POSE_FEATURE_KEYS = [
    "foot_spread", "body_rotation", "bat_elbow_angle",
    "weight_transfer_direction", "head_stability",
    "stride_length", "arm_angle_at_release",
    "wrist_speed_estimate", "follow_through_length",
]


class VisualFeatureAggregator:
    """Aggregates per-delivery pose features to innings/spell level."""

    def build_inning_features(
        self,
        pose_feature_records: list[dict],
    ) -> pd.DataFrame:
        """Aggregate a list of per-delivery pose feature dicts to an innings summary.

        Each record should contain pose keys (from PoseEstimator) plus:
          - 'match_id', 'innings'
          - 'predicted_shot_class' (int index or None)
          - 'predicted_delivery_class' (int index or None)

        Returns a one-row DataFrame per (match_id, innings).
        """
        if not pose_feature_records:
            return pd.DataFrame()

        df = pd.DataFrame(pose_feature_records)

        agg_records = []
        group_cols = [c for c in ["match_id", "innings"] if c in df.columns]
        groups = df.groupby(group_cols) if group_cols else [(("all",), df)]

        for keys, grp in groups:
            record: dict = {}
            if isinstance(keys, tuple):
                for col, val in zip(group_cols, keys):
                    record[col] = val
            else:
                record["match_id"] = keys

            # Pose feature mean and std
            for feat in POSE_FEATURE_KEYS:
                if feat in grp.columns:
                    vals = grp[feat].dropna()
                    record[f"{feat}_mean"] = float(vals.mean()) if len(vals) else np.nan
                    record[f"{feat}_std"] = float(vals.std()) if len(vals) > 1 else np.nan

            # Shot type distribution
            if "predicted_shot_class" in grp.columns:
                for i, shot in enumerate(SHOT_CLASSES):
                    record[f"shot_pct_{shot}"] = float((grp["predicted_shot_class"] == i).mean())

            # Delivery type distribution
            if "predicted_delivery_class" in grp.columns:
                for i, del_type in enumerate(DELIVERY_CLASSES):
                    record[f"del_pct_{del_type}"] = float((grp["predicted_delivery_class"] == i).mean())

            agg_records.append(record)

        result = pd.DataFrame(agg_records)
        logger.info("Visual features built: %d rows.", len(result))
        return result

    def merge_with_stat_features(
        self,
        stat_df: pd.DataFrame,
        visual_df: pd.DataFrame,
        on: list[str] = None,
    ) -> pd.DataFrame:
        """Left-join visual features onto stat features; fill missing with column medians.

        Args:
            stat_df: Output of CricsheetParser / stat_features.
            visual_df: Output of build_inning_features().
            on: Join key columns (default: ['match_id', 'innings']).

        Returns:
            Merged DataFrame.
        """
        if on is None:
            on = ["match_id", "innings"]

        valid_on = [c for c in on if c in stat_df.columns and c in visual_df.columns]
        if not valid_on or visual_df.empty:
            logger.warning("Cannot merge visual features — returning stat_df only.")
            return stat_df.copy()

        merged = stat_df.merge(visual_df, on=valid_on, how="left")

        # Fill missing visual features with column medians
        vis_cols = [c for c in merged.columns if c not in stat_df.columns]
        for col in vis_cols:
            if merged[col].isna().any():
                fill = merged[col].median()
                merged[col] = merged[col].fillna(fill if not np.isnan(fill) else 0.0)

        logger.info(
            "Merged stat+visual: %d rows, %d columns (%d visual).",
            len(merged), len(merged.columns), len(vis_cols),
        )
        return merged


def _synthetic_visual_records(n: int = 50) -> list[dict]:
    """Generate synthetic pose feature records for testing."""
    rng = np.random.default_rng(42)
    records = []
    for i in range(n):
        rec: dict = {
            "match_id": f"match_{i // 2:04d}",
            "innings": (i % 2) + 1,
            "predicted_shot_class": int(rng.integers(0, len(SHOT_CLASSES))),
            "predicted_delivery_class": int(rng.integers(0, len(DELIVERY_CLASSES))),
        }
        for feat in POSE_FEATURE_KEYS:
            rec[feat] = float(rng.uniform(0, 1)) if rng.random() > 0.1 else None
        records.append(rec)
    return records


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    agg = VisualFeatureAggregator()
    records = _synthetic_visual_records(40)
    vis_df = agg.build_inning_features(records)
    print(vis_df.head())
    print("Visual columns:", vis_df.columns.tolist())
