"""Cricsheet JSON parser and feature engineering."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class CricsheetParser:
    """Parses Cricsheet JSON files into tidy DataFrames and engineers features."""

    def load_match(self, json_path: Path) -> pd.DataFrame:
        """Parse a Cricsheet JSON file into a per-delivery DataFrame.

        Returns:
            DataFrame with columns:
            [match_id, date, format, venue, innings, over, ball, batter, bowler,
             runs_off_bat, extras, extras_type, wicket_type, fielders, is_wicket]
        """
        json_path = Path(json_path)
        with json_path.open(encoding="utf-8") as fh:
            raw: dict = json.load(fh)

        info = raw.get("info", {})
        match_id = json_path.stem
        date = info.get("dates", [""])[0]
        fmt = info.get("match_type", "unknown")
        venue = info.get("venue", "unknown")

        rows = []
        for inn_idx, innings in enumerate(raw.get("innings", []), start=1):
            for over_entry in innings.get("overs", []):
                over_num = over_entry.get("over", 0)
                for ball_idx, delivery in enumerate(over_entry.get("deliveries", []), start=1):
                    runs = delivery.get("runs", {})
                    extras_dict = delivery.get("extras", {})
                    wickets = delivery.get("wickets", [])
                    fielders = []
                    wicket_type = None
                    if wickets:
                        wicket_type = wickets[0].get("kind", None)
                        for f in wickets[0].get("fielders", []):
                            fielders.append(f.get("name", ""))

                    rows.append({
                        "match_id": match_id,
                        "date": date,
                        "format": fmt,
                        "venue": venue,
                        "innings": inn_idx,
                        "over": over_num,
                        "ball": ball_idx,
                        "batter": delivery.get("batter", ""),
                        "bowler": delivery.get("bowler", ""),
                        "runs_off_bat": int(runs.get("batter", 0)),
                        "extras": int(runs.get("extras", 0)),
                        "extras_type": list(extras_dict.keys())[0] if extras_dict else None,
                        "wicket_type": wicket_type,
                        "fielders": ",".join(fielders),
                        "is_wicket": 1 if wickets else 0,
                    })

        df = pd.DataFrame(rows)
        logger.info("Loaded match %s — %d deliveries.", match_id, len(df))
        return df

    def build_match_level_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate per-delivery DataFrame to match-level features.

        Returns one row per (match_id, innings) combination.
        """
        records = []
        for (match_id, innings), grp in df.groupby(["match_id", "innings"]):
            total_balls = len(grp)
            total_runs = grp["runs_off_bat"].sum()
            total_extras = grp["extras"].sum()
            boundaries = ((grp["runs_off_bat"] == 4) | (grp["runs_off_bat"] == 6)).sum()
            dot_balls = (grp["runs_off_bat"] == 0).sum()
            wickets = grp["is_wicket"].sum()
            overs = total_balls / 6.0

            # Batting features
            strike_rate = (total_runs / max(total_balls, 1)) * 100
            boundary_pct = boundaries / max(total_balls, 1)
            dot_ball_pct = dot_balls / max(total_balls, 1)
            avg_runs_per_over = total_runs / max(overs, 0.1)

            # Bowling
            economy_rate = (total_runs + total_extras) / max(overs, 0.1)
            wickets_per_match = wickets
            dot_ball_pct_bowling = dot_balls / max(total_balls, 1)
            extras_per_over = total_extras / max(overs, 0.1)

            # Phase labels
            max_over = grp["over"].max()
            if max_over <= 5:
                over_phase = "powerplay"
            elif max_over <= 14:
                over_phase = "middle"
            else:
                over_phase = "death"

            records.append({
                "match_id": match_id,
                "innings": innings,
                "format": grp["format"].iloc[0],
                "venue": grp["venue"].iloc[0],
                "strike_rate": strike_rate,
                "boundary_pct": boundary_pct,
                "dot_ball_pct": dot_ball_pct,
                "avg_runs_per_over": avg_runs_per_over,
                "economy_rate": economy_rate,
                "wickets_per_match": wickets_per_match,
                "dot_ball_pct_bowling": dot_ball_pct_bowling,
                "extras_per_over": extras_per_over,
                "over_phase": over_phase,
                "total_runs": total_runs,
                "total_balls": total_balls,
                "overs_bowled": overs,
            })

        return pd.DataFrame(records)

    def build_dataset(self, cricsheet_dir: Path) -> pd.DataFrame:
        """Parse all JSON files in *cricsheet_dir* and return a combined feature DataFrame."""
        cricsheet_dir = Path(cricsheet_dir)
        json_files = list(cricsheet_dir.glob("*.json"))
        if not json_files:
            logger.warning("No JSON files in %s — returning synthetic data.", cricsheet_dir)
            return _synthetic_cricsheet_df()

        all_delivery_dfs = []
        for path in json_files:
            try:
                all_delivery_dfs.append(self.load_match(path))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping %s: %s", path.name, exc)

        if not all_delivery_dfs:
            return _synthetic_cricsheet_df()

        deliveries = pd.concat(all_delivery_dfs, ignore_index=True)
        features = self.build_match_level_features(deliveries)
        logger.info("Dataset built: %d match-innings rows.", len(features))
        return features

    def compute_target(self, df: pd.DataFrame, target_name: str) -> pd.Series:
        """Compute a regression target column from the feature DataFrame.

        Args:
            target_name: 'strike_rate', 'economy_rate', or 'momentum'.

        Returns:
            A Series aligned with *df*.

        Note:
            'momentum' is a retrospective indicator (rolling run-rate differential)
            and must not be used to predict future ball-by-ball outcomes without
            proper temporal splits.
        """
        if target_name == "strike_rate":
            return df["strike_rate"].copy()
        if target_name == "economy_rate":
            return df["economy_rate"].copy()
        if target_name == "momentum":
            # Rolling 5-over run-rate differential (retrospective)
            rr = df["avg_runs_per_over"]
            momentum = rr - rr.rolling(5, min_periods=1).mean()
            return momentum
        raise ValueError(f"Unknown target: {target_name}")


def _synthetic_cricsheet_df(n: int = 200) -> pd.DataFrame:
    """Generate a synthetic feature DataFrame for testing."""
    rng = np.random.default_rng(42)
    n_matches = n // 2
    records = []
    for i in range(n_matches):
        for inn in [1, 2]:
            records.append({
                "match_id": f"match_{i:04d}",
                "innings": inn,
                "format": rng.choice(["T20", "ODI", "Test"]),
                "venue": f"Ground_{i % 10}",
                "strike_rate": float(rng.uniform(60, 180)),
                "boundary_pct": float(rng.uniform(0.05, 0.30)),
                "dot_ball_pct": float(rng.uniform(0.20, 0.60)),
                "avg_runs_per_over": float(rng.uniform(4.0, 12.0)),
                "economy_rate": float(rng.uniform(4.0, 12.0)),
                "wickets_per_match": int(rng.integers(0, 10)),
                "dot_ball_pct_bowling": float(rng.uniform(0.20, 0.60)),
                "extras_per_over": float(rng.uniform(0.0, 2.0)),
                "over_phase": rng.choice(["powerplay", "middle", "death"]),
                "total_runs": int(rng.integers(40, 220)),
                "total_balls": int(rng.integers(60, 120)),
                "overs_bowled": float(rng.uniform(10, 20)),
            })
    return pd.DataFrame(records)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = CricsheetParser()
    df = _synthetic_cricsheet_df(100)
    target = parser.compute_target(df, "strike_rate")
    print(df.head())
    print("Target stats:", target.describe())
