"""Cricsheet JSON parser with running-feature computation and Parquet export."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from storage.annotation_db import AnnotationDB

logger = logging.getLogger(__name__)


class CricsheetStore:
    """Parses Cricsheet ball-by-ball JSON files and engineers running features."""

    def parse_match(self, json_path: Path) -> pd.DataFrame:
        """Parse one Cricsheet JSON into a tidy per-delivery DataFrame.

        Returns columns:
            match_id, date, format, venue, innings, over, ball, batter, bowler,
            runs_off_bat, extras, extras_type, is_wicket, wicket_type,
            fielders_involved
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
        for inn_idx, innings in enumerate(raw.get("innings", []), 1):
            for over_entry in innings.get("overs", []):
                over_num = int(over_entry.get("over", 0))
                for ball_idx, delivery in enumerate(over_entry.get("deliveries", []), 1):
                    runs = delivery.get("runs", {})
                    extras_dict = delivery.get("extras", {})
                    wickets = delivery.get("wickets", [])
                    wk_type = wickets[0].get("kind", None) if wickets else None
                    fielders = ",".join(
                        f.get("name", "") for f in wickets[0].get("fielders", [])
                    ) if wickets else ""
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
                        "is_wicket": 1 if wickets else 0,
                        "wicket_type": wk_type,
                        "fielders_involved": fielders,
                    })

        logger.info("Parsed match %s — %d deliveries.", match_id, len(rows))
        return pd.DataFrame(rows)

    def compute_running_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add rolling / cumulative feature columns to a parsed deliveries DataFrame.

        Added columns:
            strike_rate_running, economy_rate_running, dot_ball_pct_running,
            boundary_pct_running, over_phase, wickets_in_last_5,
            run_rate_last_3_overs
        """
        out = df.copy()

        sr_list, er_list, dot_list, bnd_list = [], [], [], []
        wk5_list, rr3_list = [], []

        for (match_id, innings, batter), grp in out.groupby(
            ["match_id", "innings", "batter"], sort=False
        ):
            grp = grp.sort_values(["over", "ball"])
            cum_runs = grp["runs_off_bat"].cumsum()
            cum_balls = np.arange(1, len(grp) + 1)
            sr = (cum_runs / cum_balls * 100).values
            sr_list.extend(zip(grp.index, sr))

        for (match_id, innings, bowler), grp in out.groupby(
            ["match_id", "innings", "bowler"], sort=False
        ):
            grp = grp.sort_values(["over", "ball"])
            cum_runs = (grp["runs_off_bat"] + grp["extras"]).cumsum()
            cum_balls = np.arange(1, len(grp) + 1)
            er = (cum_runs / (cum_balls / 6)).values
            er_list.extend(zip(grp.index, er))

        out["strike_rate_running"] = pd.Series(dict(sr_list), dtype=float)
        out["economy_rate_running"] = pd.Series(dict(er_list), dtype=float)

        out["is_dot"] = (out["runs_off_bat"] == 0).astype(int)
        out["is_boundary"] = out["runs_off_bat"].isin([4, 6]).astype(int)

        for (match_id, innings), grp in out.groupby(["match_id", "innings"]):
            idx = grp.sort_values(["over", "ball"]).index
            cum_dot = out.loc[idx, "is_dot"].cumsum()
            cum_bnd = out.loc[idx, "is_boundary"].cumsum()
            cum_balls = np.arange(1, len(idx) + 1)
            dot_list.extend(zip(idx, (cum_dot.values / cum_balls)))
            bnd_list.extend(zip(idx, (cum_bnd.values / cum_balls)))

        out["dot_ball_pct_running"] = pd.Series(dict(dot_list), dtype=float)
        out["boundary_pct_running"] = pd.Series(dict(bnd_list), dtype=float)

        # Over phase
        def _phase(over: int, fmt: str) -> str:
            if over < 6:
                return "powerplay"
            total = 20 if fmt == "T20" else 50 if fmt == "ODI" else 90
            if over >= total - 5:
                return "death"
            return "middle"

        out["over_phase"] = out.apply(
            lambda r: _phase(r["over"], r.get("format", "T20")), axis=1
        )

        # Wickets in last 5 overs — computed row-by-row to avoid groupby.apply shape issues
        wk5_vals: dict[int, int] = {}
        rr3_vals: dict[int, float] = {}
        for (match_id, innings), grp in out.groupby(["match_id", "innings"]):
            grp = grp.sort_values(["over", "ball"])
            for row_idx in grp.index:
                cur_over = int(grp.at[row_idx, "over"])
                lo5 = max(0, cur_over - 5)
                mask5 = (grp["over"] >= lo5) & (grp["over"] < cur_over)
                wk5_vals[row_idx] = int(grp.loc[mask5, "is_wicket"].sum())
                lo3 = max(0, cur_over - 3)
                mask3 = (grp["over"] >= lo3) & (grp["over"] < cur_over)
                sub3 = grp[mask3]
                runs3 = sub3["runs_off_bat"].sum() + sub3["extras"].sum()
                overs3 = max(float(cur_over - lo3), 0.1)
                rr3_vals[row_idx] = float(runs3 / overs3)

        out["wickets_in_last_5"] = pd.Series(wk5_vals, dtype=int)
        out["run_rate_last_3_overs"] = pd.Series(rr3_vals, dtype=float)

        return out

    def build_full_dataset(self, cricsheet_dir: Path) -> pd.DataFrame:
        """Parse all JSONs in *cricsheet_dir* and stack into one DataFrame."""
        cricsheet_dir = Path(cricsheet_dir)
        json_files = list(cricsheet_dir.glob("*.json"))
        if not json_files:
            logger.warning("No JSONs found in %s — returning synthetic data.", cricsheet_dir)
            return _synthetic_delivery_df()

        frames = []
        for p in json_files:
            try:
                frames.append(self.parse_match(p))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping %s: %s", p.name, exc)

        if not frames:
            return _synthetic_delivery_df()

        df = pd.concat(frames, ignore_index=True)
        logger.info("Full dataset: %d rows.", len(df))
        return df

    def merge_with_annotations(
        self,
        df: pd.DataFrame,
        annotation_db: "AnnotationDB",
        split: str = "train",
    ) -> pd.DataFrame:
        """Left-join Cricsheet delivery data with MongoDB annotation documents.

        The join key is ``delivery_id``.
        """
        ann_df = annotation_db.export_to_dataframe(split, "batting")
        if ann_df.empty:
            logger.warning("No annotation documents for split=%s.", split)
            return df.copy()

        # Build a delivery_id in the Cricsheet DataFrame to match MongoDB style
        if "delivery_id" not in df.columns:
            df = df.copy()
            df["delivery_id"] = (
                df["match_id"]
                + "_inn" + df["innings"].astype(str)
                + "_ov" + df["over"].astype(str)
                + "_b" + df["ball"].astype(str)
            )

        merged = df.merge(ann_df, on="delivery_id", how="left", suffixes=("", "_ann"))
        logger.info(
            "Merged: %d Cricsheet rows, %d matched annotations.",
            len(merged),
            merged["shot_label"].notna().sum() if "shot_label" in merged.columns else 0,
        )
        return merged

    def to_parquet(
        self,
        df: pd.DataFrame,
        output_path: Path,
        partition_cols: Optional[list[str]] = None,
    ) -> None:
        """Save *df* to Parquet, optionally partitioned."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if partition_cols:
            df.to_parquet(str(output_path), partition_cols=partition_cols, index=False)
        else:
            df.to_parquet(str(output_path), index=False)
        logger.info("Saved Parquet: %s (%d rows).", output_path, len(df))


def _synthetic_delivery_df(n_matches: int = 3, n_deliveries: int = 60) -> pd.DataFrame:
    """Synthetic deliveries for testing."""
    rng = np.random.default_rng(42)
    rows = []
    for m in range(n_matches):
        for i in range(n_deliveries):
            rows.append({
                "match_id": f"M{m:03d}",
                "date": "2024-04-01",
                "format": rng.choice(["T20", "ODI"]),
                "venue": "Ground_A",
                "innings": int(rng.integers(1, 3)),
                "over": int(rng.integers(0, 20)),
                "ball": int(rng.integers(1, 7)),
                "batter": f"bat_{rng.integers(1,5)}",
                "bowler": f"bowl_{rng.integers(1,3)}",
                "runs_off_bat": int(rng.integers(0, 7)),
                "extras": int(rng.integers(0, 3)),
                "extras_type": None,
                "is_wicket": int(rng.random() < 0.05),
                "wicket_type": None,
                "fielders_involved": "",
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.INFO)
    store = CricsheetStore()

    # Test with synthetic data
    df = _synthetic_delivery_df()
    print(f"Synthetic deliveries: {df.shape}")
    enriched = store.compute_running_features(df)
    print(f"Enriched columns: {enriched.columns.tolist()}")
    print(enriched[["match_id", "over", "ball", "strike_rate_running", "over_phase"]].head())

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "stats.parquet"
        store.to_parquet(enriched, out)
        back = pd.read_parquet(str(out))
        print(f"Parquet round-trip: {back.shape}")

    print("cricsheet_store demo OK.")
