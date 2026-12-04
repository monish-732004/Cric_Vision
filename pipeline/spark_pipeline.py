"""PySpark pipeline for distributed cricket frame extraction and feature building."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Over-phase helper ─────────────────────────────────────────────────────────

def _over_phase(over: int, fmt: str) -> str:
    if over < 6:
        return "powerplay"
    total = 20 if fmt == "T20" else (50 if fmt == "ODI" else 90)
    if over >= total - 5:
        return "death"
    return "middle"


# ── Spark schema string ───────────────────────────────────────────────────────

_FRAME_SCHEMA = """
    match_id STRING,
    delivery_id STRING,
    frame_idx LONG,
    batter_id STRING,
    bowler_id STRING,
    shot_label STRING,
    delivery_label STRING,
    batter_bbox STRUCT<x1: FLOAT, y1: FLOAT, x2: FLOAT, y2: FLOAT, conf: FLOAT>,
    bowler_bbox STRUCT<x1: FLOAT, y1: FLOAT, x2: FLOAT, y2: FLOAT, conf: FLOAT>,
    batter_pose ARRAY<ARRAY<FLOAT>>,
    bowler_pose ARRAY<ARRAY<FLOAT>>,
    match_format STRING,
    over_phase STRING,
    pitch_condition STRING,
    batting_hand STRING,
    bowling_hand STRING,
    split STRING,
    frame_bytes BINARY
"""


class CricketFramePipeline:
    """PySpark pipeline for distributed cricket video preprocessing.

    Args:
        config: Full config dict (from config.yaml).
        spark_session: Existing SparkSession or None to create one.
    """

    def __init__(
        self,
        config: dict,
        spark_session: Optional[Any] = None,
    ) -> None:
        self.config = config
        spark_cfg = config.get("spark", {})
        self.app_name = spark_cfg.get("app_name", "CricketFramePipeline")
        self.master = spark_cfg.get("master", "local[*]")
        self.executor_memory = spark_cfg.get("executor_memory", "4g")
        self.driver_memory = spark_cfg.get("driver_memory", "8g")
        self.minio_endpoint = spark_cfg.get("minio_endpoint", "http://localhost:9000")
        self.minio_access_key = spark_cfg.get("minio_access_key", "minioadmin")
        self.minio_secret_key = spark_cfg.get("minio_secret_key", "minioadmin")
        self._spark = spark_session

    def _get_spark(self) -> Any:
        if self._spark is not None:
            return self._spark
        try:
            from pyspark.sql import SparkSession  # type: ignore

            builder = (
                SparkSession.builder.appName(self.app_name)
                .master(self.master)
                .config("spark.executor.memory", self.executor_memory)
                .config("spark.driver.memory", self.driver_memory)
                .config("spark.hadoop.fs.s3a.endpoint", self.minio_endpoint)
                .config("spark.hadoop.fs.s3a.access.key", self.minio_access_key)
                .config("spark.hadoop.fs.s3a.secret.key", self.minio_secret_key)
                .config("spark.hadoop.fs.s3a.path.style.access", "true")
            )
            self._spark = builder.getOrCreate()
            logger.info("SparkSession created: %s", self.app_name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("PySpark unavailable (%s) — stub mode.", exc)
            self._spark = None
        return self._spark

    # ── Frame extraction ──────────────────────────────────────────────────────

    def extract_frames_partition(
        self, partition_rows: Iterator[Any]
    ) -> Iterator[dict]:
        """``mapPartitions`` worker: extract frames from each video in the partition."""
        import cv2

        cv_cfg = self.config.get("cv_pipeline", {})
        sample_rate = int(cv_cfg.get("frame_sample_rate", 3))
        resize = tuple(cv_cfg.get("resize", [224, 224]))
        jpeg_quality = int(cv_cfg.get("jpeg_quality", 90))

        for row in partition_rows:
            video_path = str(row.video_path)
            match_id = str(row.match_id)

            cap = cv2.VideoCapture(video_path)
            frame_idx = 0
            saved = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % sample_rate == 0:
                    frame_resized = cv2.resize(frame, resize)
                    ok, buf = cv2.imencode(
                        ".jpg", frame_resized, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
                    )
                    if ok:
                        yield {
                            "match_id": match_id,
                            "frame_idx": saved,
                            "frame_bytes": buf.tobytes(),
                        }
                    saved += 1
                frame_idx += 1
            cap.release()

    def run(
        self,
        video_manifest: pd.DataFrame,
        detections_dir: Path,
        cricsheet_dir: Path,
        output_parquet: Path,
        shot_partition: bool = True,
        delivery_partition: bool = True,
    ) -> Optional[Any]:
        """Run the full Spark pipeline.

        Args:
            video_manifest: DataFrame with columns [match_id, video_path, match_format,
                pitch_condition, batting_hand, bowling_hand, split].
            detections_dir: Directory containing ``{match_id}_detections.json`` files.
            cricsheet_dir: Directory containing Cricsheet JSON files.
            output_parquet: Root directory for output Parquet files.
            shot_partition: Partition output by shot_label.
            delivery_partition: Save a bowling-partitioned copy.

        Returns:
            Spark DataFrame or None if Spark unavailable.
        """
        spark = self._get_spark()
        if spark is None:
            logger.warning("Spark not available — run() returning None.")
            return None

        from pyspark.sql import SparkSession
        from pyspark.sql import functions as F
        from pyspark.sql.types import (
            StructType, StructField, StringType, LongType, BinaryType,
            FloatType, ArrayType,
        )

        output_parquet = Path(output_parquet)

        # Build detections lookup: {match_id: {frame_idx: detection}}
        det_lookup: dict[str, Any] = {}
        for det_file in Path(detections_dir).glob("*_detections.json"):
            mid = det_file.stem.replace("_detections", "")
            with det_file.open() as fh:
                det_lookup[mid] = json.load(fh)

        # Load Cricsheet for annotation
        from storage.cricsheet_store import CricsheetStore
        cs = CricsheetStore()
        all_deliveries = cs.build_full_dataset(cricsheet_dir)

        # Broadcast
        det_bc = spark.sparkContext.broadcast(det_lookup)
        ann_bc = spark.sparkContext.broadcast(all_deliveries.to_dict("records"))

        manifest_sdf = spark.createDataFrame(video_manifest)

        def _process_partition(rows: Iterator[Any]) -> Iterator[dict]:
            det_data = det_bc.value
            ann_data = {
                r["match_id"]: r for r in ann_bc.value
            }
            import cv2

            cv_cfg = self.config.get("cv_pipeline", {})
            sample_rate = int(cv_cfg.get("frame_sample_rate", 3))
            resize = tuple(cv_cfg.get("resize", [224, 224]))
            jpeg_quality = int(cv_cfg.get("jpeg_quality", 90))
            conf_thresh = float(cv_cfg.get("yolo_conf_threshold", 0.5))

            for row in rows:
                match_id = row.match_id
                match_format = row.match_format
                split = row.split
                pitch_cond = row.pitch_condition
                batting_hand = row.batting_hand
                bowling_hand = row.bowling_hand

                video_path = row.video_path
                cap = cv2.VideoCapture(video_path)
                frame_idx = 0
                saved = 0
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if frame_idx % sample_rate == 0:
                        det = (det_data.get(match_id) or {}).get(str(saved), {})
                        batter_bbox = det.get("batter_bbox", {})
                        bowler_bbox = det.get("bowler_bbox", {})
                        bat_conf = float(batter_bbox.get("conf", 0.0))
                        bwl_conf = float(bowler_bbox.get("conf", 0.0))
                        if bat_conf < conf_thresh or bwl_conf < conf_thresh:
                            frame_idx += 1
                            saved += 1
                            continue

                        frame_r = cv2.resize(frame, resize)
                        ok, buf = cv2.imencode(
                            ".jpg", frame_r, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
                        )
                        if not ok:
                            frame_idx += 1
                            saved += 1
                            continue

                        ann = ann_bc.value
                        # Simplified: no delivery-level join in this example
                        yield {
                            "match_id": match_id,
                            "delivery_id": f"{match_id}_frame{saved}",
                            "frame_idx": saved,
                            "batter_id": det.get("batter_id", ""),
                            "bowler_id": det.get("bowler_id", ""),
                            "shot_label": det.get("shot_label", None),
                            "delivery_label": det.get("delivery_label", None),
                            "batter_bbox": batter_bbox,
                            "bowler_bbox": bowler_bbox,
                            "batter_pose": det.get("batter_pose", []),
                            "bowler_pose": det.get("bowler_pose", []),
                            "match_format": match_format,
                            "over_phase": _over_phase(saved // 6, match_format),
                            "pitch_condition": pitch_cond,
                            "batting_hand": batting_hand,
                            "bowling_hand": bowling_hand,
                            "split": split,
                            "frame_bytes": buf.tobytes(),
                        }
                        saved += 1
                    frame_idx += 1
                cap.release()

        rdd = manifest_sdf.rdd.mapPartitions(_process_partition)
        # Infer schema from first element (simplified)
        result_df = spark.createDataFrame(rdd)

        # Save batting-partitioned Parquet
        batting_out = output_parquet / "batting_frames"
        (
            result_df.write.partitionBy("match_format", "split", "shot_label")
            .mode("overwrite")
            .parquet(str(batting_out))
        )
        logger.info("Batting Parquet saved: %s", batting_out)

        if delivery_partition:
            bowling_out = output_parquet / "bowling_frames"
            (
                result_df.write.partitionBy("match_format", "split", "delivery_label")
                .mode("overwrite")
                .parquet(str(bowling_out))
            )
            logger.info("Bowling Parquet saved: %s", bowling_out)

        return result_df

    def build_stat_features_from_cricsheet(
        self,
        cricsheet_dir: Path,
        output_path: Path,
    ) -> Optional[Any]:
        """Build a Spark DataFrame of per-delivery Cricsheet stats and save to Parquet.

        Includes running features: strike_rate_running, economy_rate_running,
        dot_ball_pct, boundary_pct, wickets_in_last_5_overs.
        """
        spark = self._get_spark()

        from storage.cricsheet_store import CricsheetStore

        cs = CricsheetStore()
        df = cs.build_full_dataset(Path(cricsheet_dir))
        enriched = cs.compute_running_features(df)

        output_path = Path(output_path)
        if spark is not None:
            sdf = spark.createDataFrame(enriched)
            sdf.write.partitionBy("format", "innings").mode("overwrite").parquet(str(output_path))
            logger.info("Stat features Parquet saved (Spark): %s", output_path)
            return sdf
        else:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            enriched.to_parquet(str(output_path), index=False)
            logger.info("Stat features Parquet saved (pandas fallback): %s", output_path)
            return None


if __name__ == "__main__":
    import sys
    import tempfile

    _ROOT = Path(__file__).resolve().parents[1]
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))

    logging.basicConfig(level=logging.INFO)

    config = {
        "spark": {"app_name": "TestPipeline", "master": "local[*]"},
        "cv_pipeline": {"frame_sample_rate": 3, "resize": [224, 224], "jpeg_quality": 90, "yolo_conf_threshold": 0.5},
    }

    pipeline = CricketFramePipeline(config)
    # Force pandas-only path — skip JVM/Spark startup in the demo
    pipeline._spark = None
    pipeline._get_spark = lambda: None  # type: ignore[method-assign]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        # Test stat features (pandas fallback)
        cs_dir = tmp / "cricsheet"
        cs_dir.mkdir()
        stat_out = tmp / "stats.parquet"
        pipeline.build_stat_features_from_cricsheet(cs_dir, stat_out)
        print(f"Stat features Parquet at: {stat_out}")

    print("spark_pipeline demo OK (Spark not required for demo).")
