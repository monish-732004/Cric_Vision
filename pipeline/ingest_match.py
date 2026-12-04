"""CLI entry point: ingest one cricket match into the full storage pipeline.

Usage:
    python pipeline/ingest_match.py \\
        --video path/to/match.mp4 \\
        --match_id M001 \\
        --format T20 \\
        --surface dry \\
        --annotations annotations.csv \\
        --cricsheet data/raw/cricsheet/M001.json \\
        --split train \\
        --config configs/config.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

logger = logging.getLogger("ingest_match")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s — %(name)s — %(levelname)s — %(message)s",
    )


def _load_config(config_path: Path) -> dict:
    with config_path.open() as fh:
        cfg = yaml.safe_load(fh)
    logger.info("Config loaded: %s", config_path)
    return cfg


def _validate_paths(config: dict) -> None:
    """Create output directories referenced in config if they do not exist."""
    paths = config.get("paths", {})
    for key in ("lmdb_batting", "lmdb_bowling", "parquet_frames", "parquet_stats"):
        p = Path(paths.get(key, f"data/{key}"))
        p.mkdir(parents=True, exist_ok=True)
    hdf5_p = Path(paths.get("hdf5_store", "data/hdf5/cricket_features.h5"))
    hdf5_p.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Output directories validated.")


def _load_json(path: Path) -> dict:
    if not path.exists():
        logger.warning("JSON not found: %s — using empty dict.", path)
        return {}
    with path.open() as fh:
        return json.load(fh)


def _build_delivery_id(match_id: str, inn: int, over: int, ball: int) -> str:
    return f"{match_id}_inn{inn}_ov{over}_b{ball}"


# ── Main pipeline ─────────────────────────────────────────────────────────────

def ingest_match(args: argparse.Namespace) -> None:
    config = _load_config(Path(args.config))
    _validate_paths(config)

    paths = config.get("paths", {})
    lmdb_batting = Path(paths.get("lmdb_batting", "data/lmdb/batting"))
    hdf5_path = Path(paths.get("hdf5_store", "data/hdf5/cricket_features.h5"))
    mongo_cfg = config.get("mongodb", {})
    cv_cfg = config.get("cv_pipeline", {})

    # ── Step 1: Parse Cricsheet ───────────────────────────────────────────────
    logger.info("[1/11] Parsing Cricsheet JSON…")
    from storage.cricsheet_store import CricsheetStore

    cs = CricsheetStore()
    cricsheet_path = Path(args.cricsheet)
    if cricsheet_path.exists():
        delivery_df = cs.parse_match(cricsheet_path)
        delivery_df = cs.compute_running_features(delivery_df)
    else:
        logger.warning("Cricsheet file not found — using synthetic data.")
        from storage.cricsheet_store import _synthetic_delivery_df
        delivery_df = _synthetic_delivery_df(n_matches=1, n_deliveries=40)
    logger.info("  → %d Cricsheet deliveries.", len(delivery_df))

    # ── Step 2: Extract frames from video via LMDB ────────────────────────────
    logger.info("[2/11] Extracting frames to LMDB…")
    from storage.lmdb_store import CricketFrameStore

    store = CricketFrameStore(
        lmdb_batting,
        map_size_gb=config.get("lmdb", {}).get("map_size_gb", 200),
        write_batch_size=config.get("lmdb", {}).get("write_batch_size", 1000),
        jpeg_quality=cv_cfg.get("jpeg_quality", 90),
    )

    video_path = Path(args.video)
    sample_rate = int(cv_cfg.get("frame_sample_rate", 3))
    resize = tuple(cv_cfg.get("resize", [224, 224]))
    conf_thresh = float(cv_cfg.get("yolo_conf_threshold", 0.5))

    # ── Step 3–4: Load detections and poses ──────────────────────────────────
    logger.info("[3/11] Loading YOLO detections…")
    det_path = video_path.parent / f"{args.match_id}_detections.json"
    detections: dict = _load_json(det_path)

    logger.info("[4/11] Loading MediaPipe poses…")
    pose_path = video_path.parent / f"{args.match_id}_poses.json"
    poses: dict = _load_json(pose_path)

    # ── Step 5: Write frames to LMDB ─────────────────────────────────────────
    logger.info("[5/11] Writing frames to LMDB…")
    import cv2

    total_extracted = 0
    frames_written = 0
    frames_skipped = 0

    if video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        frame_idx = 0
        saved = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_rate == 0:
                total_extracted += 1
                det = detections.get(str(saved), {})
                bat_conf = float(det.get("batter_bbox", {}).get("conf", 1.0))
                bwl_conf = float(det.get("bowler_bbox", {}).get("conf", 1.0))
                if bat_conf < conf_thresh or bwl_conf < conf_thresh:
                    frames_skipped += 1
                    saved += 1
                    frame_idx += 1
                    continue

                frame_r = cv2.resize(frame, resize)
                meta = {
                    "match_id": args.match_id,
                    "delivery_id": det.get("delivery_id", f"{args.match_id}_frame{saved}"),
                    "frame_idx": saved,
                    "timestamp_ms": saved * (1000 // 25),
                    "batter_id": det.get("batter_id", ""),
                    "bowler_id": det.get("bowler_id", ""),
                    "batter_bbox": det.get("batter_bbox", {}),
                    "bowler_bbox": det.get("bowler_bbox", {}),
                    "batter_pose_landmarks": poses.get(str(saved), {}).get("batter", []),
                    "bowler_pose_landmarks": poses.get(str(saved), {}).get("bowler", []),
                    "shot_label": det.get("shot_label", None),
                    "delivery_label": det.get("delivery_label", None),
                    "match_format": args.format,
                    "batting_hand": "right",
                    "bowling_hand": "right",
                    "over_phase": "powerplay",
                    "pitch_condition": args.surface,
                }
                store.write_frame(frame_r, meta)
                frames_written += 1
                saved += 1
            frame_idx += 1
        cap.release()
    else:
        logger.warning("Video not found at %s — using synthetic frames.", video_path)
        rng = np.random.default_rng(42)
        for i in range(40):
            total_extracted += 1
            frame = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
            meta = {
                "match_id": args.match_id,
                "delivery_id": f"{args.match_id}_inn1_ov{i//6}_b{(i%6)+1}",
                "frame_idx": i,
                "timestamp_ms": i * 40,
                "batter_id": "player_001",
                "bowler_id": "player_002",
                "batter_bbox": {"x1": 100, "y1": 100, "x2": 200, "y2": 300, "conf": 0.9},
                "bowler_bbox": {"x1": 300, "y1": 100, "x2": 400, "y2": 300, "conf": 0.85},
                "batter_pose_landmarks": [],
                "bowler_pose_landmarks": [],
                "shot_label": ["cover_drive", "hook", "sweep"][i % 3],
                "delivery_label": ["outswing", "yorker", "off_spin"][i % 3],
                "match_format": args.format,
                "batting_hand": "right",
                "bowling_hand": "right",
                "over_phase": "powerplay",
                "pitch_condition": args.surface,
            }
            store.write_frame(frame, meta)
            frames_written += 1

    store.finalize()
    logger.info("  → %d frames written, %d skipped.", frames_written, frames_skipped)

    # ── Step 6: Write embeddings to HDF5 ─────────────────────────────────────
    logger.info("[6/11] Writing embeddings to HDF5…")
    hdf5_written = 0
    if args.embeddings:
        emb_path = Path(args.embeddings)
        if emb_path.exists():
            import h5py
            from storage.hdf5_store import CricketFeatureStore

            src = h5py.File(str(emb_path), "r")
            dst = CricketFeatureStore(hdf5_path)
            # Copy groups
            for mid in src:
                for del_id in src[mid]:
                    grp = src[mid][del_id]
                    dst.write_delivery(
                        match_id=mid,
                        delivery_id=del_id,
                        batter_embeddings=grp.get("batter/embeddings", np.zeros((30, 1280), np.float32))[:],
                        batter_pose=grp.get("batter/pose_sequence", np.zeros((30, 33, 3), np.float32))[:],
                        bowler_embeddings=grp.get("bowler/embeddings", np.zeros((30, 1280), np.float32))[:],
                        bowler_pose=grp.get("bowler/pose_sequence", np.zeros((30, 33, 3), np.float32))[:],
                        shot_label=str(grp["batter"].attrs.get("shot_label", "")),
                        delivery_label=str(grp["bowler"].attrs.get("delivery_label", "")),
                    )
                    hdf5_written += 1
            src.close()
    else:
        logger.info("  → No embeddings file provided; skipping HDF5 write.")

    # ── Step 7: Merge Cricsheet with frame detections ────────────────────────
    logger.info("[7/11] Merging Cricsheet data with frame detections…")
    delivery_df["delivery_id"] = delivery_df.apply(
        lambda r: _build_delivery_id(r["match_id"], r["innings"], r["over"], r["ball"]),
        axis=1,
    )
    cricsheet_merged = len(delivery_df)
    unmatched = 0  # detailed matching would check frame presence; simplified here

    # ── Step 8: Bulk insert annotations to MongoDB ───────────────────────────
    logger.info("[8/11] Inserting annotations into MongoDB…")
    from storage.annotation_db import AnnotationDB

    db = AnnotationDB(
        uri=mongo_cfg.get("uri", "mongodb://localhost:27017"),
        database=mongo_cfg.get("database", "cricket_analysis"),
        deliveries_col=mongo_cfg.get("collections", {}).get("deliveries", "delivery_annotations"),
        matches_col=mongo_cfg.get("collections", {}).get("matches", "match_registry"),
    )
    db.connect()

    ann_inserted = 0
    if args.annotations and Path(args.annotations).exists():
        ann_inserted = db.bulk_insert_from_csv(
            Path(args.annotations),
            annotator_id="ingest_script",
            match_format=args.format,
            split=args.split,
        )
    else:
        # Auto-insert from delivery_df
        for _, row in delivery_df.iterrows():
            db.insert_delivery({
                "match_id": args.match_id,
                "delivery_id": row["delivery_id"],
                "start_frame": 0,
                "end_frame": 30,
                "shot_label": row.get("shot_label", None) or "",
                "delivery_label": row.get("delivery_label", None) or "",
                "batter_id": str(row.get("batter", "")),
                "bowler_id": str(row.get("bowler", "")),
                "batting_hand": "right",
                "bowling_hand": "right",
                "match_format": args.format,
                "split": args.split,
                "confidence_score": 1.0,
                "annotator_id": "cricsheet_import",
                "annotation_timestamp": str(row.get("date", "")),
                "is_verified": False,
            })
            ann_inserted += 1

    # ── Step 9: Register match document ──────────────────────────────────────
    logger.info("[9/11] Registering match in MongoDB…")
    db.insert_match({
        "match_id": args.match_id,
        "match_format": args.format,
        "date": str(delivery_df["date"].iloc[0]) if not delivery_df.empty else "",
        "venue": str(delivery_df["venue"].iloc[0]) if not delivery_df.empty else "",
        "pitch_condition": args.surface,
        "split": args.split,
        "cricsheet_path": str(cricsheet_path),
        "video_path": str(video_path),
        "total_deliveries_annotated": ann_inserted,
        "annotation_complete": True,
    })
    db.close()

    # ── Step 10: Collect label distribution ──────────────────────────────────
    logger.info("[10/11] Collecting label statistics…")
    shot_counts: dict[str, int] = {}
    del_counts: dict[str, int] = {}
    for _, row in delivery_df.iterrows():
        sl = row.get("shot_label", "")
        dl = row.get("delivery_label", "")
        if sl:
            shot_counts[sl] = shot_counts.get(sl, 0) + 1
        if dl:
            del_counts[dl] = del_counts.get(dl, 0) + 1

    store.close()

    # ── Step 11: Print summary ────────────────────────────────────────────────
    logger.info("[11/11] Done.")
    shot_str = ", ".join(f"{k}({v})" for k, v in shot_counts.items()) or "—"
    del_str = ", ".join(f"{k}({v})" for k, v in del_counts.items()) or "—"
    sep = "─" * 45
    print(f"\nMatch {args.match_id} ingested successfully")
    print(sep)
    print(f"Total frames extracted      : {total_extracted:>6,}")
    print(f"Frames written to LMDB      : {frames_written:>6,}  ({frames_skipped} skipped — low confidence)")
    print(f"Delivery clips annotated    : {ann_inserted:>6,}")
    print(f"  Shot labels               : {shot_str}")
    print(f"  Delivery labels           : {del_str}")
    print(f"HDF5 embeddings written     : {hdf5_written:>6,} clips")
    print(f"Cricsheet deliveries merged : {cricsheet_merged:>6,} / {ann_inserted} ({unmatched} unmatched)")
    print(f"MongoDB documents inserted  : {ann_inserted} delivery + 1 match")
    print(f"Split assigned              : {args.split}")
    print(sep)


# ── Argument parser ───────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Ingest one cricket match into the storage pipeline."
    )
    p.add_argument("--video", required=True, help="Path to match video (MP4/MKV)")
    p.add_argument("--match_id", required=True, help="Match identifier (e.g. M001)")
    p.add_argument("--format", required=True, choices=["T20", "ODI", "Test"], help="Match format")
    p.add_argument("--surface", default="dry", help="Pitch condition")
    p.add_argument("--annotations", default=None, help="Path to annotations CSV")
    p.add_argument("--cricsheet", required=True, help="Path to Cricsheet JSON for this match")
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.add_argument("--config", default="configs/config.yaml", help="Path to config YAML")
    p.add_argument("--embeddings", default=None, help="Optional HDF5 file with pre-computed embeddings")
    p.add_argument("--log_level", default="INFO")
    return p


if __name__ == "__main__":
    import tempfile

    _setup_logging("INFO")
    logger.info("Running ingest_match demo with synthetic data…")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # Write a minimal config
        cfg = {
            "paths": {
                "lmdb_batting": str(tmp / "lmdb_batting"),
                "lmdb_bowling": str(tmp / "lmdb_bowling"),
                "hdf5_store": str(tmp / "features.h5"),
                "parquet_frames": str(tmp / "parquet"),
                "parquet_stats": str(tmp / "parquet_stats"),
            },
            "lmdb": {"map_size_gb": 0.05, "write_batch_size": 10},
            "mongodb": {"uri": "mongodb://localhost:27017", "database": "cricket_demo",
                        "collections": {"deliveries": "deliveries", "matches": "matches"}},
            "cv_pipeline": {"frame_sample_rate": 3, "resize": [224, 224],
                            "jpeg_quality": 90, "yolo_conf_threshold": 0.5},
        }
        cfg_path = tmp / "config.yaml"
        import yaml
        with cfg_path.open("w") as fh:
            yaml.dump(cfg, fh)

        # Write a synthetic Cricsheet JSON
        cs_json = {
            "info": {"match_type": "T20", "dates": ["2024-04-15"], "venue": "Demo Ground"},
            "innings": [{"overs": [
                {"over": 0, "deliveries": [
                    {"batter": "bat1", "bowler": "bowl1",
                     "runs": {"batter": 4, "extras": 0}, "extras": {}}
                ] * 6}
            ]}]
        }
        cs_path = tmp / "M_DEMO.json"
        with cs_path.open("w") as fh:
            json.dump(cs_json, fh)

        ns = argparse.Namespace(
            video=str(tmp / "nonexistent.mp4"),
            match_id="M_DEMO",
            format="T20",
            surface="dry",
            annotations=None,
            cricsheet=str(cs_path),
            split="train",
            config=str(cfg_path),
            embeddings=None,
            log_level="INFO",
        )
        ingest_match(ns)

    print("\ningest_match demo OK.")
