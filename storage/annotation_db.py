"""MongoDB annotation store for cricket delivery and match documents."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class AnnotationDB:
    """MongoDB-backed store for cricket delivery annotations and match metadata.

    Args:
        uri: MongoDB connection URI.
        database: Database name.
        deliveries_col: Collection name for per-delivery documents.
        matches_col: Collection name for per-match documents.
    """

    def __init__(
        self,
        uri: str = "mongodb://localhost:27017",
        database: str = "cricket_analysis",
        deliveries_col: str = "delivery_annotations",
        matches_col: str = "match_registry",
    ) -> None:
        self._uri = uri
        self._database = database
        self._deliveries_col_name = deliveries_col
        self._matches_col_name = matches_col
        self._client = None
        self._db = None
        self._deliveries = None
        self._matches = None
        self._connected = False

    def connect(self) -> None:
        """Open a MongoDB connection and ensure indexes exist."""
        try:
            from pymongo import MongoClient, ASCENDING  # type: ignore

            self._client = MongoClient(self._uri, serverSelectionTimeoutMS=3000)
            # Ping to confirm connection
            self._client.admin.command("ping")
            self._db = self._client[self._database]
            self._deliveries = self._db[self._deliveries_col_name]
            self._matches = self._db[self._matches_col_name]
            self._ensure_indexes()
            self._connected = True
            logger.info("Connected to MongoDB: %s / %s", self._uri, self._database)
        except Exception as exc:  # noqa: BLE001
            logger.warning("MongoDB unavailable (%s) — stub mode active.", exc)
            self._connected = False
            self._stub_store: list[dict] = []
            self._stub_matches: list[dict] = []

    def _ensure_indexes(self) -> None:
        from pymongo import ASCENDING

        self._deliveries.create_index([("delivery_id", ASCENDING)], unique=True)
        for field in ("match_id", "shot_label", "delivery_label", "split", "is_verified"):
            self._deliveries.create_index([(field, ASCENDING)])
        self._matches.create_index([("match_id", ASCENDING)], unique=True)
        logger.debug("MongoDB indexes ensured.")

    # ── Insert / bulk insert ──────────────────────────────────────────────────

    def insert_delivery(self, doc: dict) -> None:
        """Upsert a single delivery document."""
        if self._connected:
            self._deliveries.replace_one(
                {"delivery_id": doc["delivery_id"]}, doc, upsert=True
            )
        else:
            self._stub_store = [d for d in self._stub_store if d.get("delivery_id") != doc.get("delivery_id")]
            self._stub_store.append(doc)

    def insert_match(self, doc: dict) -> None:
        """Upsert a match-level document."""
        if self._connected:
            self._matches.replace_one({"match_id": doc["match_id"]}, doc, upsert=True)
        else:
            self._stub_matches = [m for m in self._stub_matches if m.get("match_id") != doc.get("match_id")]
            self._stub_matches.append(doc)

    def bulk_insert_from_csv(
        self,
        csv_path: Path,
        annotator_id: str = "import",
        match_format: str = "T20",
        split: str = "train",
    ) -> int:
        """Import delivery annotations from a CSV file.

        Required columns:
            match_id, delivery_id, start_frame, end_frame, shot_label,
            delivery_label, batter_id, bowler_id, batting_hand, bowling_hand,
            confidence_score

        Returns the number of documents inserted/updated.
        """
        df = pd.read_csv(csv_path)
        now = datetime.now(timezone.utc).isoformat()
        docs = []
        for _, row in df.iterrows():
            docs.append({
                "match_id": str(row["match_id"]),
                "delivery_id": str(row["delivery_id"]),
                "start_frame": int(row.get("start_frame", 0)),
                "end_frame": int(row.get("end_frame", 0)),
                "shot_label": str(row.get("shot_label", "")),
                "delivery_label": str(row.get("delivery_label", "")),
                "batter_id": str(row.get("batter_id", "")),
                "bowler_id": str(row.get("bowler_id", "")),
                "batting_hand": str(row.get("batting_hand", "right")),
                "bowling_hand": str(row.get("bowling_hand", "right")),
                "match_format": match_format,
                "split": split,
                "confidence_score": float(row.get("confidence_score", 1.0)),
                "annotator_id": annotator_id,
                "annotation_timestamp": now,
                "is_verified": False,
            })
        for doc in docs:
            self.insert_delivery(doc)
        logger.info("Bulk inserted %d annotations from %s.", len(docs), csv_path)
        return len(docs)

    # ── Query API ─────────────────────────────────────────────────────────────

    def _query(self, collection_name: str, query: dict) -> list[dict]:
        if self._connected:
            col = self._deliveries if collection_name == "deliveries" else self._matches
            return list(col.find(query, {"_id": 0}))
        src = self._stub_store if collection_name == "deliveries" else self._stub_matches
        return [
            d for d in src
            if all(d.get(k) == v for k, v in query.items())
        ]

    def get_clips_by_shot_label(
        self, label: str, split: Optional[str] = None
    ) -> list[dict]:
        """Return delivery documents matching a shot label."""
        q: dict = {"shot_label": label}
        if split:
            q["split"] = split
        return self._query("deliveries", q)

    def get_clips_by_delivery_label(
        self, label: str, split: Optional[str] = None
    ) -> list[dict]:
        """Return delivery documents matching a delivery label."""
        q: dict = {"delivery_label": label}
        if split:
            q["split"] = split
        return self._query("deliveries", q)

    def get_match_clips(self, match_id: str) -> list[dict]:
        """Return all annotated deliveries for a match."""
        return self._query("deliveries", {"match_id": match_id})

    def get_train_split_clips(self, task: str) -> list[dict]:
        """Return all train-split clips for ``task`` (``"batting"`` or ``"bowling"``)."""
        q: dict = {"split": "train"}
        if task == "batting":
            q["shot_label"] = {"$exists": True} if self._connected else None
        elif task == "bowling":
            q["delivery_label"] = {"$exists": True} if self._connected else None
        if not self._connected:
            q.pop("shot_label", None)
            q.pop("delivery_label", None)
        return self._query("deliveries", q)

    def get_split_statistics(self) -> dict[str, Any]:
        """Return ``{split: {shot_label: count, delivery_label: count}}``."""
        src = self._stub_store if not self._connected else []
        if self._connected:
            src = list(self._deliveries.find({}, {"_id": 0}))
        result: dict = {}
        for doc in src:
            sp = doc.get("split", "unknown")
            result.setdefault(sp, {"shot": {}, "delivery": {}})
            sl = doc.get("shot_label", "")
            dl = doc.get("delivery_label", "")
            if sl:
                result[sp]["shot"][sl] = result[sp]["shot"].get(sl, 0) + 1
            if dl:
                result[sp]["delivery"][dl] = result[sp]["delivery"].get(dl, 0) + 1
        return result

    def get_unverified_clips(
        self, annotator_id: Optional[str] = None
    ) -> list[dict]:
        """Return clips pending verification."""
        q: dict = {"is_verified": False}
        if annotator_id:
            q["annotator_id"] = annotator_id
        return self._query("deliveries", q)

    def mark_verified(self, delivery_id: str, verified_by: str) -> None:
        """Mark a delivery as verified."""
        now = datetime.now(timezone.utc).isoformat()
        if self._connected:
            self._deliveries.update_one(
                {"delivery_id": delivery_id},
                {"$set": {"is_verified": True, "verified_by": verified_by, "verified_at": now}},
            )
        else:
            for doc in self._stub_store:
                if doc.get("delivery_id") == delivery_id:
                    doc["is_verified"] = True
                    doc["verified_by"] = verified_by
                    doc["verified_at"] = now
                    break

    def export_to_dataframe(self, split: str, task: str) -> pd.DataFrame:
        """Export all documents for a split/task to a pandas DataFrame."""
        q: dict = {"split": split}
        docs = self._query("deliveries", q)
        return pd.DataFrame(docs)

    def close(self) -> None:
        if self._client:
            self._client.close()


if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.INFO)

    db = AnnotationDB()
    db.connect()  # will fall back to stub if Mongo is unavailable

    # Insert synthetic delivery documents
    for i in range(10):
        db.insert_delivery({
            "match_id": "M001",
            "delivery_id": f"M001_inn1_ov0_b{i}",
            "start_frame": i * 30,
            "end_frame": i * 30 + 30,
            "shot_label": ["cover_drive", "hook", "sweep"][i % 3],
            "delivery_label": ["outswing", "yorker", "off_spin"][i % 3],
            "batter_id": "player_007",
            "bowler_id": "player_003",
            "batting_hand": "right",
            "bowling_hand": "right",
            "match_format": "T20",
            "split": "train",
            "confidence_score": 0.9,
            "annotator_id": "annotator_01",
            "annotation_timestamp": "2026-10-12T12:00:00Z",
            "is_verified": False,
        })

    db.insert_match({
        "match_id": "M001",
        "match_format": "T20",
        "date": "2024-04-15",
        "venue": "Wankhede",
        "team1": "MI",
        "team2": "CSK",
        "split": "train",
        "annotation_complete": True,
    })

    covers = db.get_clips_by_shot_label("cover_drive")
    print(f"cover_drive clips: {len(covers)}")

    stats = db.get_split_statistics()
    print(f"Split stats: {stats}")

    # Bulk insert from CSV
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "annotations.csv"
        pd.DataFrame([{
            "match_id": "M002",
            "delivery_id": "M002_inn1_ov0_b0",
            "start_frame": 0,
            "end_frame": 30,
            "shot_label": "flick",
            "delivery_label": "inswing",
            "batter_id": "p1",
            "bowler_id": "p2",
            "batting_hand": "left",
            "bowling_hand": "right",
            "confidence_score": 0.88,
        }]).to_csv(csv_path, index=False)
        n = db.bulk_insert_from_csv(csv_path)
        print(f"CSV bulk insert: {n} docs")

    df = db.export_to_dataframe("train", "batting")
    print(f"Exported DataFrame shape: {df.shape}")
    db.close()
    print("annotation_db demo OK.")
