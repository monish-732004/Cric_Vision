"""Full preprocessing orchestrator: VideoPreprocessor → PosePreprocessor → FeatureEngineer → SequenceProcessor → DataValidator."""
from __future__ import annotations
import logging
import time
from pathlib import Path
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)

class PreprocessingPipeline:
    """
    Chains all preprocessing steps with per-step timing.
    Usage:
        pipeline = PreprocessingPipeline()
        result = pipeline.run(video_path="clip.mp4", action_type="batting")
    Returns dict: {feature_matrix, joint_angles, phases, meta, timing_ms}
    """

    def __init__(self, config: Optional[dict] = None):
        # Auto-load configs/preprocessing.yaml when no config dict is supplied.
        # This means PreprocessingPipeline() (no args) picks up the YAML values.
        if config is None:
            config = self._load_yaml_config()

        cfg = config or {}
        self.target_fps        = cfg.get("target_fps",            30)
        self.max_frames        = cfg.get("max_frames",            90)   # was 300
        self.output_size       = tuple(cfg.get("output_size",     [256, 256]))
        self.quality_threshold = cfg.get("quality_threshold",     20.0) # was 100.0
        # Support both YAML key names: sequence_target_length (YAML) and pad_target_length (legacy)
        self.pad_target_length = cfg.get("sequence_target_length",
                                 cfg.get("pad_target_length",     90))  # was 300
        self.per_phase_length  = cfg.get("per_phase_length",      22)   # was 75

        # Load PoseExtractor once so the MediaPipe model isn't reloaded per clip
        try:
            from src.coaching.pose_extractor import PoseExtractor
            self._pose_extractor = PoseExtractor()
            logger.info("PoseExtractor initialised (model loaded once)")
        except Exception as exc:
            logger.warning("PoseExtractor unavailable (%s) — will use synthetic landmarks", exc)
            self._pose_extractor = None

    @staticmethod
    def _load_yaml_config() -> dict:
        """Load preprocessing config: preprocessing.yaml takes priority over model_config.yaml."""
        import yaml
        here = Path(__file__).resolve()
        for parent in [here.parent, here.parent.parent, here.parent.parent.parent]:
            for fname in ["preprocessing.yaml", "model_config.yaml"]:
                yaml_path = parent / "configs" / fname
                if yaml_path.exists():
                    with open(yaml_path, encoding="utf-8") as f:
                        data = yaml.safe_load(f) or {}
                    cfg = data if fname == "preprocessing.yaml" else data.get("preprocessing", {})
                    if cfg:
                        logger.info("Loaded preprocessing config from %s", yaml_path)
                        return cfg
        logger.warning("No preprocessing config found — using built-in defaults")
        return {}

    def run(self, video_path: str, action_type: str = "batting") -> dict:
        from src.preprocessing.video_preprocessor import VideoPreprocessor
        from src.preprocessing.pose_preprocessor import PosePreprocessor
        from src.preprocessing.feature_engineer import FeatureEngineer
        from src.preprocessing.sequence_processor import SequenceProcessor
        from src.preprocessing.data_validator import DataValidator

        timing: dict[str, float] = {}

        # Step 1 — Video preprocessing
        t0 = time.perf_counter()
        vp = VideoPreprocessor(
            target_fps=self.target_fps,
            max_frames=self.max_frames,
            output_size=self.output_size,
            quality_threshold=self.quality_threshold,
        )
        video_result = vp.preprocess(video_path)
        frames = video_result["frames"]
        timing["video_ms"] = (time.perf_counter() - t0) * 1000
        logger.info("Step 1 video: %d frames in %.0fms", len(frames), timing["video_ms"])

        if len(frames) < 2:
            raise ValueError(
                f"Too few usable frames ({len(frames)}) after quality filtering — "
                "clip may be too short or entirely blurry. Lower quality_threshold or re-clip."
            )

        # Step 2 — Pose extraction (optional — uses coaching PoseExtractor if available)
        t0 = time.perf_counter()
        landmarks_raw = None
        visibility_mask = None
        if self._pose_extractor is not None:
            try:
                pose_result = self._pose_extractor.extract(frames)
                landmarks_raw    = pose_result["landmarks"]      # (N, 33, 4)
                visibility_mask  = pose_result["visibility_mask"] # (N,)
            except Exception as exc:
                logger.warning("PoseExtractor failed (%s) — using synthetic landmarks", exc)
        if landmarks_raw is None:
            N = len(frames)
            landmarks_raw   = np.random.rand(N, 33, 4).astype(np.float32)
            landmarks_raw[:, :, 3] = 0.9
            visibility_mask = np.ones(N, dtype=bool)
        timing["pose_ms"] = (time.perf_counter() - t0) * 1000
        logger.info("Step 2 pose: %.0fms", timing["pose_ms"])

        # Step 3 — Clean + normalize landmarks
        t0 = time.perf_counter()
        pp = PosePreprocessor()
        landmarks_clean = pp.clean(landmarks_raw, visibility_mask)
        landmarks_norm  = pp.normalize_to_body(landmarks_clean)  # (N, 33, 3)
        _ = pp.detect_outlier_frames(landmarks_norm)
        timing["pose_clean_ms"] = (time.perf_counter() - t0) * 1000
        logger.info("Step 3 pose clean: %.0fms", timing["pose_clean_ms"])

        # Step 4 — Feature engineering
        t0 = time.perf_counter()
        fe = FeatureEngineer()
        feat_result    = fe.compute_all_features(landmarks_norm)
        feature_matrix = feat_result["feature_matrix"]   # (N, D)
        joint_angles   = feat_result["joint_angles"]
        timing["features_ms"] = (time.perf_counter() - t0) * 1000
        logger.info("Step 4 features: shape %s in %.0fms", feature_matrix.shape, timing["features_ms"])

        # Step 5 — Phase segmentation (optional)
        t0 = time.perf_counter()
        phases: dict = {}
        try:
            from src.coaching.sequence_aligner import SequenceAligner
            aligner = SequenceAligner()
            phases = aligner.segment_phases(joint_angles, action_type)
        except Exception as exc:
            logger.debug("Phase segmentation skipped: %s", exc)
        timing["phases_ms"] = (time.perf_counter() - t0) * 1000

        # Step 6 — Sequence processor
        t0 = time.perf_counter()
        sp = SequenceProcessor()
        if phases:
            try:
                feature_matrix = sp.align_to_phase(feature_matrix, phases, self.per_phase_length)
            except Exception:
                feature_matrix, _ = sp.pad_or_truncate(feature_matrix, self.pad_target_length)
        else:
            feature_matrix, _ = sp.pad_or_truncate(feature_matrix, self.pad_target_length)
        timing["sequence_ms"] = (time.perf_counter() - t0) * 1000
        logger.info("Step 6 sequence: shape %s in %.0fms", feature_matrix.shape, timing["sequence_ms"])

        # Step 7 — Validate
        t0 = time.perf_counter()
        dv = DataValidator()
        dv.validate_feature_matrix(feature_matrix)
        timing["validate_ms"] = (time.perf_counter() - t0) * 1000

        timing["total_ms"] = sum(timing.values())
        logger.info("Pipeline total: %.0fms", timing["total_ms"])

        return {
            "feature_matrix": feature_matrix,
            "joint_angles":   joint_angles,
            "phases":         phases,
            "meta": {
                "source_fps":    video_result["source_fps"],
                "target_fps":    video_result["target_fps"],
                "total_frames":  video_result["total_frames_sampled"],
                "quality_report": video_result["quality_report"],
                "action_type":   action_type,
            },
            "timing_ms": timing,
        }
