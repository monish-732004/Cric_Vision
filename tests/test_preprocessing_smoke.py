"""Smoke test for preprocessing pipeline."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from src.preprocessing.feature_engineer import FeatureEngineer
from src.preprocessing.pose_preprocessor import PosePreprocessor
from src.preprocessing.sequence_processor import SequenceProcessor
from src.preprocessing.data_validator import DataValidator


def test_preprocessing_pipeline():
    N = 60
    np.random.seed(0)
    landmarks_raw = np.random.rand(N, 33, 4).astype(np.float32)
    landmarks_raw[:, :, 3] = 0.8
    visibility_mask = np.ones(N, dtype=bool)

    preprocessor = PosePreprocessor()
    landmarks_clean = preprocessor.clean(landmarks_raw, visibility_mask)
    landmarks_norm  = preprocessor.normalize_to_body(landmarks_clean)
    assert landmarks_norm.shape == (N, 33, 3), f"Expected ({N}, 33, 3), got {landmarks_norm.shape}"
    assert not np.isnan(landmarks_norm).any(), "NaN in normalized landmarks"

    engineer = FeatureEngineer()
    features = engineer.compute_all_features(landmarks_norm)
    assert "joint_angles" in features
    assert "feature_matrix" in features
    assert features["feature_matrix"].shape[0] == N

    processor = SequenceProcessor()
    padded, mask = processor.pad_or_truncate(features["feature_matrix"], target_length=300)
    assert padded.shape == (300, features["feature_matrix"].shape[1])
    assert mask.shape == (300,)
    assert mask[:N].all()
    assert not mask[N:].any()

    validator = DataValidator()
    assert validator.validate_feature_matrix(padded)

    print(f"✅ Preprocessing smoke test passed — feature matrix shape: {padded.shape}")


if __name__ == "__main__":
    test_preprocessing_pipeline()
