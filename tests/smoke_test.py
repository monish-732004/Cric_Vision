"""Smoke test: imports, forward passes, and config validation.

Run with:
    python tests/smoke_test.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd


def _check(name: str, condition: bool, msg: str = "") -> None:
    if not condition:
        print(f"  ✗ FAIL: {name} — {msg}")
        sys.exit(1)
    print(f"  ✓ {name}")


def test_imports() -> None:
    print("\n[1] Module imports")
    import src.pipeline.video_preprocessor
    _check("video_preprocessor import", True)
    import src.pipeline.detector
    _check("detector import", True)
    import src.pipeline.tracker
    _check("tracker import", True)
    import src.pipeline.pose_estimator
    _check("pose_estimator import", True)
    import src.models.mobilenet_bilstm
    _check("mobilenet_bilstm import", True)
    import src.models.regression
    _check("regression import", True)
    import src.models.ensemble
    _check("ensemble import", True)
    import src.features.stat_features
    _check("stat_features import", True)
    import src.features.visual_features
    _check("visual_features import", True)
    import src.data_utils.cricsheet_parser
    _check("cricsheet_parser import", True)
    import src.data_utils.augmentation
    _check("augmentation import", True)
    import src.training.train_classifier
    _check("train_classifier import", True)
    import src.training.train_regression
    _check("train_regression import", True)
    import src.evaluation.classification_eval
    _check("classification_eval import", True)
    import src.evaluation.regression_eval
    _check("regression_eval import", True)


def test_classifier_forward_pass() -> None:
    print("\n[2] CricketActionClassifier forward pass")
    import torch
    from src.models.mobilenet_bilstm import CricketActionClassifier

    torch.manual_seed(42)
    model = CricketActionClassifier(num_classes=10, pretrained=False)
    x = torch.randn(2, 30, 3, 224, 224)
    out = model(x)
    _check(
        "Output shape (2, 10)",
        out.shape == (2, 10),
        f"got {tuple(out.shape)}",
    )
    _check(
        "Log-probabilities summing to ≤0",
        bool((out <= 0).all()),
        "expected log-probs",
    )


def test_regression_models() -> None:
    print("\n[3] CatBoost + Random Forest fit and predict")
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.random((50, 8)), columns=[f"f{i}" for i in range(8)])
    y = pd.Series(rng.random(50) * 100)

    from src.models.regression import CricketPerformanceRegressor

    reg = CricketPerformanceRegressor()
    rf_cfg = {"random_forest": {"n_estimators": 10, "max_depth": 3, "min_samples_leaf": 1, "random_state": 42}}
    rf = reg.fit_random_forest(X, y, rf_cfg)
    preds = reg.predict(rf, X)
    _check("RF preds shape (50,)", preds.shape == (50,), f"got {preds.shape}")

    try:
        from catboost import CatBoostRegressor
        cb_cfg = {"catboost": {"iterations": 5, "learning_rate": 0.1, "depth": 2, "eval_metric": "RMSE", "early_stopping_rounds": 3}}
        cb = reg.fit_catboost(X[:40], y[:40], X[40:], y[40:], {"model2": cb_cfg, **cb_cfg})
        cb_preds = reg.predict(cb, X)
        _check("CatBoost preds shape (50,)", cb_preds.shape == (50,), f"got {cb_preds.shape}")
    except ImportError:
        print("  ⚠ CatBoost not installed — skipping CatBoost sub-check.")


def test_video_preprocessor() -> None:
    print("\n[4] VideoPreprocessor.build_clip_tensor")
    import cv2
    from src.pipeline.video_preprocessor import VideoPreprocessor

    vp = VideoPreprocessor(resize=(224, 224))
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for i in range(20):
            dummy = np.zeros((224, 224, 3), dtype=np.uint8)
            cv2.imwrite(str(tmp_path / f"test_{i:04d}.jpg"), dummy)
        tensor = vp.build_clip_tensor(tmp_path, "test", sequence_length=30)

    import torch
    _check(
        "Clip tensor shape (30, 3, 224, 224)",
        tensor.shape == torch.Size([30, 3, 224, 224]),
        f"got {tuple(tensor.shape)}",
    )


def test_config_keys() -> None:
    print("\n[5] Config key validation")
    import yaml

    cfg_path = ROOT / "configs" / "config.yaml"
    _check("config.yaml exists", cfg_path.exists(), str(cfg_path))
    with cfg_path.open() as fh:
        cfg = yaml.safe_load(fh)

    required_top = ["paths", "cv_pipeline", "model1", "model2", "shot_classes", "delivery_classes"]
    for key in required_top:
        _check(f"config['{key}'] present", key in cfg, f"missing key '{key}'")

    required_paths = ["raw_videos", "cricsheet", "frames", "annotations", "features", "splits", "checkpoints", "results"]
    for key in required_paths:
        _check(f"paths['{key}'] present", key in cfg["paths"], f"missing paths key '{key}'")

    _check("10 shot classes", len(cfg["shot_classes"]) == 10, f"got {len(cfg['shot_classes'])}")
    _check("8 delivery classes", len(cfg["delivery_classes"]) == 8, f"got {len(cfg['delivery_classes'])}")


def test_cricsheet_parser() -> None:
    print("\n[6] CricsheetParser synthetic data")
    from src.data_utils.cricsheet_parser import CricsheetParser, _synthetic_cricsheet_df
    from src.features.stat_features import build_stat_features

    df = _synthetic_cricsheet_df(50)
    _check("Synthetic DF non-empty", len(df) > 0, "empty")
    _check("strike_rate column", "strike_rate" in df.columns)

    parser = CricsheetParser()
    target = parser.compute_target(df, "strike_rate")
    _check("Target shape", len(target) == len(df))

    enriched = build_stat_features(df)
    _check("Stat features built", len(enriched.columns) > len(df.columns))


def test_pose_estimator() -> None:
    print("\n[7] PoseEstimator stub features")
    from src.pipeline.pose_estimator import PoseEstimator

    pe = PoseEstimator()
    dummy_frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(10)]
    batter_feats = pe.extract_features_from_clip(dummy_frames, role="batter")
    _check(
        "Batting features dict",
        all(k in batter_feats for k in ["foot_spread", "body_rotation", "head_stability"]),
        str(list(batter_feats.keys())),
    )
    bowler_feats = pe.extract_features_from_clip(dummy_frames, role="bowler")
    _check(
        "Bowling features dict",
        all(k in bowler_feats for k in ["stride_length", "arm_angle_at_release"]),
        str(list(bowler_feats.keys())),
    )


def main() -> None:
    print("=" * 60)
    print("Cricket Analysis System — Smoke Test")
    print("=" * 60)

    test_imports()
    test_classifier_forward_pass()
    test_regression_models()
    test_video_preprocessor()
    test_config_keys()
    test_cricsheet_parser()
    test_pose_estimator()

    print("\n" + "=" * 60)
    print("✓ All smoke tests passed")
    print("=" * 60)


if __name__ == "__main__":
    main()
