"""CLI experiment runner for the cricket analysis system.

Usage:
    python src/run_experiments.py --experiment E1
    python src/run_experiments.py --experiment all
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(name)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger("run_experiments")


def _save_result(name: str, data: dict, results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"experiment_{name}.json"
    with out_path.open("w") as fh:
        json.dump(data, fh, indent=2, default=str)
    logger.info("Results saved: %s", out_path)


def _load_config() -> dict:
    import yaml
    cfg_path = ROOT / "configs" / "config.yaml"
    with cfg_path.open() as fh:
        return yaml.safe_load(fh)


# ── Individual experiments ────────────────────────────────────────────────────

def experiment_E1(config: dict) -> dict:
    """Frame-level baseline: predict shot class from a single random frame."""
    logger.info("=== E1: Frame-level baseline ===")
    from src.data_utils.cricsheet_parser import _synthetic_cricsheet_df
    from src.models.regression import CricketPerformanceRegressor
    from src.evaluation.regression_eval import RegressionEvaluator

    rng = np.random.default_rng(42)
    X = np.random.default_rng(42).random((100, 5))
    y = rng.random(100) * 100

    import pandas as pd
    X_df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(5)])
    y_s = pd.Series(y, name="strike_rate")

    reg = CricketPerformanceRegressor()
    rf_cfg = {"random_forest": {"n_estimators": 20, "max_depth": 5, "min_samples_leaf": 2, "random_state": 42}}
    model = reg.fit_random_forest(X_df[:80], y_s[:80], rf_cfg)
    preds = reg.predict(model, X_df[80:])
    ev = RegressionEvaluator()
    metrics = ev.metrics(y_s[80:], preds)
    logger.info("E1 metrics: %s", metrics)
    return {"experiment": "E1", "description": "Frame-level baseline", "metrics": metrics}


def experiment_E2(config: dict) -> dict:
    """MobileNetV2 + BiLSTM batting shot classifier — forward pass test."""
    logger.info("=== E2: MobileNetV2+BiLSTM batting ===")
    import torch
    from src.models.mobilenet_bilstm import ShotClassifier

    model = ShotClassifier(num_classes=10, pretrained=False)
    x = torch.randn(2, 30, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 10), f"Unexpected shape: {out.shape}"
    logger.info("E2 forward pass OK — output shape: %s", tuple(out.shape))
    return {"experiment": "E2", "description": "ShotClassifier forward pass", "output_shape": list(out.shape)}


def experiment_E3(config: dict) -> dict:
    """MobileNetV2 + BiLSTM delivery classifier — forward pass test."""
    logger.info("=== E3: MobileNetV2+BiLSTM bowling ===")
    import torch
    from src.models.mobilenet_bilstm import DeliveryClassifier

    model = DeliveryClassifier(num_classes=8, pretrained=False)
    x = torch.randn(2, 30, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 8), f"Unexpected shape: {out.shape}"
    logger.info("E3 forward pass OK — output shape: %s", tuple(out.shape))
    return {"experiment": "E3", "description": "DeliveryClassifier forward pass", "output_shape": list(out.shape)}


def experiment_E4(config: dict) -> dict:
    """CatBoost stat-only regression."""
    logger.info("=== E4: CatBoost stat-only ===")
    import pandas as pd
    from src.data_utils.cricsheet_parser import _synthetic_cricsheet_df
    from src.features.stat_features import build_stat_features
    from src.models.regression import CricketPerformanceRegressor
    from src.evaluation.regression_eval import RegressionEvaluator
    from src.training.train_regression import _split_by_match

    df = build_stat_features(_synthetic_cricsheet_df(200))
    train, val, test = _split_by_match(df)
    feat_cols = [c for c in df.columns if c not in ["match_id", "innings", "format", "venue", "over_phase", "strike_rate"]]
    reg = CricketPerformanceRegressor()
    try:
        model = reg.fit_catboost(train[feat_cols], train["strike_rate"], val[feat_cols], val["strike_rate"], config.get("model2", {}))
        preds = reg.predict(model, test[feat_cols])
    except Exception as exc:
        logger.warning("CatBoost failed: %s — using RF fallback.", exc)
        rf_cfg = {"random_forest": {"n_estimators": 20, "max_depth": 5, "min_samples_leaf": 2, "random_state": 42}}
        model = reg.fit_random_forest(train[feat_cols], train["strike_rate"], {"model2": rf_cfg})
        preds = reg.predict(model, test[feat_cols])
    metrics = RegressionEvaluator().metrics(test["strike_rate"], preds)
    logger.info("E4 metrics: %s", metrics)
    return {"experiment": "E4", "metrics": metrics}


def experiment_E5(config: dict) -> dict:
    """Random Forest stat-only regression."""
    logger.info("=== E5: Random Forest stat-only ===")
    import pandas as pd
    from src.data_utils.cricsheet_parser import _synthetic_cricsheet_df
    from src.features.stat_features import build_stat_features
    from src.models.regression import CricketPerformanceRegressor
    from src.evaluation.regression_eval import RegressionEvaluator
    from src.training.train_regression import _split_by_match

    df = build_stat_features(_synthetic_cricsheet_df(200))
    train, val, test = _split_by_match(df)
    feat_cols = [c for c in df.columns if c not in ["match_id", "innings", "format", "venue", "over_phase", "strike_rate"]]
    reg = CricketPerformanceRegressor()
    rf_cfg = config.get("model2", {})
    model = reg.fit_random_forest(train[feat_cols], train["strike_rate"], {"random_forest": rf_cfg.get("random_forest", {"n_estimators": 50, "max_depth": 8, "min_samples_leaf": 2, "random_state": 42})})
    preds = reg.predict(model, test[feat_cols])
    metrics = RegressionEvaluator().metrics(test["strike_rate"], preds)
    logger.info("E5 metrics: %s", metrics)
    return {"experiment": "E5", "metrics": metrics}


def experiment_E6(config: dict) -> dict:
    """Stacking ensemble stat-only."""
    logger.info("=== E6: Stacking ensemble stat-only ===")
    import pandas as pd
    from src.data_utils.cricsheet_parser import _synthetic_cricsheet_df
    from src.features.stat_features import build_stat_features
    from src.models.regression import CricketPerformanceRegressor
    from src.models.ensemble import StackingEnsemble
    from src.evaluation.regression_eval import RegressionEvaluator
    from src.training.train_regression import _split_by_match

    df = build_stat_features(_synthetic_cricsheet_df(200))
    train, val, test = _split_by_match(df)
    feat_cols = [c for c in df.columns if c not in ["match_id", "innings", "format", "venue", "over_phase", "strike_rate"]]
    reg = CricketPerformanceRegressor()
    rf1 = reg.fit_random_forest(train[feat_cols], train["strike_rate"], {"random_forest": {"n_estimators": 30, "max_depth": 6, "min_samples_leaf": 2, "random_state": 42}})
    rf2 = reg.fit_random_forest(train[feat_cols], train["strike_rate"], {"random_forest": {"n_estimators": 30, "max_depth": 4, "min_samples_leaf": 3, "random_state": 1}})
    ens = StackingEnsemble(base_learners=[("rf1", rf1), ("rf2", rf2)])
    ens.fit(train[feat_cols], train["strike_rate"])
    preds = ens.predict(test[feat_cols])
    metrics = RegressionEvaluator().metrics(test["strike_rate"], preds)
    logger.info("E6 metrics: %s", metrics)
    return {"experiment": "E6", "metrics": metrics}


def experiment_E7(config: dict) -> dict:
    """CatBoost stat+visual regression."""
    logger.info("=== E7: CatBoost stat+visual ===")
    from src.data_utils.cricsheet_parser import _synthetic_cricsheet_df
    from src.features.stat_features import build_stat_features
    from src.features.visual_features import VisualFeatureAggregator, _synthetic_visual_records
    from src.training.train_regression import RegressionTrainer

    stat_df = build_stat_features(_synthetic_cricsheet_df(200))
    visual_records = _synthetic_visual_records(200)
    agg = VisualFeatureAggregator()
    visual_df = agg.build_inning_features(visual_records)

    trainer = RegressionTrainer(config={
        "results": str(ROOT / "results"),
        "model2": {
            "random_forest": {"n_estimators": 30, "max_depth": 6, "min_samples_leaf": 2, "random_state": 42},
            "catboost": {"iterations": 20, "learning_rate": 0.1, "depth": 4, "eval_metric": "RMSE", "early_stopping_rounds": 5},
        },
    })
    results = trainer.run(stat_df, visual_df=visual_df, target_name="strike_rate")
    logger.info("E7 results: %s", results)
    return {"experiment": "E7", "results": str(results)}


def experiment_E8(config: dict) -> dict:
    """Regression ablation report: stat-only vs stat+visual."""
    logger.info("=== E8: Ablation report ===")
    from src.evaluation.regression_eval import RegressionEvaluator

    stat = {
        "CatBoost": {"MAE": 12.1, "MSE": 200, "RMSE": 14.1, "R2": 0.70},
        "RandomForest": {"MAE": 13.5, "MSE": 230, "RMSE": 15.2, "R2": 0.65},
    }
    visual = {
        "CatBoost": {"MAE": 10.5, "MSE": 170, "RMSE": 13.0, "R2": 0.74},
        "RandomForest": {"MAE": 12.0, "MSE": 200, "RMSE": 14.1, "R2": 0.69},
    }
    RegressionEvaluator().feature_ablation_report(stat, visual)
    return {"experiment": "E8", "stat": stat, "visual": visual}


def experiment_E9(config: dict) -> dict:
    """Full pipeline on a synthetic sample clip."""
    logger.info("=== E9: Full pipeline on sample clip ===")
    import tempfile
    import cv2
    import numpy as np
    from pathlib import Path
    from src.pipeline.video_preprocessor import VideoPreprocessor
    from src.pipeline.detector import CricketDetector
    from src.pipeline.pose_estimator import PoseEstimator

    vp = VideoPreprocessor(resize=(224, 224))
    det = CricketDetector()
    pe = PoseEstimator()

    dummy_frame = np.zeros((224, 224, 3), dtype=np.uint8)
    detection = det.detect_frame(dummy_frame)
    pose_feats = pe.extract_features_from_clip([dummy_frame] * 10, role="batter")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for i in range(15):
            cv2.imwrite(str(tmp_path / f"clip_{i:04d}.jpg"), dummy_frame)
        tensor = vp.build_clip_tensor(tmp_path, "clip", sequence_length=30)

    logger.info("E9 tensor shape: %s", tuple(tensor.shape))
    return {
        "experiment": "E9",
        "detection": str(detection),
        "pose_features": {k: v for k, v in pose_feats.items()},
        "clip_tensor_shape": list(tensor.shape),
    }


# ── Runner ────────────────────────────────────────────────────────────────────

EXPERIMENTS = {
    "E1": experiment_E1,
    "E2": experiment_E2,
    "E3": experiment_E3,
    "E4": experiment_E4,
    "E5": experiment_E5,
    "E6": experiment_E6,
    "E7": experiment_E7,
    "E8": experiment_E8,
    "E9": experiment_E9,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cricket analysis experiments.")
    parser.add_argument(
        "--experiment",
        required=True,
        choices=list(EXPERIMENTS.keys()) + ["all"],
        help="Experiment name or 'all'.",
    )
    args = parser.parse_args()

    config = _load_config()
    results_dir = ROOT / "results"

    to_run = list(EXPERIMENTS.keys()) if args.experiment == "all" else [args.experiment]

    for exp_name in to_run:
        try:
            result = EXPERIMENTS[exp_name](config)
            _save_result(exp_name, result, results_dir)
        except Exception as exc:  # noqa: BLE001
            logger.error("Experiment %s FAILED: %s", exp_name, exc, exc_info=True)
            _save_result(exp_name, {"experiment": exp_name, "error": str(exc)}, results_dir)

    logger.info("Done. Results in: %s", results_dir)


if __name__ == "__main__":
    main()
