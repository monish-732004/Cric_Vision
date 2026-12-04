"""Training loop for CatBoost + RF + Stacking regression models."""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd

np.random.seed(42)
random.seed(42)

logger = logging.getLogger(__name__)


def _split_by_match(
    df: pd.DataFrame,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split *df* by match_id to prevent data leakage."""
    rng = np.random.default_rng(seed)
    match_ids = df["match_id"].unique()
    rng.shuffle(match_ids)
    n = len(match_ids)
    n_test = max(1, int(n * test_frac))
    n_val = max(1, int(n * val_frac))
    test_ids = set(match_ids[:n_test])
    val_ids = set(match_ids[n_test: n_test + n_val])
    train_ids = set(match_ids[n_test + n_val:])
    return (
        df[df["match_id"].isin(train_ids)].reset_index(drop=True),
        df[df["match_id"].isin(val_ids)].reset_index(drop=True),
        df[df["match_id"].isin(test_ids)].reset_index(drop=True),
    )


class RegressionTrainer:
    """Manages train/val/test splits and two experimental tracks for regression."""

    def __init__(self, config: dict) -> None:
        self.config = config
        self.results_dir = Path(config.get("results", "results"))
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        stat_df: pd.DataFrame,
        visual_df: pd.DataFrame | None = None,
        target_name: str = "strike_rate",
    ) -> dict:
        """Run E1 (stat-only) and E2 (stat+visual) experiments.

        Returns:
            Dict mapping track → model → metrics.
        """
        from src.data_utils.cricsheet_parser import CricsheetParser
        from src.models.regression import CricketPerformanceRegressor
        from src.models.ensemble import StackingEnsemble
        from src.evaluation.regression_eval import RegressionEvaluator

        parser = CricsheetParser()
        target = parser.compute_target(stat_df, target_name)
        stat_df = stat_df.copy()
        stat_df["__target__"] = target

        tracks: dict[str, pd.DataFrame] = {"E1_stat": stat_df}

        if visual_df is not None and not visual_df.empty:
            from src.features.visual_features import VisualFeatureAggregator
            agg = VisualFeatureAggregator()
            merged = agg.merge_with_stat_features(stat_df, visual_df)
            tracks["E2_stat_visual"] = merged

        evaluator = RegressionEvaluator()
        reg = CricketPerformanceRegressor()
        comparison_rows = []
        all_results: dict = {}

        for track_name, df in tracks.items():
            logger.info("=== Track: %s ===", track_name)
            train, val, test = _split_by_match(df)

            feature_cols = [
                c for c in df.columns
                if c not in ["match_id", "innings", "__target__", "format", "venue", "over_phase"]
            ]
            X_train = train[feature_cols]
            y_train = train["__target__"]
            X_val = val[feature_cols]
            y_val = val["__target__"]
            X_test = test[feature_cols]
            y_test = test["__target__"]

            track_results: dict = {}

            # ── CatBoost ──────────────────────────────────────────
            try:
                cb_model = reg.fit_catboost(X_train, y_train, X_val, y_val, self.config.get("model2", {}))
                cb_preds = reg.predict(cb_model, X_test)
                cb_metrics = evaluator.metrics(y_test, cb_preds)
                track_results["catboost"] = cb_metrics
                comparison_rows.append({"model": "CatBoost", "track": track_name, **cb_metrics})
                logger.info("CatBoost [%s]: %s", track_name, cb_metrics)
            except Exception as exc:  # noqa: BLE001
                logger.warning("CatBoost failed for %s: %s", track_name, exc)
                cb_model = None

            # ── Random Forest ─────────────────────────────────────
            rf_model = reg.fit_random_forest(X_train, y_train, self.config.get("model2", {}))
            rf_preds = reg.predict(rf_model, X_test)
            rf_metrics = evaluator.metrics(y_test, rf_preds)
            track_results["random_forest"] = rf_metrics
            comparison_rows.append({"model": "RandomForest", "track": track_name, **rf_metrics})
            logger.info("Random Forest [%s]: %s", track_name, rf_metrics)

            # ── Stacking Ensemble ─────────────────────────────────
            base_learners = [("random_forest", rf_model)]
            if cb_model is not None:
                base_learners.insert(0, ("catboost", cb_model))

            ens = StackingEnsemble(base_learners=base_learners)
            ens.fit(X_train, y_train)
            ens_preds = ens.predict(X_test)
            ens_metrics = evaluator.metrics(y_test, ens_preds)
            track_results["stacking"] = ens_metrics
            comparison_rows.append({"model": "Stacking", "track": track_name, **ens_metrics})
            logger.info("Stacking [%s]: %s", track_name, ens_metrics)

            # Save predictions
            pred_df = pd.DataFrame({
                "match_id": test["match_id"].values,
                "y_true": y_test.values,
                "catboost": cb_preds if cb_model is not None else np.nan,
                "random_forest": rf_preds,
                "stacking": ens_preds,
            })
            pred_df.to_csv(self.results_dir / f"regression_predictions_{track_name}.csv", index=False)
            all_results[track_name] = track_results

        # Save comparison table
        comp_df = pd.DataFrame(comparison_rows)
        comp_df.to_csv(self.results_dir / "regression_comparison.csv", index=False)
        logger.info("Comparison table saved.")

        return all_results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.data_utils.cricsheet_parser import _synthetic_cricsheet_df

    df = _synthetic_cricsheet_df(100)
    trainer = RegressionTrainer(config={"results": "results", "model2": {
        "random_forest": {"n_estimators": 10, "max_depth": 3, "min_samples_leaf": 1, "random_state": 42},
        "catboost": {"iterations": 10, "learning_rate": 0.1, "depth": 3, "eval_metric": "RMSE", "early_stopping_rounds": 5},
    }})
    results = trainer.run(df, target_name="strike_rate")
    print("Regression results:", results)
