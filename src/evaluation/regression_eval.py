"""Regression evaluation: metrics, residual plots, SHAP analysis."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class RegressionEvaluator:
    """Evaluation utilities for regression models."""

    def metrics(
        self,
        y_true: np.ndarray | pd.Series,
        y_pred: np.ndarray,
    ) -> dict[str, float]:
        """Return MAE, MSE, RMSE, and R² for predictions vs ground truth."""
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        mae = float(np.mean(np.abs(y_true - y_pred)))
        mse = float(np.mean((y_true - y_pred) ** 2))
        rmse = float(np.sqrt(mse))
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - y_true.mean()) ** 2)
        r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
        return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}

    def residual_plot(
        self,
        y_true: np.ndarray | pd.Series,
        y_pred: np.ndarray,
        model_name: str,
        save_path: Path,
    ) -> None:
        """Scatter of predicted vs actual with a regression line."""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(y_true, y_pred, alpha=0.5, s=20, label="predictions")
        lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        ax.plot([lo, hi], [lo, hi], "r--", label="perfect fit")

        # Regression line
        coef = np.polyfit(y_true, y_pred, 1)
        poly = np.poly1d(coef)
        xs = np.linspace(lo, hi, 100)
        ax.plot(xs, poly(xs), "b-", alpha=0.7, label="fit")

        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title(f"{model_name} — Predicted vs Actual")
        ax.legend()
        fig.tight_layout()
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        logger.info("Residual plot saved: %s", save_path)

    def shap_analysis(
        self,
        model: Any,
        X: pd.DataFrame,
        feature_names: list[str],
        save_path: Path,
    ) -> list[str]:
        """Compute SHAP values and save summary plots.

        Uses TreeExplainer for tree-based models.

        Returns:
            Top-10 feature names by mean |SHAP value|.
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            import shap  # type: ignore
        except ImportError:
            logger.warning("shap not installed — skipping SHAP analysis.")
            return []

        try:
            explainer = shap.TreeExplainer(model)
            X_num = X.select_dtypes(exclude=[object]) if hasattr(model, "feature_importances_") else X
            shap_values = explainer.shap_values(X_num)

            mean_abs = np.abs(shap_values).mean(axis=0)
            top_idx = np.argsort(mean_abs)[-10:][::-1]
            top_feats = [feature_names[i] for i in top_idx if i < len(feature_names)]

            # Beeswarm
            fig = plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_values, X_num, feature_names=feature_names, show=False)
            fig.savefig(save_path.with_suffix(".beeswarm.png"), bbox_inches="tight")
            plt.close(fig)

            # Bar summary
            fig = plt.figure(figsize=(8, 5))
            shap.summary_plot(shap_values, X_num, feature_names=feature_names, plot_type="bar", show=False)
            fig.savefig(save_path.with_suffix(".bar.png"), bbox_inches="tight")
            plt.close(fig)

            logger.info("SHAP analysis saved. Top features: %s", top_feats)
            return top_feats

        except Exception as exc:  # noqa: BLE001
            logger.warning("SHAP analysis failed: %s", exc)
            return []

    def feature_ablation_report(
        self,
        stat_results: dict[str, dict[str, float]],
        visual_results: dict[str, dict[str, float]],
    ) -> None:
        """Print a table comparing stat-only vs stat+visual across all metrics."""
        models = list(stat_results.keys())
        header = f"{'Model':<25} {'Stat MAE':>10} {'Vis MAE':>10} {'Stat R2':>10} {'Vis R2':>10}"
        print(header)
        print("-" * len(header))
        for m in models:
            s = stat_results.get(m, {})
            v = visual_results.get(m, {})
            print(
                f"{m:<25} {s.get('MAE', float('nan')):>10.4f} {v.get('MAE', float('nan')):>10.4f}"
                f" {s.get('R2', float('nan')):>10.4f} {v.get('R2', float('nan')):>10.4f}"
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(42)
    y_true = rng.uniform(60, 180, 100)
    y_pred = y_true + rng.normal(0, 15, 100)

    ev = RegressionEvaluator()
    m = ev.metrics(y_true, y_pred)
    print("Metrics:", m)

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        ev.residual_plot(y_true, y_pred, "TestModel", Path(tmp) / "resid.png")

    stat = {"CatBoost": {"MAE": 10.1, "R2": 0.72}, "RF": {"MAE": 11.5, "R2": 0.68}}
    vis = {"CatBoost": {"MAE": 9.3, "R2": 0.76}, "RF": {"MAE": 10.8, "R2": 0.71}}
    ev.feature_ablation_report(stat, vis)
    print("RegressionEvaluator demo OK.")
