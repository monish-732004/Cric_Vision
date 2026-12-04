"""Classification evaluation: reports, confusion matrices, and per-player analysis."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)

logger = logging.getLogger(__name__)


class ClassificationEvaluator:
    """Generates evaluation artefacts for the cricket action classifier."""

    def full_report(
        self,
        y_true: list | np.ndarray,
        y_pred: list | np.ndarray,
        y_proba: Optional[np.ndarray],
        class_names: list[str],
    ) -> dict[str, Any]:
        """Print and return a full sklearn classification report.

        Args:
            y_true: Ground-truth label indices.
            y_pred: Predicted label indices.
            y_proba: (N, C) probability matrix (optional, for AUC).
            class_names: Human-readable class labels.

        Returns:
            Report dict from classification_report(..., output_dict=True).
        """
        report_str = classification_report(
            y_true, y_pred, target_names=class_names, zero_division=0
        )
        report_dict = classification_report(
            y_true, y_pred, target_names=class_names, zero_division=0, output_dict=True
        )
        logger.info("\n%s", report_str)
        return report_dict

    def confusion_matrix_plot(
        self,
        y_true: list | np.ndarray,
        y_pred: list | np.ndarray,
        class_names: list[str],
        save_path: Path,
    ) -> None:
        """Save a normalised confusion matrix heatmap."""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        cm = confusion_matrix(y_true, y_pred)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

        fig, ax = plt.subplots(figsize=(max(8, len(class_names)), max(6, len(class_names) - 1)))
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            xticklabels=class_names,
            yticklabels=class_names,
            cmap="Blues",
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion Matrix (normalised)")
        fig.tight_layout()
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        logger.info("Confusion matrix saved: %s", save_path)

    def per_class_f1_bar(
        self,
        report_dict: dict,
        save_path: Path,
    ) -> None:
        """Horizontal bar chart of per-class F1 scores."""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        classes = [k for k in report_dict if isinstance(report_dict[k], dict) and k not in ("accuracy",)]
        f1s = [report_dict[c]["f1-score"] for c in classes]

        fig, ax = plt.subplots(figsize=(8, max(4, len(classes) * 0.5)))
        y_pos = range(len(classes))
        ax.barh(y_pos, f1s)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(classes)
        ax.set_xlabel("F1 Score")
        ax.set_title("Per-Class F1 Scores")
        ax.set_xlim(0, 1)
        fig.tight_layout()
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        logger.info("Per-class F1 bar chart saved: %s", save_path)

    def cross_player_evaluation(
        self,
        model: Any,
        dataset: Any,
        player_ids: list[str],
    ) -> dict[str, dict]:
        """Evaluate the model on each held-out player separately.

        Args:
            model: Fitted CricketActionClassifier.
            dataset: CricketClipDataset (must have a 'player_id' column in its df).
            player_ids: List of player IDs to evaluate.

        Returns:
            {player_id: {f1, accuracy}} — performance per player.
        """
        import torch
        from torch.utils.data import DataLoader, Subset

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device).eval()
        results = {}

        for pid in player_ids:
            if "player_id" not in dataset.df.columns:
                logger.warning("Dataset has no 'player_id' column; skipping player eval.")
                break

            indices = dataset.df.index[dataset.df["player_id"] == pid].tolist()
            if not indices:
                logger.info("No samples for player %s.", pid)
                continue

            subset = Subset(dataset, indices)
            loader = DataLoader(subset, batch_size=8, shuffle=False)
            all_preds, all_labels = [], []
            with torch.no_grad():
                for batch in loader:
                    x, y, _ = batch
                    x = x.to(device)
                    preds = model(x).argmax(-1).cpu().numpy()
                    all_preds.extend(preds)
                    all_labels.extend(y.numpy())

            acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
            f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
            results[pid] = {"accuracy": acc, "macro_f1": f1}
            logger.info("Player %s — accuracy=%.4f, macro_f1=%.4f", pid, acc, f1)

        f1s = [v["macro_f1"] for v in results.values()]
        if f1s:
            logger.info(
                "Cross-player F1 — mean=%.4f, std=%.4f, min=%.4f, max=%.4f",
                np.mean(f1s), np.std(f1s), np.min(f1s), np.max(f1s),
            )
        return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(42)
    n = 100
    n_classes = 10
    y_true = rng.integers(0, n_classes, n)
    y_pred = rng.integers(0, n_classes, n)
    class_names = [
        "cover_drive", "defensive", "flick", "hook", "late_cut",
        "lofted", "pull", "square_cut", "straight_drive", "sweep",
    ]

    ev = ClassificationEvaluator()
    report = ev.full_report(y_true, y_pred, None, class_names)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        ev.confusion_matrix_plot(y_true, y_pred, class_names, Path(tmp) / "cm.png")
        ev.per_class_f1_bar(report, Path(tmp) / "f1.png")
    print("ClassificationEvaluator demo OK.")
