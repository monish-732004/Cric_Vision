"""Training loop for the MobileNetV2 + BiLSTM cricket action classifier."""
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

logger = logging.getLogger(__name__)


class ClassifierTrainer:
    """Manages the full train / validation / test cycle for Model 1."""

    def train(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict,
        task: str = "shot",
        class_weights: Optional[torch.Tensor] = None,
    ) -> nn.Module:
        """Train *model* and return the best checkpoint.

        Args:
            model: CricketActionClassifier instance.
            train_loader / val_loader: PyTorch DataLoaders.
            config: model1 section of config.yaml.
            task: 'shot' or 'delivery' (used for checkpoint naming).
            class_weights: Optional per-class weights for CrossEntropyLoss.
        """
        checkpoints_dir = Path(config.get("checkpoints", "checkpoints"))
        results_dir = Path(config.get("results", "results"))
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        results_dir.mkdir(parents=True, exist_ok=True)

        epochs: int = config.get("epochs", 50)
        lr: float = config.get("learning_rate", 1e-4)
        patience: int = config.get("patience", 10)
        unfreeze_epoch: int = 10

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

        optimizer = Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr,
            weight_decay=1e-4,
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

        if class_weights is not None:
            criterion = nn.NLLLoss(weight=class_weights.to(device))
        else:
            criterion = nn.NLLLoss()

        history: dict[str, list] = {
            "train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []
        }
        best_f1 = -1.0
        no_improve = 0
        best_path = checkpoints_dir / f"{task}_best.pt"

        for epoch in range(1, epochs + 1):
            if epoch == unfreeze_epoch + 1:
                model.unfreeze_last_blocks(n_blocks=3)
                optimizer = Adam(
                    filter(lambda p: p.requires_grad, model.parameters()),
                    lr=lr / 10,
                    weight_decay=1e-4,
                )
                logger.info("Epoch %d: unfroze last 3 backbone blocks.", epoch)

            # ── Train ──────────────────────────────────────────────
            model.train()
            train_loss = 0.0
            for batch in train_loader:
                x, y, _ = batch
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * x.size(0)
            train_loss /= max(len(train_loader.dataset), 1)

            # ── Validate ───────────────────────────────────────────
            val_loss, val_acc, val_f1 = self._validate(model, val_loader, criterion, device)
            scheduler.step()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["val_f1"].append(val_f1)

            logger.info(
                "Epoch %3d/%d | train_loss=%.4f | val_loss=%.4f | val_acc=%.4f | val_f1=%.4f",
                epoch, epochs, train_loss, val_loss, val_acc, val_f1,
            )

            if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save(model.state_dict(), best_path)
                no_improve = 0
                logger.info("  ✓ New best val_f1=%.4f — checkpoint saved.", best_f1)
            else:
                no_improve += 1
                if no_improve >= patience:
                    logger.info("Early stopping at epoch %d.", epoch)
                    break

        # Restore best
        model.load_state_dict(torch.load(best_path, map_location=device))
        self._save_curves(history, results_dir / f"{task}_training_curves.png", task)
        return model

    def _validate(
        self,
        model: nn.Module,
        loader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
    ) -> tuple[float, float, float]:
        from sklearn.metrics import f1_score

        model.eval()
        total_loss = 0.0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in loader:
                x, y, _ = batch
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                total_loss += loss.item() * x.size(0)
                preds = logits.argmax(-1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())

        n = max(len(loader.dataset), 1)
        val_loss = total_loss / n
        val_acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
        val_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        return val_loss, val_acc, val_f1

    def evaluate(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        class_names: list[str],
        task: str = "shot",
        results_dir: Path = Path("results"),
    ) -> dict:
        """Evaluate on test set; print and save full report + confusion matrix."""
        from sklearn.metrics import classification_report, confusion_matrix
        import seaborn as sns

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device).eval()
        results_dir = Path(results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)

        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in test_loader:
                x, y, _ = batch
                x = x.to(device)
                preds = model(x).argmax(-1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(y.numpy())

        report = classification_report(
            all_labels, all_preds, target_names=class_names, zero_division=0
        )
        logger.info("\n%s", report)

        cm = confusion_matrix(all_labels, all_preds)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(1)
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm_norm, annot=True, fmt=".2f", xticklabels=class_names,
            yticklabels=class_names, cmap="Blues", ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{task} Confusion Matrix")
        fig.tight_layout()
        fig.savefig(results_dir / f"{task}_confusion_matrix.png")
        plt.close(fig)

        return {"report": report, "confusion_matrix": cm}

    @staticmethod
    def _save_curves(history: dict, path: Path, task: str) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(history["train_loss"], label="train")
        axes[0].plot(history["val_loss"], label="val")
        axes[0].set_title(f"{task} Loss")
        axes[0].legend()
        axes[1].plot(history["val_acc"], label="accuracy")
        axes[1].plot(history["val_f1"], label="macro-F1")
        axes[1].set_title(f"{task} Validation Metrics")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        logger.info("Training curves saved: %s", path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.models.mobilenet_bilstm import ShotClassifier

    model = ShotClassifier(num_classes=10, pretrained=False)
    print("ClassifierTrainer ready. Model parameters:", sum(p.numel() for p in model.parameters()))
