"""
evaluate.py — Evaluate the trained BiLSTM cricket shot classifier on the test set.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --checkpoint models/shot_classifier_best.pt
    python scripts/evaluate.py --test data/processed/cricshot10k_test.csv
    python scripts/evaluate.py --seq-len 90

Output:
    • Per-class accuracy / precision / recall / F1 table
    • Text confusion matrix with bracketed diagonal
    • Top-5 confused pairs
    • results/confusion_matrix.png  (if matplotlib is available)
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# ── 8 classes (must match training order) ────────────────────────────────────
CLASSES = [
    "defensive", "down_the_wicket", "flick", "hook",
    "late_cut", "lofted", "pull", "square_cut",
]
LABEL2IDX = {lbl: i for i, lbl in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

LABEL_REMAP = {
    "lofted_legside": "lofted",
    "lofted_offside": "lofted",
}
# scoop/sweep/reverse_sweep/straight_drive not in LABEL2IDX → skipped automatically


# ── Model (self-contained copy — matches ShotClassifier in train.py) ──────────

class ShotClassifier(nn.Module):
    def __init__(self, input_dim, hidden=256, layers=2,
                 num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, num_classes),
        )

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        mask   = torch.arange(out.size(1), device=out.device).unsqueeze(0) \
                 < lengths.unsqueeze(1)
        mask   = mask.unsqueeze(-1).float()
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.classifier(pooled)


# ── Data loading ──────────────────────────────────────────────────────────────

FRAME_DIR = BASE_DIR / "data" / "processed" / "frame_features_effb0"


def load_test_rows(csv_path: Path, frames: bool = False,
                   frame_dir: Path = FRAME_DIR) -> list[tuple[Path, int]]:
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("status", "ok") not in {"ok", "success"}:
                continue
            npy = row.get("npy_path") or row.get("feature_path", "")
            lbl = LABEL_REMAP.get(row.get("label", ""), row.get("label", ""))
            if not npy or lbl not in LABEL2IDX:
                continue
            p = frame_dir / row["label"] / f"{Path(npy).stem}.npy" if frames else Path(npy)
            if p.exists():
                rows.append((p, LABEL2IDX[lbl]))
    return rows


def prepare_sample(npy_path: Path, mean: np.ndarray, std: np.ndarray,
                   seq_len: int, zero_hands: bool = False,
                   frames: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    mat = np.load(npy_path).astype(np.float32)           # (T, F)

    # true_len: non-zero rows before normalisation, clamped to [1, seq_len]
    true_len = int(np.any(mat != 0, axis=1).sum())
    true_len = max(1, min(true_len, seq_len))

    T, F = mat.shape
    mat  = (mat - mean) / (std + 1e-8)

    if T >= seq_len:
        mat = mat[:seq_len]
    else:
        mat = np.concatenate([mat, np.zeros((seq_len - T, F), dtype=np.float32)])

    if frames:
        return torch.from_numpy(mat).unsqueeze(0), torch.tensor([true_len], dtype=torch.long)

    if zero_hands:
        mat[:, 27:111] = 0.0

    vel = np.diff(mat, axis=0, prepend=mat[:1])           # (seq_len, F)
    mat = np.concatenate([mat, vel], axis=1)              # (seq_len, F*2)

    x   = torch.from_numpy(mat).unsqueeze(0)              # (1, seq_len, F*2)
    lng = torch.tensor([true_len], dtype=torch.long)
    return x, lng


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(truths: list[int], preds: list[int],
                    num_classes: int) -> dict:
    """Return per-class TP, FP, FN, counts and derived P/R/F1."""
    tp = Counter(); fp = Counter(); fn = Counter()
    counts = Counter(truths)
    correct = Counter()

    for t, p in zip(truths, preds):
        if t == p:
            tp[t] += 1
            correct[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1

    metrics = {}
    for c in range(num_classes):
        prec = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) > 0 else 0.0
        rec  = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        metrics[c] = {
            "samples": counts[c],
            "correct": correct[c],
            "acc":     correct[c] / counts[c] if counts[c] else 0.0,
            "prec":    prec,
            "rec":     rec,
            "f1":      f1,
        }
    return metrics


# ── Confusion matrix ──────────────────────────────────────────────────────────

def build_confmat(truths: list[int], preds: list[int],
                  num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(truths, preds):
        cm[t, p] += 1
    return cm


def print_confmat(cm: np.ndarray, classes: list[str]) -> None:
    abbrev = [c[:8] for c in classes]
    col_w  = max(len(a) for a in abbrev) + 2
    hdr_w  = max(len(a) for a in abbrev) + 2

    header = " " * hdr_w + "".join(f"{a:>{col_w}}" for a in abbrev)
    print(header)
    print("─" * len(header))

    for i, row_lbl in enumerate(abbrev):
        cells = []
        for j, val in enumerate(cm[i]):
            s = f"[{val}]" if i == j else str(val)
            cells.append(f"{s:>{col_w}}")
        print(f"{row_lbl:<{hdr_w}}" + "".join(cells))


def top_confused_pairs(cm: np.ndarray, classes: list[str],
                       n: int = 5) -> list[tuple[str, str, int]]:
    pairs = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                pairs.append((classes[i], classes[j], cm[i, j]))
    pairs.sort(key=lambda x: -x[2])
    return pairs[:n]


# ── PNG heatmap ───────────────────────────────────────────────────────────────

def save_confmat_png(cm: np.ndarray, classes: list[str], out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  ⚠ matplotlib not available — skipping PNG output.")
        return

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicted", fontsize=10)
    ax.set_ylabel("True", fontsize=10)
    ax.set_title("CricVision Shot Classifier — Test Set Confusion Matrix", fontsize=11)

    thresh = cm.max() / 2.0
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Confusion matrix PNG → {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate BiLSTM cricket shot classifier on the test set.")
    parser.add_argument("--checkpoint",    default=str(MODELS_DIR / "bilstm_8class_v2_best.pt"))
    parser.add_argument("--test",          default="data/processed/cricshot10k_v2_test.csv")
    parser.add_argument("--seq-len",       type=int, default=90)
    parser.add_argument("--stats-prefix",  default="v2",
                        help="Prefix for stats files, e.g. 'v2' → feature_mean_v2.npy")
    parser.add_argument("--stats-dir",      default=None,
                        help="Directory holding feature_mean/std npy (default: models/)")
    parser.add_argument("--out-png",        default=None,
                        help="Confusion matrix path (default: results/confusion_matrix.png)")
    parser.add_argument("--zero-hands",     action="store_true",
                        help="Zero the 84 v2 hand features; use for models trained with --zero-hands")
    parser.add_argument("--features",       choices=["pose", "frames"], default="pose")
    parser.add_argument("--frame-dir",      default=str(FRAME_DIR), help="Frame feature cache (frames mode)")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    test_path = BASE_DIR / args.test

    # ── Checkpoint ────────────────────────────────────────────────────────────
    if not ckpt_path.exists():
        print(f"ERROR: checkpoint not found: {ckpt_path}"); sys.exit(1)
    if not test_path.exists():
        print(f"ERROR: test CSV not found: {test_path}"); sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt   = torch.load(ckpt_path, map_location=device, weights_only=False)

    saved_epoch   = ckpt.get("epoch", "?")
    saved_val_acc = ckpt.get("val_acc", float("nan"))

    print(f"\nCheckpoint : {ckpt_path}")
    print(f"Saved epoch: {saved_epoch}   Val acc (training): {saved_val_acc:.1%}")
    print(f"Device     : {device}")

    # ── Normalisation stats ────────────────────────────────────────────────────
    sp = ("_" + args.stats_prefix) if args.stats_prefix else ""
    stats_dir = Path(args.stats_dir) if args.stats_dir else MODELS_DIR
    mean_path = stats_dir / f"feature_mean{sp}.npy"
    std_path  = stats_dir / f"feature_std{sp}.npy"
    if not mean_path.exists() or not std_path.exists():
        print(f"ERROR: {mean_path.name} / {std_path.name} not found in models/")
        sys.exit(1)
    mean = np.load(mean_path)
    std  = np.load(std_path)

    # ── Build model from checkpoint weight shapes ──────────────────────────────
    ih         = ckpt["model"]["lstm.weight_ih_l0"]
    hidden_dim = ih.shape[0] // 4
    num_layers = 1 + sum(
        1 for k in ckpt["model"]
        if k.startswith("lstm.weight_ih_l") and k != "lstm.weight_ih_l0"
        and "reverse" not in k
    )
    input_dim = ih.shape[1]
    # classifier.1 is the Linear layer (after Dropout at index 0)
    num_cls   = ckpt["model"]["classifier.1.weight"].shape[0]

    model = ShotClassifier(
        input_dim=input_dim, hidden=hidden_dim,
        layers=num_layers, num_classes=num_cls,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    print(f"Model arch : hidden={hidden_dim}  layers={num_layers}  "
          f"input_dim={input_dim}  classes={num_cls}\n")

    # ── Load test rows ─────────────────────────────────────────────────────────
    frames = args.features == "frames"
    test_rows = load_test_rows(test_path, frames, Path(args.frame_dir))
    if not test_rows:
        print("ERROR: no valid rows found in test CSV."); sys.exit(1)
    print(f"Test clips : {len(test_rows)}")

    # ── Inference ─────────────────────────────────────────────────────────────
    truths: list[int] = []
    preds:  list[int] = []
    total_loss = 0.0
    criterion  = nn.CrossEntropyLoss()

    with torch.no_grad():
        for npy_path, label in test_rows:
            x, lng = prepare_sample(npy_path, mean, std, args.seq_len, args.zero_hands, frames)
            x, lng  = x.to(device), lng.to(device)
            logits  = model(x, lng)
            loss    = criterion(logits, torch.tensor([label], device=device))
            total_loss += loss.item()
            preds.append(logits.argmax(1).item())
            truths.append(label)

    overall_acc  = sum(p == t for p, t in zip(preds, truths)) / len(truths)
    overall_loss = total_loss / len(truths)

    print(f"\nOverall accuracy : {overall_acc:.1%}  ({sum(p==t for p,t in zip(preds,truths))}/{len(truths)})")
    print(f"Overall loss     : {overall_loss:.4f}")

    # ── Per-class metrics ──────────────────────────────────────────────────────
    metrics = compute_metrics(truths, preds, NUM_CLASSES)
    rows_sorted = sorted(metrics.items(), key=lambda x: -x[1]["f1"])

    print(f"\n{'Class':<22} {'Samples':>7} {'Correct':>7} {'Acc':>7} "
          f"{'Prec':>10} {'Recall':>8} {'F1':>8}")
    print("─" * 75)

    macro_p = macro_r = macro_f1 = 0.0
    total_samples = total_correct = 0

    for cls_idx, m in rows_sorted:
        name = CLASSES[cls_idx]
        print(f"{name:<22} {m['samples']:>7} {m['correct']:>7} {m['acc']:>6.1%}  "
              f"{m['prec']:>9.3f} {m['rec']:>8.3f} {m['f1']:>8.3f}")
        macro_p   += m["prec"]
        macro_r   += m["rec"]
        macro_f1  += m["f1"]
        total_samples += m["samples"]
        total_correct += m["correct"]

    n = NUM_CLASSES
    print("─" * 75)
    print(f"{'MACRO AVG':<22} {total_samples:>7} {total_correct:>7} "
          f"{total_correct/total_samples:>6.1%}  "
          f"{macro_p/n:>9.3f} {macro_r/n:>8.3f} {macro_f1/n:>8.3f}")

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = build_confmat(truths, preds, NUM_CLASSES)
    print("\n── Confusion matrix (rows=true, cols=predicted) ──\n")
    print_confmat(cm, CLASSES)

    # ── Top-5 confused pairs ──────────────────────────────────────────────────
    pairs = top_confused_pairs(cm, CLASSES, n=5)
    print("\n── Top-5 most confused pairs ──")
    for true_cls, pred_cls, count in pairs:
        print(f"  {true_cls:<22} → {pred_cls:<22} : {count}")

    # ── Save PNG ──────────────────────────────────────────────────────────────
    png_path = Path(args.out_png) if args.out_png else RESULTS_DIR / "confusion_matrix.png"
    print()
    save_confmat_png(cm, CLASSES, png_path)


if __name__ == "__main__":
    main()
