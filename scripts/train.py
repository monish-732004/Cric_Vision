"""
train.py — Train Transformer encoder shot classifier on CricShot10k pose features.

Usage:
    python scripts/train.py                                       # defaults
    python scripts/train.py --train data/processed/cricshot10k_train.csv
    python scripts/train.py --epochs 50 --batch-size 32 --lr 3e-4
    python scripts/train.py --resume models/shot_classifier_best.pt

Output:
    models/shot_classifier_best.pt      # best val-accuracy checkpoint
    models/shot_classifier_last.pt      # latest epoch checkpoint
    models/training_log.csv             # per-epoch metrics
"""

import argparse
import csv
import time
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "models"
FRAME_DIR  = BASE_DIR / "data" / "processed" / "frame_features_effb0"
FRAME_FLIP_DIR = BASE_DIR / "data" / "processed" / "frame_features_effb0_flip"

# ── 8 classes: lofted merged, scoop/sweep/reverse_sweep/straight_drive dropped
CLASSES = [
    "defensive", "down_the_wicket", "flick", "hook",
    "late_cut", "lofted", "pull", "square_cut",
]
LABEL2IDX = {lbl: i for i, lbl in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)  # 8

LABEL_REMAP = {
    "lofted_legside": "lofted",
    "lofted_offside": "lofted",
}
# scoop/sweep/reverse_sweep/straight_drive not in LABEL2IDX → skipped automatically

FLIP_LABEL: dict[int, int] = {}


def flip_features(mat: np.ndarray) -> np.ndarray:
    """Mirror a pose-feature matrix left<->right (operates pre-velocity).

    Shape (T, F), F = 27 (v1 pose) or 111 (v2 pose+hands). Returns a flipped copy.

    This is an involution: flip_features(flip_features(x)) == x exactly.

    Angle/velocity/accel blocks (0:8, 8:16, 16:24) hold, in order:
        0 R-elbow  1 L-elbow  2 R-knee  3 L-knee  4 R-hip  5 L-hip
        6 shoulder_angle  7 trunk/duplicate-L-hip
    Only indices 0..5 form true left/right pairs and are swapped. Indices 6 and 7
    have no mirror partner (6 is a single shoulder angle; 7 duplicates L-hip), so
    they are left unchanged rather than swapped with each other.
        24:27  centre-of-mass x/y/z  -> negate x only
        27:69  right hand, 69:111 left hand (14 landmarks x xyz, wrist-relative)
               -> swap the two blocks AND negate every landmark's x-coordinate
    """
    out = mat.copy()
    for lo in (0, 8, 16):                         # angle, ang-velocity, ang-accel
        for a, b in [(lo, lo + 1), (lo + 2, lo + 3), (lo + 4, lo + 5)]:
            out[:, a], out[:, b] = out[:, b].copy(), out[:, a].copy()
    out[:, 24] *= -1                              # CoM x; y/z unchanged
    if out.shape[1] >= 111:                       # v2: hand landmarks present
        rh = out[:, 27:69].copy()
        out[:, 27:69]  = out[:, 69:111]
        out[:, 69:111] = rh
        out[:, 27:111:3] *= -1                    # negate x of every hand landmark
    return out


# ── Dataset ───────────────────────────────────────────────────────────────────

class PoseSequenceDataset(Dataset):
    """
    Loads .npy pose-feature matrices from a split CSV.
    Each .npy has shape (T, F) where T=frames, F=feature_dim.
    Returns:
        x      : (seq_len, feature_dim*2) float32 tensor — features + velocity
        y      : int class index
        length : actual non-padded frame count (for LSTM masking)
    """

    def __init__(self, csv_path: str | Path, seq_len: int = 90,
                 mean: np.ndarray | None = None, std: np.ndarray | None = None,
                 augment: bool = False, flip: bool = False, zero_hands: bool = False,
                 frames: bool = False, frame_dropout: float = 0.0,
                 frame_dir: Path = FRAME_DIR, flip_dir: Path = FRAME_FLIP_DIR):
        self.flip_dir = flip_dir
        self.frame_dropout = frame_dropout
        self.seq_len = seq_len
        self.mean    = mean    # (F,) per-feature mean fitted on training set
        self.std     = std     # (F,) per-feature std
        self.augment = augment
        self.flip    = flip
        self.zero_hands = zero_hands
        self.frames  = frames
        self.rows    = []
        self.missing = 0

        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("status", "ok") not in {"ok", "success"}:
                    continue
                npy_path = row.get("npy_path") or row.get("feature_path", "")
                raw_label = row.get("label", "")
                label    = LABEL_REMAP.get(raw_label, raw_label)
                if not npy_path or label not in LABEL2IDX:
                    continue
                p = Path(npy_path)
                if frames:
                    p = frame_dir / raw_label / f"{p.stem}.npy"
                if p.exists():
                    self.rows.append((p, LABEL2IDX[label]))
                else:
                    self.missing += 1

        if not self.rows:
            raise RuntimeError(
                f"No valid rows found in {csv_path}.\n"
                "Check that npy_path column exists and files are present."
            )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        npy_path, label = self.rows[idx]
        # Frames mode: swap in the mirrored clip. Shot names are batter-relative, so the label stays.
        if self.frames and self.augment and self.flip and np.random.rand() < 0.5:
            npy_path = self.flip_dir / npy_path.parent.name / npy_path.name
        mat = np.load(npy_path).astype(np.float32)  # (T, F)

        # Frame features: no velocity, flip or pose noise; zero padding stays masked.
        if self.frames:
            mat = mat[:self.seq_len]
            if self.augment and self.frame_dropout > 0:
                keep = np.random.rand(len(mat)) >= self.frame_dropout
                if keep.any():            # never drop every frame of a clip
                    mat = mat[keep]
            T, F = mat.shape
            if self.mean is not None and self.std is not None:
                mat = (mat - self.mean) / (self.std + 1e-8)
            pad = np.zeros((self.seq_len - T, F), dtype=np.float32)
            mat = np.concatenate([mat, pad], axis=0)
            return (torch.from_numpy(mat), torch.tensor(label, dtype=torch.long),
                    torch.tensor(T, dtype=torch.long))

        # Detect true length: non-zero rows (MediaPipe outputs zeros for missing frames)
        nonzero_mask = np.any(mat != 0, axis=1)
        true_len     = int(nonzero_mask.sum())
        true_len     = max(true_len, 1)

        T, F = mat.shape

        # Normalise before padding so padding stays zero
        if self.mean is not None and self.std is not None:
            mat = (mat - self.mean) / (self.std + 1e-8)

        if T >= self.seq_len:
            mat      = mat[:self.seq_len]
            true_len = min(true_len, self.seq_len)
        else:
            pad = np.zeros((self.seq_len - T, F), dtype=np.float32)
            mat = np.concatenate([mat, pad], axis=0)

        # ── Augmentation (training only, on normalised angles before velocity) ──
        if self.augment:
            # 1. Temporal scale — DISABLED (too destructive combined with others)
            # 2. Joint dropout — DISABLED (too destructive combined with others)
            # 3. Temporal dropout — DISABLED (too destructive combined with others)

            # 4. Horizontal flip (50% chance): mirror the skeleton left<->right.
            #    Shot names are batter-relative, so a mirrored square_cut is a
            #    left-hander's square_cut — same class; no label remap needed.
            #    Runs HERE, before the velocity concat below, so the appended
            #    velocity channels are computed from the already-flipped frames.
            if self.flip and np.random.rand() < 0.5:
                mat   = flip_features(mat)
                label = FLIP_LABEL.get(label, label)

            # 5. Pose noise: add Gaussian noise only to non-padded real frames
            nz   = np.any(mat != 0, axis=1)
            noise = np.random.normal(0, 0.005, mat.shape).astype(np.float32)
            mat[nz] += noise[nz]

        # After augmentation, or the pose noise would re-populate these columns.
        if self.zero_hands:
            mat[:, 27:111] = 0.0

        # Append velocity (Δangle per frame) — doubles feature dim to F*2.
        # Computed after augmentation so velocity reflects augmented angles.
        vel = np.diff(mat, axis=0, prepend=mat[:1])   # (seq_len, F)
        mat = np.concatenate([mat, vel], axis=1)       # (seq_len, F*2)

        x      = torch.from_numpy(mat)                 # (seq_len, F*2)
        y      = torch.tensor(label, dtype=torch.long)
        length = torch.tensor(true_len, dtype=torch.long)
        return x, y, length

    @property
    def feature_dim(self) -> int:
        # Returns the actual input_dim seen by the model: raw features + velocity
        mat = np.load(self.rows[0][0])
        return mat.shape[1] if self.frames else mat.shape[1] * 2

    def compute_stats(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute per-feature mean and std over the raw features (pre-velocity)."""
        print("  Computing feature normalisation stats …")
        all_frames = []
        for npy_path, _ in self.rows:
            mat = np.load(npy_path).astype(np.float32)
            nonzero = mat[np.any(mat != 0, axis=1)]
            if len(nonzero):
                all_frames.append(nonzero)
        stacked = np.concatenate(all_frames, axis=0)  # (N_real_frames, F)
        mean = stacked.mean(axis=0)
        std  = stacked.std(axis=0)
        return mean, std


# ── Model ─────────────────────────────────────────────────────────────────────

class ShotClassifier(nn.Module):
    """Bidirectional LSTM over pose-feature sequences with mean-pooling."""

    def __init__(self, input_dim=54, hidden=256, layers=2,
                 num_classes=NUM_CLASSES, dropout=0.3, input_dropout=0.0):
        super().__init__()
        self.input_dropout = nn.Dropout(input_dropout) if input_dropout > 0 else None
        self.lstm = nn.LSTM(input_dim, hidden, num_layers=layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, num_classes),
        )

    def forward(self, x, lengths):
        if self.input_dropout is not None:
            x = self.input_dropout(x)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True)
        mask = torch.arange(out.size(1), device=out.device).unsqueeze(0) \
               < lengths.unsqueeze(1)
        mask = mask.unsqueeze(-1).float()
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.classifier(pooled)


# ── Training utilities ────────────────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience: int = 8, min_delta: float = 1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.counter   = 0
        self.best      = None

    def __call__(self, val_acc: float) -> bool:
        if self.best is None or val_acc > self.best + self.min_delta:
            self.best    = val_acc
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = total_correct = total = 0
    for batch in loader:
        x, y, lengths = batch
        x, y, lengths = x.to(device), y.to(device), lengths.to(device)
        logits = model(x, lengths)
        loss   = criterion(logits, y)
        preds  = logits.argmax(dim=1)
        total_loss    += loss.item() * len(y)
        total_correct += (preds == y).sum().item()
        total         += len(y)
    return total_loss / total, total_correct / total


def save_checkpoint(model, optimizer, epoch, val_acc, path: Path,
                    stopper: "EarlyStopping | None" = None):
    ckpt = {
        "epoch":     epoch,
        "val_acc":   val_acc,
        "model":     model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "classes":   CLASSES,
    }
    # B1: persist early-stopping state so --resume doesn't reset patience
    if stopper is not None:
        ckpt["stopper_best"]    = stopper.best
        ckpt["stopper_counter"] = stopper.counter
    torch.save(ckpt, path)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train Transformer cricket shot classifier.")
    parser.add_argument("--train",        default="data/processed/cricshot10k_train.csv")
    parser.add_argument("--val",          default="data/processed/cricshot10k_val.csv")
    parser.add_argument("--epochs",       type=int,   default=30)
    parser.add_argument("--batch-size",   type=int,   default=16)
    parser.add_argument("--lr",           type=float, default=1e-4)
    parser.add_argument("--seq-len",      type=int,   default=90)
    parser.add_argument("--hidden",       type=int,   default=256,
                        help="BiLSTM hidden units per direction (v2 canonical: 256)")
    parser.add_argument("--dropout",      type=float, default=0.5)
    parser.add_argument("--patience",     type=int,   default=8)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--resume",       default=None)
    parser.add_argument("--workers",      type=int,   default=4)
    parser.add_argument("--checkpoint",    default=None,
                        help="Override best-checkpoint save path")
    parser.add_argument("--stats-prefix", default="",
                        help="Prefix for stats files, e.g. 'v2' → feature_mean_v2.npy")
    parser.add_argument("--seed",         type=int,   default=42,
                        help="Random seed for reproducible experiments")
    parser.add_argument("--flip",         action="store_true",
                        help="Horizontal-flip augmentation, p=0.5, no label remap "
                             "(frames mode: uses the cached mirrored features)")
    parser.add_argument("--zero-hands",   action="store_true",
                        help="Zero the 84 v2 hand features (input size unchanged)")
    parser.add_argument("--out-dir",      default=None,
                        help="Directory for checkpoints + training_log.csv (default: models/)")
    parser.add_argument("--run-name",     default=None,
                        help="Experiment name; best ckpt = <out-dir>/<run-name>_best.pt")
    parser.add_argument("--features",     choices=["pose", "frames"], default="pose",
                        help="pose: .npy from the CSV; frames: cached EfficientNet-B0 vectors")
    parser.add_argument("--input-dropout", type=float, default=0.0,
                        help="Dropout on the input vectors, training only (frames mode)")
    parser.add_argument("--frame-dropout", type=float, default=0.0,
                        help="Chance of removing each real frame, training only (frames mode)")
    parser.add_argument("--frame-dir", default=str(FRAME_DIR), help="Frame feature cache (frames mode)")
    parser.add_argument("--flip-dir", default=str(FRAME_FLIP_DIR), help="Mirrored cache used with --flip")
    args = parser.parse_args()
    frames = args.features == "frames"
    frame_dir, flip_dir = Path(args.frame_dir), Path(args.flip_dir)
    if frames and args.zero_hands:
        parser.error("--features frames cannot be combined with --zero-hands")
    if not frames and (args.input_dropout or args.frame_dropout):
        parser.error("--input-dropout and --frame-dropout need --features frames")

    # ── Reproducibility: fix all RNG seeds before any data/model construction ──
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device : {device}")

    train_csv = BASE_DIR / args.train
    val_csv   = BASE_DIR / args.val
    for p in [train_csv, val_csv]:
        if not p.exists():
            print(f"ERROR: {p} not found.\n"
                  "Run: python scripts/split_dataset.py --manifest data/processed/cricshot10k_manifest.csv")
            return

    # ── Output directory (per-experiment isolation) ────────────────────────────
    out_dir  = Path(args.out_dir) if args.out_dir else MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "training_log.csv"
    print(f"Seed   : {args.seed}")
    print(f"Flip   : {'on' if args.flip else 'off'}")
    print(f"Out    : {out_dir}")

    # ── Datasets ──────────────────────────────────────────────────────────────
    print("Loading datasets …")
    train_ds_raw = PoseSequenceDataset(train_csv, seq_len=args.seq_len, frames=frames, frame_dir=frame_dir)
    mean, std    = train_ds_raw.compute_stats()
    sp = ("_" + args.stats_prefix) if args.stats_prefix else ""
    np.save(out_dir / f"feature_mean{sp}.npy", mean)
    np.save(out_dir / f"feature_std{sp}.npy",  std)

    train_ds = PoseSequenceDataset(train_csv, seq_len=args.seq_len, mean=mean, std=std,
                                   augment=True, flip=args.flip, zero_hands=args.zero_hands,
                                   frames=frames, frame_dropout=args.frame_dropout,
                                   frame_dir=frame_dir, flip_dir=flip_dir)
    val_ds   = PoseSequenceDataset(val_csv,   seq_len=args.seq_len, mean=mean, std=std,
                                   augment=False, zero_hands=args.zero_hands, frames=frames,
                                   frame_dir=frame_dir)
    if train_ds.missing or val_ds.missing:
        print(f"  WARNING: missing feature files: train={train_ds.missing}, val={val_ds.missing}")
    feat_dim = train_ds.feature_dim   # F*2 (raw features + velocity)

    print(f"  Train   : {len(train_ds)} clips")
    print(f"  Val     : {len(val_ds)} clips")
    print(f"  Input   : ({args.seq_len}, {feat_dim})  [{args.features}]")
    print(f"  Classes : {NUM_CLASSES}")

    num_workers = args.workers
    try:
        import multiprocessing
        if multiprocessing.get_start_method() == "spawn":
            num_workers = 0
    except Exception:
        num_workers = 0

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=num_workers,
                              pin_memory=device.type == "cuda")
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=device.type == "cuda")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = ShotClassifier(
        input_dim=feat_dim,
        hidden=args.hidden,
        layers=2,
        num_classes=NUM_CLASSES,
        dropout=args.dropout,
        input_dropout=args.input_dropout,
    ).to(device)

    # ── Class-weighted loss only — no WeightedRandomSampler ───────────────────
    # Sampler + weighted loss fight each other: sampler equalises frequency,
    # then the loss up-weights rare classes again → model over-predicts minority
    # classes at inference. Fix: shuffle=True (natural freq) + loss weights only.
    label_counts  = Counter(label for _, label in train_ds.rows)
    class_weights = torch.zeros(NUM_CLASSES, dtype=torch.float32)
    for cls_idx, count in label_counts.items():
        class_weights[cls_idx] = 1.0 / count
    class_weights = class_weights * NUM_CLASSES / class_weights.sum()
    class_weights = class_weights.to(device)
    print("  Class weights (top 3 heaviest):")
    top3 = class_weights.topk(3)
    for w, i in zip(top3.values.tolist(), top3.indices.tolist()):
        print(f"    {CLASSES[i]:<25} weight={w:.3f}  ({label_counts.get(i, 0)} samples)")

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer  = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler  = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )
    stopper = EarlyStopping(patience=args.patience)

    start_epoch  = 0
    best_val_acc = 0.0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch  = ckpt["epoch"] + 1
        best_val_acc = ckpt.get("val_acc", 0.0)
        # B1: restore early-stopping state so patience survives the resume
        stopper.best    = ckpt.get("stopper_best", best_val_acc)
        stopper.counter = ckpt.get("stopper_counter", 0)
        print(f"Resumed from epoch {ckpt['epoch']}  (best val_acc={best_val_acc:.4f}, "
              f"patience counter={stopper.counter})")

    if args.checkpoint:
        best_ckpt = Path(args.checkpoint)
    elif args.run_name:
        best_ckpt = out_dir / f"{args.run_name}_best.pt"
    else:
        best_ckpt = out_dir / "shot_classifier_best.pt"
    last_ckpt = best_ckpt.parent / (best_ckpt.stem + "_last.pt")

    log_exists = log_path.exists() and start_epoch > 0
    log_fields = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc",
                  "lr", "elapsed_min"]

    print(f"\n{'─'*65}")
    print(f"  {'Epoch':>5}  {'Train Loss':>10}  {'Train Acc':>9}  "
          f"{'Val Loss':>9}  {'Val Acc':>8}  {'LR':>8}")
    print(f"{'─'*65}")

    with open(log_path, "a" if log_exists else "w", newline="") as logf:
        logwriter = csv.DictWriter(logf, fieldnames=log_fields)
        if not log_exists:
            logwriter.writeheader()

        t_start = time.time()

        for epoch in range(start_epoch, args.epochs):
            model.train()
            ep_loss = ep_correct = ep_total = 0

            for batch in train_loader:
                x, y, lengths = batch
                x, y, lengths = x.to(device), y.to(device), lengths.to(device)
                optimizer.zero_grad()
                logits = model(x, lengths)
                loss   = criterion(logits, y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                preds      = logits.argmax(dim=1)
                ep_loss    += loss.item() * len(y)
                ep_correct += (preds == y).sum().item()
                ep_total   += len(y)

            train_loss = ep_loss    / ep_total
            train_acc  = ep_correct / ep_total

            val_loss, val_acc = evaluate(model, val_loader, criterion, device)

            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
            elapsed    = (time.time() - t_start) / 60

            print(f"  {epoch+1:>5}  {train_loss:>10.4f}  {train_acc:>8.1%}  "
                  f"{val_loss:>9.4f}  {val_acc:>7.1%}  {current_lr:>8.2e}")

            logwriter.writerow({
                "epoch":       epoch + 1,
                "train_loss":  f"{train_loss:.6f}",
                "train_acc":   f"{train_acc:.6f}",
                "val_loss":    f"{val_loss:.6f}",
                "val_acc":     f"{val_acc:.6f}",
                "lr":          f"{current_lr:.2e}",
                "elapsed_min": f"{elapsed:.2f}",
            })
            logf.flush()

            # stopper(val_acc) updates counter/best; call before saving so the
            # checkpoint captures the post-epoch early-stopping state (B1).
            stop = stopper(val_acc)
            save_checkpoint(model, optimizer, epoch, val_acc, last_ckpt, stopper)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                save_checkpoint(model, optimizer, epoch, val_acc, best_ckpt, stopper)
                print(f"    ✓  New best  val_acc={val_acc:.1%}  → {best_ckpt.name}")

            if stop:
                print(f"\n  Early stopping at epoch {epoch+1} "
                      f"(no improvement for {args.patience} epochs)")
                break

    print(f"\n{'═'*65}")
    print(f"  Training complete")
    print(f"  Best val accuracy : {best_val_acc:.1%}")
    print(f"  Best checkpoint   → {best_ckpt}")
    print(f"  Training log      → {log_path}")
    print(f"{'═'*65}")
    print(f"\n  Next step — evaluate on test set:")
    print(f"    python scripts/evaluate.py --checkpoint {best_ckpt}")


if __name__ == "__main__":
    main()
