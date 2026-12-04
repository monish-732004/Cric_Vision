"""Summarise a training run: best metrics + train/val curves.

Reads a training_log.csv (epoch, train_loss, train_acc, val_loss, val_acc, ...)
and reports best val accuracy, the epoch it occurred, the val loss there, and the
train-val accuracy gap at that epoch. Optionally saves a 2-panel curve PNG.

Usage:
    python scripts/summarize_run.py models/exp0_baseline_clean/training_log.csv
    python scripts/summarize_run.py <log.csv> --plot docs/curves/exp0.png --name baseline_clean
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def load_log(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return [
            {k: float(v) for k, v in row.items() if v not in ("", None)}
            for row in csv.DictReader(f)
        ]


def summarise(rows: list[dict]) -> dict:
    best = max(rows, key=lambda r: r["val_acc"])
    return {
        "epochs_run":   int(rows[-1]["epoch"]),
        "best_val_acc": best["val_acc"],
        "best_val_loss": best["val_loss"],
        "best_epoch":   int(best["epoch"]),
        "train_acc_at_best": best["train_acc"],
        "gap_at_best":  best["train_acc"] - best["val_acc"],
        "final_train_acc": rows[-1]["train_acc"],
        "final_val_acc":   rows[-1]["val_acc"],
    }


def plot(rows: list[dict], out: Path, name: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [r["epoch"] for r in rows]
    best = max(rows, key=lambda r: r["val_acc"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    fig.suptitle(f"{name}  —  best val acc {best['val_acc']:.1%} @ epoch {int(best['epoch'])}",
                 fontsize=12, fontweight="bold")

    ax1.plot(ep, [r["train_loss"] for r in rows], label="train", color="#C26B2C")
    ax1.plot(ep, [r["val_loss"] for r in rows], label="val", color="#2A4E7A")
    ax1.axvline(best["epoch"], color="#B83030", ls="--", lw=1, alpha=0.6)
    ax1.set_title("Loss"); ax1.set_xlabel("epoch"); ax1.legend(); ax1.grid(alpha=0.2)

    ax2.plot(ep, [r["train_acc"] for r in rows], label="train", color="#C26B2C")
    ax2.plot(ep, [r["val_acc"] for r in rows], label="val", color="#2A4E7A")
    ax2.axvline(best["epoch"], color="#B83030", ls="--", lw=1, alpha=0.6)
    ax2.set_title("Accuracy"); ax2.set_xlabel("epoch"); ax2.legend(); ax2.grid(alpha=0.2)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"  curve → {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--plot", type=Path, default=None)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    rows = load_log(args.log)
    if not rows:
        print(f"Empty log: {args.log}")
        return
    name = args.name or args.log.parent.name
    s = summarise(rows)

    print(f"\n{name}")
    print(f"  epochs run        : {s['epochs_run']}")
    print(f"  best val acc      : {s['best_val_acc']:.4f}  ({s['best_val_acc']:.1%})")
    print(f"  best val loss     : {s['best_val_loss']:.4f}")
    print(f"  best epoch        : {s['best_epoch']}")
    print(f"  train acc @ best  : {s['train_acc_at_best']:.1%}")
    print(f"  train-val gap     : {s['gap_at_best']:.1%}")

    if args.plot:
        plot(rows, args.plot, name)

    # Markdown table row for pasting into experiments.md
    print(f"\n  md row:")
    print(f"  | {name} | — | {s['best_val_acc']:.1%} | {s['best_val_loss']:.3f} | "
          f"{s['best_epoch']} | {s['gap_at_best']:.1%} | — |")


if __name__ == "__main__":
    main()
