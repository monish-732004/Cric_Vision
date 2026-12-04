"""Blind label audit for the lofted vs down_the_wicket val clips.

Clips play one at a time in an OpenCV window, enlarged and looping at half speed. The window
shows only the clip number. Labels and predictions are never displayed.

Keys:
    1 = Both (stepped out AND hit it in the air)
    2 = Lofted only (stayed in the crease, hit in the air)
    3 = DTW only (stepped out, kept it on the ground)
    4 = Can't tell
    r = replay from the start   b = previous clip   q = save and quit

Every answer is saved straight away to docs/eval/audit_results.csv. On restart, clips you
have already answered are skipped. Going back with b lets you change an answer.

Usage:
    py -3 scripts/audit_clips.py
    py -3 scripts/audit_clips.py --demo-seconds 3    # play the first clip briefly, save nothing
    py -3 scripts/audit_clips.py --input docs/eval/audit_control.csv --output docs/eval/audit_control_results.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
CLIPS_CSV = BASE_DIR / "docs" / "eval" / "lofted_vs_dtw.csv"
RESULTS_CSV = BASE_DIR / "docs" / "eval" / "audit_results.csv"
WINDOW = "Label audit"
WIDTH = 900
SPEED = 0.5
ANSWERS = {ord("1"): "both", ord("2"): "lofted_only", ord("3"): "dtw_only", ord("4"): "cant_tell"}
FIELDS = ["clip_path", "answer", "dataset_label", "model_prediction"]
HELP = """Keys: 1 = Both (stepped out AND in the air)   2 = Lofted only (in crease, in the air)
      3 = DTW only (stepped out, on the ground)  4 = Can't tell
      r = replay   b = previous clip   q = save and quit"""


def load_clips(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        clips = list(csv.DictReader(f))
    clips.sort(key=lambda c: c["clip_path"])   # fixed order before the seeded shuffle
    random.Random(0).shuffle(clips)
    return clips


def load_results(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["clip_path"]: r for r in csv.DictReader(f) if r.get("answer")}


def save_results(path: Path, results: dict[str, dict], order: list[dict]) -> None:
    """Write every answer so far, in audit order. The temp-file swap keeps the CSV whole if interrupted."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for c in order:
            if c["clip_path"] in results:
                w.writerow(results[c["clip_path"]])
    os.replace(tmp, path)


def read_clip(path: str) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        frames.append(cv2.resize(frame, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_CUBIC))
    cap.release()
    if not frames:
        raise RuntimeError(f"could not read any frames from {path}")
    return frames, fps


def caption(frame: np.ndarray, text: str) -> np.ndarray:
    out = frame.copy()
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.rectangle(out, (8, 8), (24 + tw, 24 + th), (0, 0, 0), -1)
    cv2.putText(out, text, (16, 16 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def play(frames: list[np.ndarray], fps: float, text: str, max_seconds: float | None = None) -> int:
    """Loop the clip until a key is pressed. Returns the key code, or -1 if the window closes or time runs out."""
    delay = max(1, round(1000 / (fps * SPEED)))
    shown = [caption(f, text) for f in frames]
    start = time.time()
    i = 0
    while True:
        cv2.imshow(WINDOW, shown[i])
        key = cv2.waitKey(delay) & 0xFF
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return -1
        if key != 255:
            if key == ord("r"):
                i = 0
                continue
            return key
        if max_seconds is not None and time.time() - start >= max_seconds:
            return -1
        i = (i + 1) % len(shown)


def summary(results: dict[str, dict]) -> None:
    import pandas as pd
    df = pd.DataFrame(results.values())
    print(f"\nAll {len(df)} clips audited.\n\nYour answers:")
    print(df.answer.value_counts().reindex(ANSWERS.values(), fill_value=0).to_string())
    print("\nYour answer (rows) vs dataset label (columns):")
    print(pd.crosstab(df.answer, df.dataset_label, margins=True).reindex(
        list(ANSWERS.values()) + ["All"], fill_value=0).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", "--clips", dest="clips", default=str(CLIPS_CSV),
                    help="Clips to audit: needs clip_path, true_label and predicted columns")
    ap.add_argument("--output", "--results", dest="results", default=str(RESULTS_CSV),
                    help="Where answers are saved; rerun with the same path to resume")
    ap.add_argument("--demo-seconds", type=float, default=None,
                    help="Play the first clip for this many seconds, then exit without saving")
    args = ap.parse_args()

    clips = load_clips(Path(args.clips))
    results_path = Path(args.results)
    results = load_results(results_path)
    n = len(clips)
    todo = [i for i, c in enumerate(clips) if c["clip_path"] not in results]
    if not todo:
        summary(results)
        return

    print(HELP)
    print(f"\n{len(results)} of {n} already answered. Starting at clip {todo[0] + 1}.")
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

    if args.demo_seconds is not None:
        c = clips[todo[0]]
        frames, fps = read_clip(c["clip_path"])
        start = time.time()
        play(frames, fps, f"Clip {todo[0] + 1} / {n}", max_seconds=args.demo_seconds)
        print(f"Demo: played {len(frames)} frames at {fps:.0f} fps x {SPEED} for "
              f"{time.time() - start:.1f} s, window {frames[0].shape[1]}x{frames[0].shape[0]}. Nothing saved.")
        cv2.destroyAllWindows()
        return

    i = todo[0]
    while 0 <= i < n:
        c = clips[i]
        frames, fps = read_clip(c["clip_path"])
        done = c["clip_path"] in results
        key = play(frames, fps, f"Clip {i + 1} / {n}" + ("  (answered)" if done else ""))
        if key in (-1, ord("q")):
            break
        if key == ord("b"):
            i = max(0, i - 1)
            continue
        if key in ANSWERS:
            results[c["clip_path"]] = {"clip_path": c["clip_path"], "answer": ANSWERS[key],
                                       "dataset_label": c["true_label"], "model_prediction": c["predicted"]}
            save_results(results_path, results, clips)
            print(f"Clip {i + 1} / {n}: saved ({len(results)} / {n} answered)")
            i += 1
            # After a correction via b, carry on from the next unanswered clip.
            while i < n and clips[i]["clip_path"] in results:
                i += 1
        # Any other key is ignored and the clip keeps playing.

    cv2.destroyAllWindows()
    save_results(results_path, results, clips)
    if len(results) == n:
        summary(results)
    else:
        print(f"\nSaved {len(results)} / {n} answers to {results_path}. Run again to resume.")


if __name__ == "__main__":
    main()
