"""Reproduce the numbers quoted in the report from the recorded samples.

    python tools/reproduce_numbers.py

Takes about a minute. It only reads data/gestures.csv and the first recording in
data/first_attempt/ (if present); it writes no files and does not touch models/.
Speed figures (frames per second, milliseconds) depend on your computer and are shown by the
preview window of run_controller.py, so they are not computed here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gesture.classifier as clf  # noqa: E402
from gesture.dataset import count_by_gesture, load_dataset  # noqa: E402
from gesture.features import FEATURE_DIM, pinch_gap  # noqa: E402

DATA = ROOT / "data" / "gestures.csv"
FIRST = ROOT / "data" / "first_attempt" / "gestures_first_attempt.csv"


def show_table(result) -> None:
    print(f"  {'model':<14}{'accuracy':>10}{'F1 (macro)':>12}{'ms/prediction':>15}")
    for row in result.table:
        mark = "  <- saved" if row["name"] == result.best_name else ""
        print(f"  {row['name']:<14}{row['accuracy'] * 100:>9.2f}%{row['f1_macro'] * 100:>11.2f}%"
              f"{row['latency_ms']:>15.2f}{mark}")


def main() -> int:
    X, y, groups = load_dataset(DATA)
    print("DATASET (Chapter 4, Dataset)")
    print(f"  samples: {len(X):,}   recordings: {len(set(groups))}   numbers per sample: {FEATURE_DIM}")
    print("  per gesture:", ", ".join(f"{k}={v}" for k, v in sorted(count_by_gesture(DATA).items())))

    print("\nCURRENT DATA, whole recordings held out (Chapter 4, Training and Results)")
    result = clf.train_and_compare(X, y, groups, seed=42)
    print(f"  split sizes: train {result.n_train:,}, test {result.n_test:,}   splits: {result.n_splits}   "
          f"left_click samples left out: {result.skipped}")
    show_table(result)
    print(f"  samples tested over all splits: {int(result.confusion.sum()):,}")
    cm, names = result.confusion, result.classes
    off = [(int(cm[i, j]), names[i], names[j]) for i in range(len(names)) for j in range(len(names)) if i != j]
    print("  largest confusions (true -> read as):",
          "; ".join(f"{a} {b} -> {c}" for a, b, c in sorted(off, reverse=True)[:4]))
    for g in ("left_click", "right_click"):
        k = names.index(g)
        print(f"  precision of {g}: {cm[k, k] / max(cm[:, k].sum(), 1):.2f}")

    print("\nFIRST RECORDING, before the clearer instructions (Chapter 4, Improving the Data)")
    if not FIRST.exists():
        print("  data/first_attempt/ is not included here, so this part is skipped.")
        return 0
    X1, y1, g1 = load_dataset(FIRST)
    click = y1 == "left_click"
    far = int((pinch_gap(X1[click]) > clf.MAX_CLICK_PINCH_GAP).sum())
    print(f"  left_click samples in which thumb and index finger did not touch: {far} of {int(click.sum())}")
    keep, clf.MAX_CLICK_PINCH_GAP = clf.MAX_CLICK_PINCH_GAP, 1e9   # that filter did not exist yet
    try:
        first = clf.train_and_compare(X1, y1, g1, seed=42)
    finally:
        clf.MAX_CLICK_PINCH_GAP = keep
    show_table(first)
    return 0


if __name__ == "__main__":
    sys.exit(main())
