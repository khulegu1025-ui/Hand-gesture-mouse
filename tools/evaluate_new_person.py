"""Score the saved model on samples recorded by another person.

    python tools/evaluate_new_person.py path/to/their/gestures.csv

How to get that file: the classmate runs collect_data.py on their own copy of the project (about
3 minutes, or 50 samples per gesture are enough) and sends you data/gestures.csv. Nothing is
trained here, the model in models/ only predicts, so the accuracy is on a hand it has never seen.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gesture.classifier import MAX_CLICK_PINCH_GAP, GestureClassifier  # noqa: E402
from gesture.config import GESTURE_MODEL_PATH  # noqa: E402
from gesture.dataset import load_dataset  # noqa: E402
from gesture.features import pinch_gap  # noqa: E402


def evaluate(model, X: np.ndarray, y: np.ndarray) -> dict:
    # same rule as in training: a left_click sample whose fingers do not touch is not a click yet
    keep = ~((y == "left_click") & (pinch_gap(X) > MAX_CLICK_PINCH_GAP))
    X, y = X[keep], y[keep]
    pred = np.array([model.classes[int(np.argmax(model.predict_proba(row)))] for row in X])
    labels = [c for c in model.classes if c in set(y) or c in set(pred)]
    return {
        "n": len(y),
        "skipped": int((~keep).sum()),
        "accuracy": float(accuracy_score(y, pred)),
        "f1_macro": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        # pause and neutral both leave the mouse alone, so mixing them up costs nothing
        "accuracy_pause_as_neutral": float(np.mean(np.where(pred == "pause", "neutral", pred) == np.where(y == "pause", "neutral", y))),
        "per_gesture": {g: float(np.mean(pred[y == g] == g)) for g in labels if (y == g).any()},
        "labels": labels,
        "confusion": confusion_matrix(y, pred, labels=labels),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv", type=Path, help="gestures.csv recorded by the other person")
    ap.add_argument("--model", type=Path, default=GESTURE_MODEL_PATH)
    args = ap.parse_args()

    X, y, _ = load_dataset(args.csv)
    if len(y) == 0:
        sys.exit(f"No samples in {args.csv}")
    res = evaluate(GestureClassifier.load(args.model), X, y)

    print(f"samples: {res['n']}  (left out: {res['skipped']} left_click samples with the fingers apart)")
    print(f"accuracy: {res['accuracy'] * 100:.2f}%   macro F1: {res['f1_macro'] * 100:.2f}%")
    print(f"accuracy if pause and neutral count as the same (both do nothing): {res['accuracy_pause_as_neutral'] * 100:.2f}%")
    print("share of each gesture recognised:")
    for g, v in res["per_gesture"].items():
        print(f"  {g:<12}{v * 100:6.1f}%")
    conf, labels = res["confusion"], res["labels"]
    off = [(conf[i, j], labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels)) if i != j and conf[i, j]]
    print("largest confusions (true -> read as):",
          "; ".join(f"{n} {a} -> {b}" for n, a, b in sorted(off, reverse=True)[:4]) or "none")


if __name__ == "__main__":
    main()
