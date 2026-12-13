"""Train the gesture classifier from the recorded samples.

    python train_model.py

Compares an MLP neural network, an SVM and a random forest on recordings the models have
never seen, keeps the best fast one, and saves:
    models/gesture_model.joblib   the model used by run_controller.py
    models/metrics.json           accuracy table, confusion matrix, per-gesture report
    models/confusion_matrix.png   picture for your report
"""
from __future__ import annotations

import argparse
import sys

from gesture.classifier import save_model, train_and_compare
from gesture.config import DATASET_PATH, GESTURE_MODEL_PATH, MODEL_DIR
from gesture.dataset import count_by_gesture, load_dataset
from gesture.reporting import save_training_artifacts


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Train the hand gesture model.")
    p.add_argument("--data", default=str(DATASET_PATH))
    p.add_argument("--out", default=str(GESTURE_MODEL_PATH))
    p.add_argument("--artifacts", default=str(MODEL_DIR), help="folder for metrics.json and the picture")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    X, y, groups = load_dataset(args.data)
    if len(X) == 0:
        print(f"No samples found in {args.data}.\nRecord your gestures first:  python collect_data.py")
        return 1
    counts = count_by_gesture(args.data)
    print("Samples per gesture:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))

    try:
        result = train_and_compare(X, y, groups, seed=args.seed)
    except ValueError as exc:
        print(f"\n{exc}")
        return 1

    how = (f"whole recordings held out; scores are the mean of {result.n_splits} such splits"
           if result.grouped_split else "random split")
    print(f"\nTrained on {result.n_train} samples, tested on {result.n_test} samples ({how}).\n")
    if result.skipped:
        print(f"Skipped {result.skipped} left_click samples in which thumb and index finger did not touch.\n")
    print(f"{'model':<14}{'accuracy':>10}{'F1 (macro)':>12}{'ms/prediction':>15}")
    for row in result.table:
        mark = "  <- saved" if row["name"] == result.best_name else ""
        print(f"{row['name']:<14}{row['accuracy']:>10.3f}{row['f1_macro']:>12.3f}"
              f"{row['latency_ms']:>15.2f}{mark}")
    print("\n" + result.report)

    save_model(result, args.out)
    paths = save_training_artifacts(result, counts, args.artifacts)
    print(f"Saved model to {args.out}")
    print(f"Saved {paths['metrics']} and {paths['confusion_png']}")
    print("\nNext:  python run_controller.py --dry-run   (safe test)   then   python run_controller.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
