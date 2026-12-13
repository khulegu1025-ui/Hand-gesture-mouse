"""Save training results (metrics.json and a confusion-matrix picture) for the report."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np


def confusion_figure(confusion: np.ndarray, classes: list[str]):
    """A matplotlib Figure of the confusion matrix (rows = real gesture, columns = predicted)."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(6.4, 5.4), dpi=120)
    ax = fig.subplots()
    im = ax.imshow(confusion, cmap="Blues")
    ax.set_xticks(range(len(classes)), labels=classes, rotation=40, ha="right")
    ax.set_yticks(range(len(classes)), labels=classes)
    ax.set_xlabel("Predicted gesture")
    ax.set_ylabel("Real gesture")
    ax.set_title("Confusion matrix (all held-out test samples)")
    top = confusion.max() if confusion.size else 0
    for i in range(confusion.shape[0]):
        for j in range(confusion.shape[1]):
            v = int(confusion[i, j])
            ax.text(j, i, v, ha="center", va="center",
                    color="white" if top and v > top / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


def save_training_artifacts(result, sample_counts: dict[str, int], out_dir: Path | str) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    png_path = out_dir / "confusion_matrix.png"
    metrics_path.write_text(json.dumps({
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "best_model": result.best_name,
        "classes": result.classes,
        "table": result.table,
        "confusion": result.confusion.tolist(),
        "report": result.report,
        "grouped_split": result.grouped_split,
        "n_train": result.n_train,
        "n_test": result.n_test,
        "n_splits": result.n_splits,
        "skipped": result.skipped,
        "sample_counts": sample_counts,
    }, indent=2), encoding="utf-8")
    confusion_figure(result.confusion, result.classes).savefig(png_path)
    return {"metrics": metrics_path, "confusion_png": png_path}
