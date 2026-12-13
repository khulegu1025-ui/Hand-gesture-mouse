"""Training samples stored as a plain CSV: gesture, group, f0 ... f62.

`group` identifies one continuous recording burst. Training keeps whole groups together
when it splits train and test, so the reported accuracy is not inflated by near-identical
neighbouring video frames.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from .features import FEATURE_DIM

HEADER = ["gesture", "group"] + [f"f{i}" for i in range(FEATURE_DIM)]


def append_samples(path: Path | str, gesture: str, group: int, feats: np.ndarray) -> None:
    feats = np.atleast_2d(np.asarray(feats, dtype=np.float64))
    if feats.shape[1] != FEATURE_DIM:
        raise ValueError(f"expected {FEATURE_DIM} features per sample, got {feats.shape[1]}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if new_file:
            writer.writerow(HEADER)
        for row in feats:
            writer.writerow([gesture, int(group)] + [f"{v:.6f}" for v in row])


def load_dataset(path: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X (n, 63), y (n,) of gesture names, groups (n,) of ints)."""
    path = Path(path)
    if not path.exists():
        return np.zeros((0, FEATURE_DIM)), np.array([], dtype=str), np.array([], dtype=int)
    ys, gs, rows = [], [], []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        next(reader, None)
        for r in reader:
            if len(r) != FEATURE_DIM + 2:
                continue
            ys.append(r[0])
            gs.append(int(r[1]))
            rows.append([float(v) for v in r[2:]])
    if not rows:
        return np.zeros((0, FEATURE_DIM)), np.array([], dtype=str), np.array([], dtype=int)
    return np.array(rows), np.array(ys), np.array(gs)


def count_by_gesture(path: Path | str) -> dict[str, int]:
    _, y, _ = load_dataset(path)
    return dict(Counter(y.tolist()))


def delete_gesture(path: Path | str, gesture: str) -> None:
    """Remove every sample of one gesture (used to re-record it)."""
    X, y, g = load_dataset(path)
    keep = y != gesture
    path = Path(path)
    path.unlink(missing_ok=True)
    for name in dict.fromkeys(y[keep].tolist()):
        for grp in dict.fromkeys(g[keep & (y == name)].tolist()):
            sel = keep & (y == name) & (g == grp)
            append_samples(path, name, grp, X[sel])
