"""Turn 21 MediaPipe hand landmarks into the 63 numbers the classifier learns from.

The features describe the *shape* of the hand only: they do not change when the hand
moves across the image, comes closer to the camera, or is a left hand (mirrored to look
like a right hand). This is what lets a small model learn from a few minutes of data.
"""
from __future__ import annotations

import numpy as np

N_LANDMARKS = 21
FEATURE_DIM = N_LANDMARKS * 3
WRIST = 0
MIDDLE_MCP = 9
THUMB_TIP = 4
INDEX_TIP = 8


def extract_features(landmarks: np.ndarray, label: str = "Right") -> np.ndarray:
    """landmarks: (21, 3) MediaPipe x, y, z.  label: "Left" or "Right" as detected.

    Returns a float vector of length 63 with the wrist at the origin and the wrist to
    middle-knuckle distance equal to 1. Returns zeros if the hand has no measurable size.
    """
    pts = np.asarray(landmarks, dtype=np.float64).reshape(N_LANDMARKS, 3).copy()
    if label == "Left":
        pts[:, 0] = -pts[:, 0]          # mirror so one model serves both hands
    pts -= pts[WRIST]
    scale = float(np.linalg.norm(pts[MIDDLE_MCP]))
    if scale < 1e-6:
        return np.zeros(FEATURE_DIM)
    return (pts / scale).ravel()


def pinch_gap(X: np.ndarray) -> np.ndarray:
    """Distance between thumb tip and index tip of every feature row (wrist to middle knuckle = 1)."""
    pts = np.asarray(X, dtype=np.float64).reshape(-1, N_LANDMARKS, 3)
    return np.linalg.norm(pts[:, THUMB_TIP] - pts[:, INDEX_TIP], axis=1)


def augment(X: np.ndarray, copies: int, rng: np.random.Generator) -> np.ndarray:
    """Make `copies` slightly changed versions of every row (training data only).

    Small in-plane rotation (+-15 degrees), a little uneven stretch (perspective) and
    landmark noise. The result has len(X) * copies rows, copy by copy.
    """
    X = np.asarray(X, dtype=np.float64)
    pts = X.reshape(len(X), N_LANDMARKS, 3)
    out = []
    for _ in range(copies):
        theta = rng.uniform(-0.26, 0.26, size=len(X))
        c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
        x, y = pts[:, :, 0], pts[:, :, 1]
        new = pts.copy()
        new[:, :, 0] = c * x - s * y
        new[:, :, 1] = s * x + c * y
        stretch = rng.uniform(0.92, 1.08, size=(len(X), 1, 3))
        new = new * stretch + rng.normal(0.0, 0.015, size=new.shape)
        new[:, WRIST, :] = 0.0
        out.append(new.reshape(len(X), FEATURE_DIM))
    return np.concatenate(out, axis=0)
