"""Measure the light in a camera picture and decide what the webcam brightness should follow.

When a window or lamp is behind you the whole picture looks bright while your hand is dark,
so the palm is measured once a hand is seen.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

PALM_POINTS = (0, 5, 9, 13, 17)  # wrist and knuckles: a patch that is all skin
PALM_TARGET = 115.0
PALM_WASHED_OUT = 185.0
PICTURE_TARGET = 90.0
GLARE_WHITE = 0.30  # share of pure white pixels that counts as glare
GLARE_AIM = (230.0, 150.0)  # (level, target) that turns the camera down


@dataclass
class Reading:
    level: float
    white: float
    palm: float | None = None


def _palm_level(frame: np.ndarray, landmarks: np.ndarray) -> float | None:
    h, w = frame.shape[:2]
    pts = (np.asarray(landmarks)[list(PALM_POINTS), :2] * (w, h)).astype(np.int32)
    x, y, bw, bh = cv2.boundingRect(pts)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + bw, w), min(y + bh, h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts - (x0, y0)), 1)
    inside = frame[y0:y1, x0:x1][mask == 1]
    return float(np.median(inside)) if len(inside) >= 12 else None


def measure(frame: np.ndarray, landmarks: np.ndarray | None = None) -> Reading:
    small = frame[::4, ::4]
    white = float((small.min(axis=2) > 247).mean())
    palm = _palm_level(frame, landmarks) if landmarks is not None else None
    return Reading(float(np.median(small)), white, palm)


def aim(reading: Reading) -> tuple[float, float, bool]:
    if reading.palm is not None:
        return reading.palm, PALM_TARGET, reading.palm > PALM_WASHED_OUT
    if reading.white > GLARE_WHITE:
        return (*GLARE_AIM, True)
    return reading.level, PICTURE_TARGET, False
