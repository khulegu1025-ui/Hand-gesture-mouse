"""Measure the light in a camera picture and decide what the webcam's brightness should follow.

The whole picture is a poor guide when a window or lamp is behind you: the picture looks bright while
your hand is a dark shadow. So once a hand is seen, the palm itself is measured.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

PALM_POINTS = (0, 5, 9, 13, 17)     # wrist and the knuckles: a patch that is all skin
PALM_TARGET = 115.0                 # how bright (0-255) the palm should be
PALM_WASHED_OUT = 185.0             # a palm brighter than this is losing its detail
PICTURE_TARGET = 90.0               # how bright the typical pixel should be while no hand is seen
GLARE_WHITE = 0.30                  # this share of pure white pixels = far too bright
GLARE_AIM = (230.0, 150.0)          # (level, target) that turns the camera down


@dataclass
class Reading:
    level: float                    # typical (median) brightness of the picture
    white: float                    # share of the picture that is pure white
    palm: float | None = None       # brightness of the palm, when a hand is known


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
    """frame: the camera's own picture, before any brightening. landmarks: the last seen hand."""
    small = frame[::4, ::4]
    white = float((small.min(axis=2) > 247).mean())
    palm = _palm_level(frame, landmarks) if landmarks is not None else None
    return Reading(float(np.median(small)), white, palm)


def aim(reading: Reading) -> tuple[float, float, bool]:
    """(level now, level wanted, may go below the normal setting) for the webcam's brightness.

    A hand, when seen, counts more than anything behind it. The setting only goes below normal for real
    glare; an ordinary bright room is left alone.
    """
    if reading.palm is not None:
        return reading.palm, PALM_TARGET, reading.palm > PALM_WASHED_OUT
    if reading.white > GLARE_WHITE:
        return (*GLARE_AIM, True)
    return reading.level, PICTURE_TARGET, False
