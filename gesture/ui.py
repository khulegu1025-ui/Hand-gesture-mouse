"""Drawing on the preview window: hand skeleton, recognised gesture, FPS and latency."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from .advice import lighting_hint
from .config import ICON_DIR

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
COLORS = {  # BGR
    "move": (80, 220, 80), "left_click": (70, 70, 255), "right_click": (255, 130, 60),
    "drag": (0, 170, 255), "scroll": (255, 210, 0), "pause": (200, 200, 200),
    "neutral": (140, 140, 140), "none": (90, 90, 90),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(img, text, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


@lru_cache(maxsize=64)
def load_icon(gesture: str, size: int) -> np.ndarray:
    """The picture of a gesture as a size x size BGRA array (transparent background)."""
    img = cv2.imread(str(ICON_DIR / f"{gesture}.png"), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Missing gesture picture {ICON_DIR / (gesture + '.png')}")
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def blit_icon(frame: np.ndarray, icon: np.ndarray, x: int, y: int) -> None:
    """Paste a BGRA picture onto a BGR frame at (x, y); parts outside the frame are cut off."""
    h, w = icon.shape[:2]
    fx0, fy0 = max(x, 0), max(y, 0)
    fx1, fy1 = min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
    if fx1 <= fx0 or fy1 <= fy0:
        return
    part = icon[fy0 - y:fy1 - y, fx0 - x:fx1 - x]
    alpha = part[:, :, 3:4].astype(np.float32) / 255.0
    roi = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    frame[fy0:fy1, fx0:fx1] = (part[:, :, :3] * alpha + roi * (1.0 - alpha)).astype(np.uint8)


def draw_panel(frame: np.ndarray, lines: list[tuple[str, float, tuple]], alpha: float = 0.62) -> int:
    """Dark translucent box at the top with lines of (text, scale, BGR colour). Returns its height."""
    heights = [int(36 * scale) + 4 for _, scale, _ in lines]
    total = sum(heights) + 12
    w = frame.shape[1]
    roi = frame[0:total, 0:w]
    frame[0:total, 0:w] = cv2.addWeighted(roi, 1 - alpha, np.zeros_like(roi), alpha, 0)
    y = 8
    for (text, scale, color), h in zip(lines, heights):
        y += h
        _text(frame, text, (12, y - 8), scale, color, 2 if scale >= 0.7 else 1)
    return total


def draw_progress(frame: np.ndarray, fraction: float, color=(60, 60, 255)) -> None:
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 10), (w, h), (30, 30, 30), -1)
    cv2.rectangle(frame, (0, h - 10), (int(w * min(max(fraction, 0.0), 1.0)), h), color, -1)


def draw_skeleton(frame: np.ndarray, landmarks: np.ndarray, color) -> None:
    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _ in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 3, (255, 255, 255), -1, cv2.LINE_AA)


def draw_hud(frame, result, label, conf, state, fps, cam_fps, latency_ms, enabled, dry_run,
             brightness: float = 128.0, notice: str | None = None,
             white: float = 0.0, palm: float | None = None) -> None:
    h, w = frame.shape[:2]
    shown = label or "none"
    color = COLORS.get(shown, COLORS["none"])
    if result is not None:
        draw_skeleton(frame, result.landmarks, color)
        ax, ay = result.anchor
        cv2.circle(frame, (int(ax * w), int(ay * h)), 8, color, 2, cv2.LINE_AA)
    _text(frame, f"{shown.replace('_', ' ')}  {conf * 100:.0f}%", (10, 28), 0.8, color, 2)
    _text(frame, f"state: {state.replace('_', ' ')}", (10, 52), 0.5)
    _text(frame, f"FPS {fps:4.1f} (camera {cam_fps:4.1f})   latency {latency_ms:4.1f} ms", (10, h - 32), 0.5)
    _text(frame, "F8 pause/resume   F9 or Q quit", (10, h - 12), 0.5, (200, 200, 200))
    hint = lighting_hint(brightness, white, palm)
    if hint:
        _text(frame, hint, (10, 76), 0.55, (0, 140, 255), 2)
    elif 0 < cam_fps < 24:
        _text(frame, "LOW CAMERA FPS - add light", (10, 76), 0.55, (0, 140, 255), 2)
    if notice:
        _text(frame, notice, (10, 100), 0.55, (0, 220, 255), 2)
    if not enabled:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 4)
        _text(frame, "CONTROL OFF (F8 = resume)", (w - 300, 28), 0.6, (80, 80, 255), 2)
    elif dry_run:
        _text(frame, "DRY RUN - mouse not moving", (w - 300, 28), 0.6, (0, 220, 255), 2)
