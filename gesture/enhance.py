"""Fix a dark, washed-out or flat webcam picture so MediaPipe can find the hand.

A contrast stretch and a gamma curve, both lookup tables. The strength follows the room
smoothly, and a normal picture is returned untouched.
"""
from __future__ import annotations

import cv2
import numpy as np

TARGET = 105.0  # level the typical pixel is lifted to (0-255)
MIN_GAMMA = 0.30  # strongest lift (smaller = brighter, but also noisier)
SMOOTHING = 0.15
NOT_NEEDED = 0.97
WASHED_OUT = (60.0, 100.0)  # darkest pixels above the first value = glare (fully fixed at the second)
FLAT_TOP = (130.0, 180.0)  # brightest pixels below the second value = dim (fully stretched at the first)
MAX_GAIN = 6.0


class HardwareBrightness:
    """Follows the light with the webcam's own brightness setting, which acts before the picture is cut off at black and white."""

    def __init__(self, base: int, maximum: int, target: float = 90.0, gain: float = 0.7,
                 deadband: float = 12.0, settle_frames: int = 8, smoothing: float = 0.25,
                 minimum: int | None = None):
        self.base = int(base)
        self.maximum = max(int(maximum), self.base)
        self.minimum = self.base if minimum is None else min(int(minimum), self.base)
        self.current = self.base
        self.target = target
        self.gain = gain
        self.deadband = deadband
        self.settle_frames = settle_frames
        self.smoothing = smoothing
        self._avg: float | None = None
        self._settle = 0

    def scene_level(self, picture_level: float) -> float:
        return max(picture_level - (self.current - self.base), 0.0)

    def update(self, picture_level: float, target: float | None = None, below: bool = False) -> int | None:
        if self._settle > 0:  # the camera needs a few frames to apply a new setting
            self._settle -= 1
            return None
        self._avg = picture_level if self._avg is None else self._avg + self.smoothing * (picture_level - self._avg)
        error = (self.target if target is None else target) - self._avg
        if abs(error) < self.deadband:
            return None
        floor = self.minimum if below else min(self.current, self.base)
        wanted = int(round(min(max(self.current + self.gain * error, floor), self.maximum)))
        if wanted == self.current:
            return None
        self.current = wanted
        self._settle = self.settle_frames
        self._avg = None
        return wanted


def _ramp(value: float, start: float, end: float) -> float:
    return min(max((value - start) / (end - start), 0.0), 1.0)


class AutoBrightness:
    def __init__(self, target: float = TARGET):
        self.enabled = True
        self.target = target
        self.brightness = 128.0
        self._curve: np.ndarray | None = None
        self._lut_curve = np.array([-10.0, -10.0, -10.0])
        self._lut = np.arange(256, dtype=np.uint8)

    def __call__(self, frame: np.ndarray, lift: float = 0.0) -> np.ndarray:
        # the median ignores a bright lamp in the corner, so a dark room is still seen as dark
        darkest, level, brightest = (float(v) for v in np.percentile(frame[::8, ::8], (1, 50, 99)))
        self.brightness = level
        if not self.enabled:
            return frame
        black = min(darkest, 170.0) * _ramp(darkest, *WASHED_OUT)
        # raising the webcam adds the same grey everywhere: take it out again, but never cut real shadows
        black = max(black, min(max(lift, 0.0), darkest, 170.0))
        white = 255.0 - (255.0 - brightest) * (1.0 - _ramp(brightest, *FLAT_TOP))
        white = max(white, black + 255.0 / MAX_GAIN)
        stretched = min(max((level - black) / (white - black), 1.0 / 255.0), 0.99)
        gamma = 1.0
        if stretched * 255.0 < self.target:
            gamma = min(max(float(np.log(self.target / 255.0) / np.log(stretched)), MIN_GAMMA), 1.0)
        wanted = np.array([black, white, gamma])
        self._curve = wanted if self._curve is None else self._curve + SMOOTHING * (wanted - self._curve)
        black, white, gamma = self._curve
        if black < 2.0 and white > 250.0 and gamma >= NOT_NEEDED:
            return frame
        if np.any(np.abs(self._curve - self._lut_curve) > (1.0, 1.0, 0.005)):
            x = np.clip((np.arange(256, dtype=np.float32) - black) / (white - black), 0.0, 1.0)
            self._lut = np.clip(255.0 * x ** gamma, 0, 255).astype(np.uint8)
            self._lut_curve = self._curve.copy()
        # Always keep the colours, even though a very dark picture gets speckly: the hand finder needs
        # them. On darkened test footage a colour boost found the hand 98% of the time, a gray one 28%.
        return cv2.LUT(frame, self._lut)
