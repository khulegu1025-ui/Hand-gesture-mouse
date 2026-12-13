"""Fix a dark, washed-out or flat webcam picture so MediaPipe can find the hand.

Two steps, both a simple lookup table (under a millisecond):
  1. contrast: if nothing in the picture is really dark (glare, haze) or really bright (dim room),
     stretch the picture back to the full range, which also brings the colours back;
  2. brightness: a gamma curve lifts a dark picture and leaves bright parts alone.
The strength follows the room automatically and changes smoothly (no flicker). A normal picture is
returned untouched.
"""
from __future__ import annotations

import cv2
import numpy as np

TARGET = 105.0          # brightness (0-255) the typical pixel is lifted to
MIN_GAMMA = 0.30        # strongest lift (smaller = brighter, but also noisier)
SMOOTHING = 0.15        # how fast the strength follows the room (0..1)
NOT_NEEDED = 0.97       # gamma above this = bright enough
WASHED_OUT = (60.0, 100.0)    # darkest pixels above the first value = glare; fully corrected at the second
FLAT_TOP = (130.0, 180.0)     # brightest pixels below the second value = dim; fully stretched at the first
MAX_GAIN = 6.0                # never stretch more than this (noise would take over)


class HardwareBrightness:
    """Follows the light with the webcam's own brightness setting.

    The camera's setting acts BEFORE the picture is cut off at black and white, so it can save detail
    that no software can recover afterwards: raised for a shadowed hand or a dim room, lowered (down to
    `minimum`) for glare. `base` is the camera's normal setting. It is a slow feedback loop, so it does
    not flicker.
    """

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
        """The room's light (0-255) with our own lift taken out, for advice such as 'too dark'."""
        return max(picture_level - (self.current - self.base), 0.0)

    def update(self, picture_level: float, target: float | None = None, below: bool = False) -> int | None:
        """Give it the level of the latest picture (or palm). Returns a new setting to apply, or None.

        below=True allows going under the normal setting (glare). Without it a bright reading only takes
        a raised setting back to normal, and a setting already lowered stays put instead of bouncing.
        """
        if self._settle > 0:                 # the camera needs a few frames to apply a new setting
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
    """0 at `start`, 1 at `end`, straight line between (so corrections fade in, never jump)."""
    return min(max((value - start) / (end - start), 0.0), 1.0)


class AutoBrightness:
    def __init__(self, target: float = TARGET):
        self.enabled = True
        self.target = target
        self.brightness = 128.0          # typical (median) level of the camera's own picture, 0-255
        self._curve: np.ndarray | None = None      # smoothed (black point, white point, gamma)
        self._lut_curve = np.array([-10.0, -10.0, -10.0])
        self._lut = np.arange(256, dtype=np.uint8)

    def __call__(self, frame: np.ndarray, lift: float = 0.0) -> np.ndarray:
        """lift: how far the webcam's brightness setting is currently raised above normal."""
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
        if np.any(np.abs(self._curve - self._lut_curve) > (1.0, 1.0, 0.005)):   # rebuild only when it matters
            x = np.clip((np.arange(256, dtype=np.float32) - black) / (white - black), 0.0, 1.0)
            self._lut = np.clip(255.0 * x ** gamma, 0, 255).astype(np.uint8)
            self._lut_curve = self._curve.copy()
        # Always keep the colours, even though a very dark picture gets speckly: the hand finder needs
        # them. On darkened test footage a colour boost found the hand 98% of the time, a gray one 28%.
        return cv2.LUT(frame, self._lut)
