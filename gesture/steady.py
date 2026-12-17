"""Ride out short tracking gaps.

The hand finder sometimes misses a frame or two. Without this the cursor lost its reference
point and a held click sign could click again when the hand came back.
"""
from __future__ import annotations

from .classifier import TemporalSmoother


class SteadyGesture:
    def __init__(self, smoother: TemporalSmoother, grace_ms: float = 180.0):
        self.smoother = smoother
        self.grace_ms = grace_ms
        self._last: tuple[str, float, tuple[float, float]] | None = None
        self._seen_at = 0.0

    def reset(self) -> None:
        self.smoother.reset()
        self._last = None

    def update(self, t: float, proba, anchor) -> tuple[str | None, float, tuple[float, float] | None]:
        """Returns (label, confidence, anchor); (None, 0.0, None) once the hand is really gone."""
        if proba is not None and anchor is not None:
            label, conf = self.smoother.update(proba)
            self._last, self._seen_at = (label, conf, anchor), t
            return label, conf, anchor
        if self._last is not None and (t - self._seen_at) * 1000.0 <= self.grace_ms:
            return self._last
        self._last = None
        self.smoother.update(None)
        return None, 0.0, None
