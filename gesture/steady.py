"""Ride out short tracking gaps.

The hand finder sometimes misses the hand for a frame or two (motion blur, a busy background).
Without this, every miss meant "the hand is gone": the cursor lost its reference point, and a
click sign that was still being held clicked a second time when the hand came back.
"""
from __future__ import annotations

from .classifier import TemporalSmoother


class SteadyGesture:
    """Temporal vote plus a short memory of where the hand was and what it was doing."""

    def __init__(self, smoother: TemporalSmoother, grace_ms: float = 180.0):
        self.smoother = smoother
        self.grace_ms = grace_ms
        self._last: tuple[str, float, tuple[float, float]] | None = None
        self._seen_at = 0.0

    def reset(self) -> None:
        self.smoother.reset()
        self._last = None

    def update(self, t: float, proba, anchor) -> tuple[str | None, float, tuple[float, float] | None]:
        """One camera frame. proba/anchor are None when no hand was found.

        Returns (label, confidence, anchor); (None, 0.0, None) once the hand is really gone.
        """
        if proba is not None and anchor is not None:
            label, conf = self.smoother.update(proba)
            self._last, self._seen_at = (label, conf, anchor), t
            return label, conf, anchor
        if self._last is not None and (t - self._seen_at) * 1000.0 <= self.grace_ms:
            return self._last
        self._last = None
        self.smoother.update(None)
        return None, 0.0, None
