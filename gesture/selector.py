"""Decide which visible hand controls the mouse.

Both hands are tracked. Only the mouse hand (Right by default) is followed, then it is tracked
by position, and the choice is corrected if it turns out to be the other hand.
"""
from __future__ import annotations

import numpy as np

# MediaPipe names hands the other way round on a mirrored (selfie) picture like ours.
MEDIAPIPE_NAME = {"Right": "Left", "Left": "Right"}


def _size(hand) -> float:
    return float(np.linalg.norm((hand.landmarks[9, :2] - hand.landmarks[0, :2]) * (4.0, 3.0)))


class HandSelector:
    def __init__(self, hand: str = "Right", max_jump: float = 0.35, lost_ms: float = 400.0,
                 switch_frames: int = 8):
        self.hand = hand
        self.max_jump = max_jump
        self.lost_ms = lost_ms
        self.switch_frames = switch_frames
        self._pos: tuple[float, float] | None = None
        self._seen = 0.0
        self._wrong = 0

    def choose(self, ts_ms: float, hands: list):
        """The hand to use in this frame, or None. Sets .new_hand if it is a different hand than before."""
        mine = [h for h in hands if self.hand == "Any" or h.label == MEDIAPIPE_NAME[self.hand]]
        tracking = self._pos is not None and ts_ms - self._seen <= self.lost_ms
        near = None
        if tracking and hands:
            distance = [float(np.hypot(h.anchor[0] - self._pos[0], h.anchor[1] - self._pos[1])) for h in hands]
            k = int(np.argmin(distance))
            if distance[k] <= self.max_jump:
                near = hands[k]

        chosen, new = None, False
        if near is not None:
            chosen = near
            if mine and not any(near is h for h in mine):  # your mouse hand: "Right", "Left" or "Any"
                self._wrong += 1
                if self._wrong >= self.switch_frames:
                    chosen, new, self._wrong = max(mine, key=_size), True, 0
            else:
                self._wrong = 0
        elif mine:
            chosen = max(mine, key=_size)
            new = tracking and self.hand == "Any"
            self._wrong = 0

        if chosen is None:
            return None
        self._pos, self._seen = chosen.anchor, ts_ms
        chosen.new_hand = new
        return chosen
