"""MediaPipe hand landmark detection (Tasks API, VIDEO mode = tracks between frames, fast)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .selector import MEDIAPIPE_NAME, HandSelector

ANCHOR_LANDMARKS = (5, 9)       # index and middle knuckles: they barely move when fingers bend


@dataclass
class HandResult:
    landmarks: np.ndarray       # (21, 3) x, y in 0..1 of the (mirrored) image, z relative depth
    label: str                  # MediaPipe's name, "Left" or "Right" (features are built with this one)
    score: float
    new_hand: bool = False      # True on the frame the tracker moves over to a different hand

    @property
    def anchor(self) -> tuple[float, float]:
        pts = self.landmarks[list(ANCHOR_LANDMARKS), :2].mean(axis=0)
        return float(pts[0]), float(pts[1])

    @property
    def user_hand(self) -> str:
        """Which of YOUR hands this is, on our mirrored picture."""
        return MEDIAPIPE_NAME.get(self.label, self.label)


class HandTracker:
    def __init__(self, model_path: Path | str, hand: str = "Any", num_hands: int = 2,
                 image_mode: bool = False, min_confidence: float = 0.35):
        """hand = your mouse hand ("Right", "Left" or "Any").
        image_mode=True is for unrelated single photos (Streamlit); False is for live video."""
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Hand model not found at {model_path}. Run:  python download_model.py")
        self.hand = hand
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE if image_mode else vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._image_mode = image_mode
        self._last_ts = -1
        self._selector = HandSelector(hand)
        self.ignored: str | None = None      # your other hand, when it is the only one in view

    def process(self, frame_bgr: np.ndarray, ts_ms: int) -> HandResult | None:
        """Find the hand to use in this frame, or None. ts_ms must keep increasing."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._image_mode:
            result = self._landmarker.detect(image)
        else:
            ts_ms = max(int(ts_ms), self._last_ts + 1)
            self._last_ts = ts_ms
            result = self._landmarker.detect_for_video(image, ts_ms)
        hands = [
            HandResult(np.array([[p.x, p.y, p.z] for p in points], dtype=np.float64),
                       handed[0].category_name, float(handed[0].score))
            for points, handed in zip(result.hand_landmarks, result.handedness)
        ]
        if self._image_mode:
            self._selector = HandSelector(self.hand)          # unrelated photos: nothing to follow
        chosen = self._selector.choose(ts_ms, hands)
        self.ignored = hands[0].user_hand if chosen is None and hands else None
        return chosen

    def close(self) -> None:
        self._landmarker.close()
