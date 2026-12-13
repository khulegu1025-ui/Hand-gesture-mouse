import numpy as np
import pytest

from gesture.config import HAND_MODEL_PATH
from gesture.hand_tracker import HandResult, HandTracker

needs_model = pytest.mark.skipif(not HAND_MODEL_PATH.exists(), reason="run download_model.py first")


def test_missing_model_file_has_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_model.py"):
        HandTracker(tmp_path / "nope.task")


@needs_model
@pytest.mark.parametrize("image_mode", [False, True])
def test_blank_picture_has_no_hand(image_mode):
    tracker = HandTracker(HAND_MODEL_PATH, "Any", image_mode=image_mode)
    try:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        assert tracker.process(blank, 1000) is None
        assert tracker.process(blank, 1033) is None
    finally:
        tracker.close()


@needs_model
def test_detection_confidence_can_be_lowered():
    tracker = HandTracker(HAND_MODEL_PATH, "Any", min_confidence=0.3)
    try:
        assert tracker.process(np.zeros((480, 640, 3), dtype=np.uint8), 1) is None
    finally:
        tracker.close()


@needs_model
def test_image_mode_accepts_unrelated_pictures_in_any_order():
    tracker = HandTracker(HAND_MODEL_PATH, "Any", image_mode=True)
    try:
        img = np.full((240, 320, 3), 127, dtype=np.uint8)
        assert tracker.process(img, 5000) is None
        assert tracker.process(img, 10) is None          # time going backwards is fine for photos
    finally:
        tracker.close()


def test_anchor_is_the_middle_of_the_index_and_middle_knuckles():
    lm = np.zeros((21, 3))
    lm[5] = [0.2, 0.4, 0]
    lm[9] = [0.4, 0.6, 0]
    assert HandResult(lm, "Right", 0.9).anchor == pytest.approx((0.3, 0.5))
