import cv2
import numpy as np

from gesture.config import ICON_DIR
from gesture.gestures import GESTURE_INFO, GESTURES
from gesture.ui import blit_icon, load_icon


def test_every_gesture_has_a_plain_language_card():
    for g in GESTURES:
        info = GESTURE_INFO[g]
        assert {"title", "short", "emoji", "how", "mouse", "tip"} <= set(info)
        assert len(info["how"]) > 40


def test_every_gesture_has_a_picture_with_transparent_background():
    for g in GESTURES:
        img = cv2.imread(str(ICON_DIR / f"{g}.png"), cv2.IMREAD_UNCHANGED)
        assert img is not None, f"missing picture for {g}"
        assert img.ndim == 3 and img.shape[2] == 4
        alpha = img[:, :, 3]
        assert (alpha == 0).mean() > 0.1 and (alpha == 255).mean() > 0.1


def test_icons_are_all_different():
    imgs = [load_icon(g, 64) for g in GESTURES]
    for i in range(len(imgs)):
        for j in range(i + 1, len(imgs)):
            assert not np.array_equal(imgs[i], imgs[j])


def test_load_icon_resizes():
    assert load_icon("move", 96).shape[:2] == (96, 96)


def test_blit_changes_only_the_target_area():
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    before = frame.copy()
    blit_icon(frame, load_icon("drag", 64), 200, 20)
    assert not np.array_equal(frame[20:84, 200:264], before[20:84, 200:264])
    outside = frame.copy()
    outside[20:84, 200:264] = 0
    assert not outside.any()


def test_blit_near_the_edge_does_not_crash():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    blit_icon(frame, load_icon("pause", 64), 80, 80)       # sticks out past the corner
    blit_icon(frame, load_icon("pause", 64), -30, -30)
