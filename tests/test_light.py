import numpy as np
import pytest

from gesture.light import aim, measure


def hand(cx=0.5, cy=0.5, size=0.2):
    """21 landmarks whose palm (wrist and knuckles) covers a square around (cx, cy)."""
    pts = np.full((21, 3), 0.0)
    pts[:, 0], pts[:, 1] = cx, cy
    h = size / 2
    for i, (dx, dy) in zip((0, 5, 9, 13, 17), ((0, h), (-h, -h), (0, -h), (h / 2, -h), (h, 0))):
        pts[i, 0], pts[i, 1] = cx + dx, cy + dy
    return pts


def picture(background, palm=None):
    frame = np.full((480, 640, 3), background, np.uint8)
    if palm is not None:
        frame[180:300, 250:390] = palm          # where hand() puts the palm
    return frame


def test_the_palm_is_measured_not_the_whole_picture():
    reading = measure(picture(200, palm=40), hand())
    assert reading.palm == pytest.approx(40, abs=3)
    assert reading.level == pytest.approx(200, abs=3)


def test_without_a_hand_there_is_no_palm_reading():
    assert measure(picture(90)).palm is None


def test_a_hand_partly_outside_the_picture_does_not_crash():
    reading = measure(picture(90), hand(cx=1.05, cy=-0.05))
    assert reading.palm is None or 0 <= reading.palm <= 255


def test_the_camera_follows_the_palm_when_a_hand_is_seen():
    level, target, _ = aim(measure(picture(150, palm=50), hand()))
    assert level < target                       # the hand is in shadow: brighten, though the room is bright


def test_the_camera_follows_the_whole_picture_without_a_hand():
    level, target, below = aim(measure(picture(30)))
    assert level == pytest.approx(30, abs=3) and level < target and not below


def test_a_dark_hand_in_front_of_a_window_still_counts_most():
    level, target, below = aim(measure(picture(255, palm=40), hand()))
    assert level < target and not below         # judged by the hand, not by the window behind it


@pytest.mark.parametrize("frame, landmarks", [(picture(255, palm=250), hand()), (picture(255), None)])
def test_a_washed_out_picture_may_turn_the_camera_below_normal(frame, landmarks):
    level, target, below = aim(measure(frame, landmarks))
    assert level > target and below


@pytest.mark.parametrize("frame, landmarks", [(picture(130), None), (picture(130, palm=150), hand())])
def test_an_ordinary_bright_picture_may_not(frame, landmarks):
    assert not aim(measure(frame, landmarks))[2]
