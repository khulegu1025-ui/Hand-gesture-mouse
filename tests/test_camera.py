import time

import cv2
import numpy as np
import pytest

from gesture import camera as camera_module
from gesture.camera import Camera


PALM_LANDMARKS = np.full((21, 3), 0.5)
PALM_LANDMARKS[[0, 5, 9, 13, 17], :2] = [[0.5, 0.65], [0.35, 0.35], [0.5, 0.35], [0.6, 0.35], [0.65, 0.5]]


class FakeWebcam:
    """A webcam that remembers its exposure setting, as Windows webcams do between programs.

    It starts locked at -5 (left that way by some earlier program): in manual mode the picture of a dim
    room is nearly black. Its brightness setting adds to the picture before it is cut off at 0 and 255.
    """

    scene = 90          # light reaching the sensor
    palm = None         # light from the middle of the picture, where the hand is

    def __init__(self, *args):
        self.auto = False
        self.props = {cv2.CAP_PROP_EXPOSURE: -5.0, cv2.CAP_PROP_BRIGHTNESS: 120.0}
        FakeWebcam.last = self

    def isOpened(self):
        return True

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_AUTO_EXPOSURE:
            self.auto = round(value) == 1
            return True
        if prop == cv2.CAP_PROP_EXPOSURE:
            self.auto = False                       # choosing a value locks the exposure
        self.props[prop] = float(value)
        return True

    def get(self, prop):
        return self.props.get(prop, 0.0)

    def read(self):
        time.sleep(0.002)
        lift = self.props[cv2.CAP_PROP_BRIGHTNESS] - 120
        level = (self.scene if self.auto else 2) + lift
        frame = np.full((48, 64, 3), np.clip(level, 0, 255), np.uint8)
        if self.palm is not None:
            frame[14:34, 20:44] = np.clip(self.palm + lift, 0, 255)
        return True, frame

    def release(self):
        pass


@pytest.fixture
def webcam(monkeypatch):
    monkeypatch.setattr(camera_module.cv2, "VideoCapture", FakeWebcam)
    monkeypatch.setattr(FakeWebcam, "scene", 90)
    monkeypatch.setattr(FakeWebcam, "palm", None)
    opened = []

    def open_camera(**kwargs):
        opened.append(Camera(**kwargs))
        return opened[-1], FakeWebcam.last

    yield open_camera
    for cam in opened:
        cam.close()


def wait_until(condition, seconds=3.0):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def test_glare_turns_the_webcam_down(webcam):
    FakeWebcam.scene = 300                      # far more light than the sensor can hold
    _, device = webcam()
    assert wait_until(lambda: device.props[cv2.CAP_PROP_BRIGHTNESS] < 100)


def test_a_shadowed_hand_turns_the_webcam_up_in_a_bright_room(webcam):
    FakeWebcam.scene, FakeWebcam.palm = 140, 40
    cam, device = webcam()
    last = 0
    for _ in range(150):
        last, _, _ = cam.read(last, timeout=1.0)
        cam.hand_seen(PALM_LANDMARKS)
        if device.props[cv2.CAP_PROP_BRIGHTNESS] > 150:
            break
    assert device.props[cv2.CAP_PROP_BRIGHTNESS] > 150


def next_frames(cam, count=3):
    last = cam.read(0, timeout=1.0)[0]
    for _ in range(count):
        last = cam.read(last, timeout=1.0)[0]


def test_a_hand_missed_for_a_moment_is_still_measured(webcam):
    cam, _ = webcam()
    cam.hand_seen(PALM_LANDMARKS)
    cam.hand_seen(None)                         # one picture without a hand: motion blur, say
    next_frames(cam)
    assert cam.palm is not None
    time.sleep(0.6)
    next_frames(cam)
    assert cam.palm is None                     # really gone: back to judging the whole picture


def test_the_webcam_gets_its_normal_brightness_back_on_close(webcam):
    FakeWebcam.scene = 300
    cam, device = webcam()
    wait_until(lambda: device.props[cv2.CAP_PROP_BRIGHTNESS] < 100)
    cam.close()
    assert device.props[cv2.CAP_PROP_BRIGHTNESS] == 120


def test_a_webcam_left_locked_is_switched_back_to_automatic(webcam):
    cam, device = webcam()
    assert device.auto
    _, frame, _ = cam.read(0, timeout=2.0)
    assert np.median(frame) > 60


def test_it_is_unlocked_even_with_brightening_turned_off(webcam):
    _, device = webcam(auto_brighten=False)
    assert device.auto


def test_the_lock_setting_is_applied_when_asked_for(webcam):
    _, device = webcam(exposure=-6)
    assert not device.auto
    assert device.props[cv2.CAP_PROP_EXPOSURE] == -6


def test_our_own_lock_is_undone_when_the_camera_closes(webcam):
    cam, device = webcam(exposure=-6)
    cam.close()
    assert device.auto
