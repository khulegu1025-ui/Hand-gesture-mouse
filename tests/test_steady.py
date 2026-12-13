"""A few missed frames must not count as 'the hand is gone'."""
import numpy as np
import pytest

from gesture.classifier import TemporalSmoother
from gesture.gestures import GESTURES
from gesture.steady import SteadyGesture
from tests.test_controller import DT, Runner


def proba(name):
    p = np.zeros(len(GESTURES))
    p[GESTURES.index(name)] = 1.0
    return p


class Pipeline:
    """The real smoother, the gap bridge and the real controller, fed one frame at a time."""

    def __init__(self, grace_ms=180.0):
        self.r = Runner()
        self.steady = SteadyGesture(TemporalSmoother(GESTURES, 3, 0.6), grace_ms)

    def feed(self, name, anchor=(0.5, 0.5), n=1):
        out = None
        for _ in range(n):
            p = None if name is None else proba(name)
            label, conf, where = self.steady.update(self.r.t, p, None if name is None else anchor)
            self.r.ctrl.update(self.r.t, label, where)
            self.r.t += DT
            out = (label, conf, where)
        return out


def test_one_missed_frame_while_holding_a_click_sign_does_not_click_again():
    p = Pipeline()
    p.feed("move", n=5)
    p.feed("left_click", n=10)          # held well past the click cooldown
    p.feed(None)
    p.feed("left_click", n=10)
    assert p.r.buttons() == [("press", "left"), ("release", "left")]


def test_cursor_keeps_its_reference_point_through_a_short_gap():
    p = Pipeline()
    p.feed("move", (0.50, 0.5), n=3)
    p.feed(None, n=3)                   # 0.1 s without the hand while it travels
    p.feed("move", (0.60, 0.5))
    assert p.r.cursor.pos[0] == pytest.approx(960 + 0.10 / 0.6 * 1920, abs=3)


def test_during_a_gap_the_last_sighting_is_repeated():
    p = Pipeline()
    p.feed("pause", (0.3, 0.4), n=3)
    label, conf, where = p.feed(None)
    assert (label, where) == ("pause", (0.3, 0.4))
    assert conf == pytest.approx(1.0)


def test_after_the_grace_time_the_hand_is_gone():
    p = Pipeline(grace_ms=180)
    p.feed("move", n=3)
    label, conf, where = p.feed(None, n=8)      # 0.27 s
    assert (label, conf, where) == (None, 0.0, None)


def test_a_gap_longer_than_the_grace_time_starts_fresh():
    p = Pipeline()
    p.feed("move", (0.5, 0.5), n=3)
    p.feed(None, n=10)
    p.feed("move", (0.8, 0.5))                  # hand shows up elsewhere: the cursor must not jump
    assert p.r.cursor.pos == pytest.approx((960, 600), abs=1)


def test_nothing_is_repeated_before_the_hand_was_ever_seen():
    p = Pipeline()
    assert p.feed(None) == (None, 0.0, None)


def test_reset_forgets_the_last_sighting():
    p = Pipeline()
    p.feed("move", n=3)
    p.steady.reset()
    assert p.feed(None) == (None, 0.0, None)
