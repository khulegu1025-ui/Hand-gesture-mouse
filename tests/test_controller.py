import pytest

from gesture.config import Config
from gesture.controller import GestureController

DT = 1 / 30
SCREEN = (1920, 1200)


class FakeMouse:
    def __init__(self, events):
        self.events = events

    def press(self, button):
        self.events.append(("press", button))

    def release(self, button):
        self.events.append(("release", button))

    def wheel(self, delta):
        self.events.append(("wheel", delta))


class FakeCursor:
    def __init__(self, events, start):
        self.pos = (float(start[0]), float(start[1]))
        self.events = events

    @property
    def position(self):
        return round(self.pos[0]), round(self.pos[1])

    def set_target(self, x, y):
        self.pos = (x, y)

    def jump_to(self, x, y):
        self.pos = (float(x), float(y))
        self.events.append(("jump", round(x), round(y)))


class Runner:
    def __init__(self, cfg=None, start=(960, 600)):
        self.events = []
        self.cursor = FakeCursor(self.events, start)
        cfg = cfg or Config(smooth_min_cutoff=1e9, smooth_beta=0.0)   # filter effectively off
        self.ctrl = GestureController(FakeMouse(self.events), self.cursor, cfg, SCREEN, aspect=640 / 480)
        self.t = 0.0

    def feed(self, label, anchor=(0.5, 0.5), n=1):
        info = None
        for _ in range(n):
            info = self.ctrl.update(self.t, label, anchor)
            self.t += DT
        return info

    def buttons(self):
        return [e for e in self.events if e[0] in ("press", "release")]

    def wheel_total(self):
        return sum(e[1] for e in self.events if e[0] == "wheel")


def test_move_follows_hand_relative_to_where_it_started():
    r = Runner()
    r.feed("move", (0.5, 0.5))
    assert r.cursor.pos == pytest.approx((960, 600), abs=1)
    r.feed("move", (0.6, 0.5))
    assert r.cursor.pos == pytest.approx((1280, 600), abs=2)


def test_horizontal_and_vertical_hand_motion_have_the_same_pixel_scale():
    r = Runner()
    r.feed("move", (0.5, 0.5))
    r.feed("move", (0.6, 0.5))             # 64 px of a 640 px wide frame
    dx = r.cursor.pos[0] - 960
    r2 = Runner()
    r2.feed("move", (0.5, 0.5))
    r2.feed("move", (0.5, 0.5 + 64 / 480))  # 64 px of a 480 px high frame
    dy = r2.cursor.pos[1] - 600
    assert dx == pytest.approx(dy, abs=2)


@pytest.mark.parametrize("label", ["pause", "neutral", None, "bogus"])
def test_pause_neutral_no_hand_and_unknown_never_move_or_click(label):
    r = Runner()
    for i in range(10):
        r.feed(label, (0.5 + 0.02 * i, 0.5) if label else None)
    assert r.cursor.pos == (960, 600)
    assert r.events == []


def test_left_click_fires_once_at_the_position_from_120ms_ago():
    r = Runner()
    for i in range(10):
        r.feed("move", (0.5 + 0.01 * i, 0.5))     # 32 px per frame to the right
    r.feed("left_click", (0.6, 0.5), n=10)          # hold the pinch
    assert r.buttons() == [("press", "left"), ("release", "left")]
    jump = next(e for e in r.events if e[0] == "jump")
    assert jump[1] == pytest.approx(960 + 6 * 32, abs=2)   # frame 6, about 0.12 s before the click
    assert jump[2] == 600


def test_cursor_is_frozen_while_pinching():
    r = Runner()
    r.feed("move", (0.5, 0.5), n=3)
    r.feed("left_click", (0.5, 0.5))
    frozen = r.cursor.pos
    for i in range(8):
        r.feed("left_click", (0.5 + 0.02 * i, 0.5 + 0.02 * i))
    assert r.cursor.pos == frozen


def test_two_pinches_a_moment_apart_are_two_clicks():
    r = Runner()
    r.feed("move", n=3)
    r.feed("left_click", n=3)
    r.feed("move", n=4)
    r.feed("left_click", n=3)
    assert r.buttons() == [("press", "left"), ("release", "left")] * 2


def test_flicker_inside_the_cooldown_is_one_click():
    r = Runner()
    r.feed("move", n=3)
    r.feed("left_click")
    r.feed("move")
    r.feed("left_click")
    assert r.buttons() == [("press", "left"), ("release", "left")]


def test_right_click_fires_once():
    r = Runner()
    r.feed("move", n=3)
    r.feed("right_click", n=8)
    assert r.buttons() == [("press", "right"), ("release", "right")]


def test_drag_presses_follows_the_hand_and_releases_after_three_other_frames():
    r = Runner()
    r.feed("move", n=3)
    r.feed("drag", (0.5, 0.5))
    assert r.buttons() == [("press", "left")]
    start_x = r.cursor.pos[0]
    r.feed("drag", (0.6, 0.5))
    assert r.cursor.pos[0] - start_x == pytest.approx(320, abs=2)
    r.feed("move", (0.6, 0.5), n=2)
    assert r.buttons() == [("press", "left")]            # still held: two odd frames
    r.feed("move", (0.6, 0.5))
    assert r.buttons() == [("press", "left"), ("release", "left")]


def test_drag_survives_a_flicker_of_another_label():
    r = Runner()
    r.feed("drag")
    for _ in range(4):
        r.feed("neutral")
        r.feed("drag")
    assert r.buttons() == [("press", "left")]


def test_losing_the_hand_releases_a_drag_only_after_the_timeout():
    r = Runner()
    r.feed("drag")
    r.feed(None, None, n=6)                               # 0.2 s
    assert r.buttons() == [("press", "left")]
    r.feed(None, None, n=9)                               # 0.5 s in total
    assert r.buttons() == [("press", "left"), ("release", "left")]


def test_release_all_releases_held_buttons_once():
    r = Runner()
    r.feed("drag")
    r.ctrl.release_all()
    r.ctrl.release_all()
    assert r.buttons() == [("press", "left"), ("release", "left")]


def test_disabling_releases_and_stops_everything():
    r = Runner()
    r.feed("drag")
    r.ctrl.enabled = False
    r.feed("move", (0.9, 0.9), n=3)
    r.feed("left_click", n=3)
    assert r.buttons() == [("press", "left"), ("release", "left")]
    assert r.cursor.pos == (960, 600)


def test_scroll_up_when_hand_rises_down_when_it_falls():
    up = Runner()
    up.feed("scroll", (0.5, 0.5))
    up.feed("scroll", (0.5, 0.4), n=30)
    assert 900 < up.wheel_total() < 1200
    down = Runner()
    down.feed("scroll", (0.5, 0.5))
    down.feed("scroll", (0.5, 0.6), n=30)
    assert -1200 < down.wheel_total() < -900


def test_scroll_ignores_small_movements_and_does_not_move_the_cursor():
    r = Runner()
    r.feed("scroll", (0.5, 0.5))
    r.feed("scroll", (0.5, 0.52), n=30)
    assert r.wheel_total() == 0
    assert r.cursor.pos == (960, 600)


def test_scroll_direction_can_be_inverted():
    r = Runner(Config(smooth_min_cutoff=1e9, smooth_beta=0.0, scroll_invert=True))
    r.feed("scroll", (0.5, 0.5))
    r.feed("scroll", (0.5, 0.4), n=30)
    assert r.wheel_total() < -900


def test_cursor_stays_inside_the_screen_and_does_not_wind_up():
    r = Runner()
    r.feed("move", (0.5, 0.5))
    r.feed("move", (1.4, 0.5))                            # far beyond the right edge
    assert r.cursor.pos[0] == pytest.approx(SCREEN[0] - 1, abs=0.01)
    r.feed("move", (1.35, 0.5))                           # hand comes back a little
    assert r.cursor.pos[0] == pytest.approx(SCREEN[0] - 1 - 0.05 / 0.6 * 1920, abs=2)
    r.feed("move", (-3.0, 0.5))
    assert r.cursor.pos[0] == pytest.approx(0, abs=0.01)


def test_returning_to_move_after_pause_does_not_jump_the_cursor():
    r = Runner()
    r.feed("move", (0.5, 0.5), n=3)
    r.feed("pause", (0.9, 0.2), n=3)                      # hand repositioned while paused
    r.feed("move", (0.9, 0.2))
    assert r.cursor.pos == pytest.approx((960, 600), abs=1)
    r.feed("move", (0.95, 0.2))
    assert r.cursor.pos[0] == pytest.approx(960 + 0.05 / 0.6 * 1920, abs=2)


def test_moving_over_to_a_different_hand_does_not_jump_the_cursor_or_keep_a_button():
    r = Runner()
    r.feed("move", (0.3, 0.5), n=3)
    r.ctrl.new_hand()
    r.feed("move", (0.8, 0.5))
    assert r.cursor.pos == pytest.approx((960, 600), abs=1)
    r.feed("drag", (0.8, 0.5))
    r.ctrl.new_hand()
    assert r.buttons() == [("press", "left"), ("release", "left")]


def test_info_reports_state_and_held_buttons():
    r = Runner()
    info = r.feed("drag")
    assert info["state"] == "drag" and info["held"] == ["left"]
    assert r.feed(None, None)["state"] == "drag"           # still within the lost-hand grace period
