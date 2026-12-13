import ctypes
import sys
import time

import pytest

from gesture.mouse import BUTTON_FLAGS, INPUT, CursorDriver, Mouse, make_mouse_input


class FakeMouse:
    def __init__(self, start=(0, 0)):
        self.pos = start
        self.calls = 0

    def position(self):
        return self.pos

    def set_position(self, x, y):
        self.pos = (x, y)
        self.calls += 1


def test_non_threaded_driver_moves_immediately():
    m = FakeMouse()
    d = CursorDriver(m, threaded=False)
    d.set_target(120.4, 80.6)
    assert m.pos == (120, 81)
    assert d.position == (120, 81)


def test_jump_to_is_immediate_even_when_threaded():
    m = FakeMouse((10, 10))
    d = CursorDriver(m, threaded=True)
    d.start()
    try:
        d.jump_to(700, 400)
        assert m.pos == (700, 400)
    finally:
        d.stop()


def test_threaded_driver_glides_to_target_within_300ms():
    m = FakeMouse((0, 0))
    d = CursorDriver(m, threaded=True, rate_hz=125, tau=0.015)
    d.start()
    try:
        d.set_target(500, 300)
        deadline = time.perf_counter() + 0.3
        while time.perf_counter() < deadline and abs(m.pos[0] - 500) > 1:
            time.sleep(0.005)
        assert abs(m.pos[0] - 500) <= 1 and abs(m.pos[1] - 300) <= 1
    finally:
        d.stop()


def test_threaded_driver_is_quiet_when_nothing_moves():
    m = FakeMouse((50, 50))
    d = CursorDriver(m, threaded=True)
    d.start()
    try:
        time.sleep(0.1)
        before = m.calls
        time.sleep(0.15)
        assert m.calls == before
    finally:
        d.stop()


def test_stop_ends_the_thread():
    d = CursorDriver(FakeMouse(), threaded=True)
    d.start()
    d.stop()
    assert d._thread is None


def test_input_struct_has_the_size_windows_expects():
    assert ctypes.sizeof(INPUT) == (40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)


def test_wheel_input_encodes_negative_delta():
    inp = make_mouse_input(0x0800, -120)
    assert inp.type == 0
    assert inp.mi.mouseData == (-120 & 0xFFFFFFFF)
    assert inp.mi.dwFlags == 0x0800


def test_button_flags():
    assert BUTTON_FLAGS["left"] == (0x0002, 0x0004)
    assert BUTTON_FLAGS["right"] == (0x0008, 0x0010)
    assert BUTTON_FLAGS["middle"] == (0x0020, 0x0040)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_real_cursor_position_round_trip_and_restore():
    mouse = Mouse()
    w, h = mouse.screen_size()
    assert w > 0 and h > 0
    start = mouse.position()
    try:
        mouse.set_position(w // 2, h // 2)
        assert mouse.position() == (w // 2, h // 2)
    finally:
        mouse.set_position(*start)
