"""Windows mouse output.

`Mouse` talks to Windows directly through ctypes (SendInput / SetCursorPos). PyAutoGUI is not
used because it inserts a built-in 0.1 s pause after every call, which would cap the cursor
at ~10 updates per second.

`CursorDriver` runs a small thread at 125 Hz that glides the real cursor toward the latest
target. The camera only delivers ~30 positions per second; without this stage the cursor
would visibly step between them.
"""
from __future__ import annotations

import ctypes
import math
import threading
import time

ULONG_PTR = ctypes.c_size_t

MOUSEEVENTF_WHEEL = 0x0800
BUTTON_FLAGS = {          # (down, up)
    "left": (0x0002, 0x0004),
    "right": (0x0008, 0x0010),
    "middle": (0x0020, 0x0040),
}
VK_F8, VK_F9 = 0x77, 0x78


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_long), ("dy", ctypes.c_long), ("mouseData", ctypes.c_ulong),
                ("dwFlags", ctypes.c_ulong), ("time", ctypes.c_ulong), ("dwExtraInfo", ULONG_PTR)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", ctypes.c_ushort), ("wScan", ctypes.c_ushort), ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong), ("dwExtraInfo", ULONG_PTR)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", ctypes.c_ulong), ("wParamL", ctypes.c_ushort), ("wParamH", ctypes.c_ushort)]


class _InputUnion(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", ctypes.c_ulong), ("u", _InputUnion)]


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def make_mouse_input(flags: int, data: int = 0) -> INPUT:
    inp = INPUT()
    inp.type = 0                       # INPUT_MOUSE
    inp.mi.dwFlags = flags
    inp.mi.mouseData = data & 0xFFFFFFFF
    return inp


class Mouse:
    """Real Windows mouse. Coordinates are physical pixels of the primary screen."""

    def __init__(self):
        self._u = ctypes.WinDLL("user32", use_last_error=True)
        self._u.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
        self._u.GetCursorPos.argtypes = [ctypes.POINTER(_POINT)]
        self._u.SendInput.argtypes = [ctypes.c_uint, ctypes.POINTER(INPUT), ctypes.c_int]
        self._u.GetAsyncKeyState.argtypes = [ctypes.c_int]
        self._u.GetAsyncKeyState.restype = ctypes.c_short
        self._make_dpi_aware()

    def _make_dpi_aware(self) -> None:
        try:
            self._u.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))   # per-monitor v2
        except (AttributeError, OSError):
            try:
                self._u.SetProcessDPIAware()
            except (AttributeError, OSError):
                pass

    def screen_size(self) -> tuple[int, int]:
        return self._u.GetSystemMetrics(0), self._u.GetSystemMetrics(1)

    def position(self) -> tuple[int, int]:
        p = _POINT()
        self._u.GetCursorPos(ctypes.byref(p))
        return p.x, p.y

    def set_position(self, x: int, y: int) -> None:
        self._u.SetCursorPos(int(x), int(y))

    def _send(self, flags: int, data: int = 0) -> None:
        inp = make_mouse_input(flags, data)
        self._u.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))

    def press(self, button: str) -> None:
        self._send(BUTTON_FLAGS[button][0])

    def release(self, button: str) -> None:
        self._send(BUTTON_FLAGS[button][1])

    def wheel(self, delta: int) -> None:
        """delta in wheel units; 120 = one notch; positive scrolls up."""
        self._send(MOUSEEVENTF_WHEEL, int(delta))

    def key_down(self, vk: int) -> bool:
        """True while a key is held, even when another window has focus (used for F8/F9)."""
        return bool(self._u.GetAsyncKeyState(vk) & 0x8000)


def _round(v: float) -> int:
    return int(math.floor(v + 0.5))


class CursorDriver:
    """Moves the real cursor toward a target. threaded=False moves instantly (used in tests)."""

    def __init__(self, mouse, threaded: bool = True, rate_hz: float = 125.0, tau: float = 0.015):
        self._mouse = mouse
        self._threaded = threaded
        self._period = 1.0 / rate_hz
        self.tau = tau
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        x, y = mouse.position()
        self._pos = (float(x), float(y))
        self._target = self._pos
        self._applied = (x, y)

    @property
    def position(self) -> tuple[int, int]:
        with self._lock:
            return _round(self._pos[0]), _round(self._pos[1])

    def start(self) -> None:
        x, y = self._mouse.position()
        with self._lock:
            self._pos = self._target = (float(x), float(y))
            self._applied = (x, y)
        if self._threaded and self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="cursor-driver", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=1.0)
            self._thread = None

    def set_target(self, x: float, y: float) -> None:
        if self._thread is None:
            self.jump_to(x, y)
        else:
            with self._lock:
                self._target = (x, y)

    def jump_to(self, x: float, y: float) -> None:
        """Put the cursor exactly here right now (used right before a click)."""
        with self._lock:
            self._pos = self._target = (float(x), float(y))
            ix, iy = _round(x), _round(y)
            if (ix, iy) != self._applied:
                self._applied = (ix, iy)
                self._mouse.set_position(ix, iy)

    def _run(self) -> None:
        last = time.perf_counter()
        while not self._stop.wait(self._period):
            now = time.perf_counter()
            dt, last = now - last, now
            with self._lock:
                a = 1.0 - math.exp(-dt / self.tau) if self.tau > 0 else 1.0
                px = self._pos[0] + (self._target[0] - self._pos[0]) * a
                py = self._pos[1] + (self._target[1] - self._pos[1]) * a
                self._pos = (px, py)
                ix, iy = _round(px), _round(py)
                if (ix, iy) != self._applied:
                    self._applied = (ix, iy)
                    self._mouse.set_position(ix, iy)
