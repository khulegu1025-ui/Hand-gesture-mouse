"""Webcam capture on its own thread that keeps only the newest frame.

Old frames are dropped instead of queued, so the cursor never lags behind the hand.
"""
from __future__ import annotations

import atexit
import threading
import time

import cv2

from .enhance import AutoBrightness, HardwareBrightness
from .light import aim, measure

HAND_MEMORY = 0.5


class CameraError(RuntimeError):
    pass


def _accepts(cap, value: float) -> bool:
    return bool(cap.set(cv2.CAP_PROP_BRIGHTNESS, value)) and abs(cap.get(cv2.CAP_PROP_BRIGHTNESS) - value) < 1.5


def _make_hardware_brightness(cap) -> HardwareBrightness | None:
    base = cap.get(cv2.CAP_PROP_BRIGHTNESS)
    if base is None or base != base or not cap.set(cv2.CAP_PROP_BRIGHTNESS, base):
        return None
    top = next((v for v in (255, 127, 100, 64) if v > base and _accepts(cap, v)), base)
    bottom = next((v for v in (base - 100, base - 64, base - 40, base - 20) if _accepts(cap, v)), base)
    cap.set(cv2.CAP_PROP_BRIGHTNESS, base)
    if top <= base and bottom >= base:
        return None
    return HardwareBrightness(int(base), int(top), minimum=int(bottom))


def _set_exposure(cap, exposure: float) -> None:
    """0 = automatic, negative = locked at that value. Always set it: a webcam remembers a locked exposure after the program closes."""
    if exposure:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
    else:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)


class Camera:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480, fps: int = 60,
                 mirror: bool = True, exposure: float = 0.0, auto_brighten: bool = True):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # DirectShow starts fastest on Windows
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            raise CameraError(
                f"Could not open camera {index}. Close other apps that use the webcam "
                "(Zoom, Teams, browser tabs) or try another number with --camera 1.")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # MJPG gives a higher fps
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        _set_exposure(cap, exposure)
        self._locked = bool(exposure)
        self._cap = cap
        self._mirror = mirror
        self._closed = False
        self.enhancer = AutoBrightness()
        self.enhancer.enabled = auto_brighten
        self._hw = _make_hardware_brightness(cap) if auto_brighten else None
        atexit.register(self.close)  # put the brightness back even after a crash
        self._cond = threading.Condition()
        self._frame = None
        self._id = 0
        self._t = 0.0
        self._stop = False
        self._fps = 0.0
        self._error = False
        self._hand = None
        self.white = 0.0
        self.palm: float | None = None
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or width
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    @property
    def brightness(self) -> float:
        level = self.enhancer.brightness
        return self._hw.scene_level(level) if self._hw is not None else level

    def hand_seen(self, landmarks) -> None:
        if landmarks is not None:
            self._hand = (landmarks, time.perf_counter())

    @property
    def hardware_lift(self) -> int:
        return 0 if self._hw is None else self._hw.current - self._hw.base

    @property
    def fps(self) -> float:
        return self._fps

    def _run(self) -> None:
        last = None
        failures = 0
        while not self._stop:
            ok, frame = self._cap.read()
            now = time.perf_counter()
            if not ok:
                failures += 1
                if failures > 50:
                    self._error = True
                    with self._cond:
                        self._cond.notify_all()
                    return
                time.sleep(0.01)
                continue
            failures = 0
            if self._mirror:
                frame = cv2.flip(frame, 1)
            hand = self._hand
            recent = hand is not None and now - hand[1] <= HAND_MEMORY
            reading = measure(frame, hand[0] if recent else None)
            self.white, self.palm = reading.white, reading.palm
            frame = self.enhancer(frame, self.hardware_lift)
            if self._hw is not None:
                new_setting = self._hw.update(*aim(reading))
                if new_setting is not None:
                    self._cap.set(cv2.CAP_PROP_BRIGHTNESS, new_setting)
            if last is not None and now > last:
                inst = 1.0 / (now - last)
                self._fps = inst if self._fps == 0.0 else 0.9 * self._fps + 0.1 * inst
            last = now
            with self._cond:
                self._frame, self._t = frame, now
                self._id += 1
                self._cond.notify_all()

    def read(self, last_id: int = 0, timeout: float = 0.5):
        """Wait for a frame newer than last_id. Returns (id, frame, capture_time) or None."""
        deadline = time.perf_counter() + timeout
        with self._cond:
            while self._id <= last_id and not self._error:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
            if self._error:
                raise CameraError("The camera stopped sending pictures (was it unplugged or taken by another app?).")
            return self._id, self._frame, self._t

    def open_driver_settings(self) -> None:
        self._cap.set(cv2.CAP_PROP_SETTINGS, 1)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop = True
        self._thread.join(timeout=1.0)
        if self._hw is not None:
            self._cap.set(cv2.CAP_PROP_BRIGHTNESS, self._hw.base)
        if self._locked:
            _set_exposure(self._cap, 0)  # never leave the exposure locked
        self._cap.release()
