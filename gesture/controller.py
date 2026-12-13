"""Turns a stream of (gesture label, hand position) into mouse actions.

Behaviour (see docs/design.md):
  move         cursor follows the hand, mouse-style: relative to where the hand was when the
               gesture started, so lifting the "mouse" (pause) and putting it down never jumps.
  left_click   one click when the pinch starts (not repeated while held); two pinches in
               a row become a double click. The click lands where the cursor was ~120 ms
               *before* the pinch was recognised, because the hand drifts while pinching.
  right_click  same, with the right button.
  drag         left button held while the fist is held; a short flicker of another label
               does not drop it.
  scroll       hand above where the gesture started scrolls up, below scrolls down; the
               further you go, the faster.
  pause, neutral, no hand: nothing happens.
"""
from __future__ import annotations

from collections import deque

from .config import Config
from .filters import OneEuro2D
from .gestures import GESTURES

SCROLL_GAIN = 15000.0        # wheel units per second per unit of hand offset beyond the dead zone
SCROLL_EMIT_MIN = 30         # send wheel events in steps of at least a quarter notch (120 = 1 notch)
HISTORY_SECONDS = 1.0
LOOKBACK_MAX_AGE = 0.25      # ignore history older than this when picking the click position


class GestureController:
    def __init__(self, mouse, cursor, cfg: Config, screen: tuple[int, int], aspect: float = 4 / 3):
        self.mouse = mouse
        self.cursor = cursor
        self.cfg = cfg
        self.screen = screen
        self.aspect = aspect
        self._enabled = True
        self._state = "none"
        self._held: set[str] = set()
        self._filter = OneEuro2D(cfg.smooth_min_cutoff, cfg.smooth_beta)
        self._history: deque[tuple[float, float, float]] = deque()
        self._last_click: dict[str, float] = {}
        self._drag_off = 0
        self._lost_since: float | None = None
        self._origin_cursor = (0.0, 0.0)
        self._origin_anchor = (0.0, 0.0)
        self._scroll_y0 = 0.0
        self._scroll_acc = 0.0
        self._last_t: float | None = None

    # ---- public -------------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._enabled = bool(value)
        if not self._enabled:
            self.release_all()
            self._state = "none"

    def release_all(self) -> None:
        for button in sorted(self._held):
            self.mouse.release(button)
        self._held.clear()

    def new_hand(self) -> None:
        """The tracker moved to a different hand: let go of buttons and take a fresh reference point."""
        self.release_all()
        self._state = "none"

    def update(self, t: float, label: str | None, anchor: tuple[float, float] | None) -> dict:
        """One camera frame. label: smoothed gesture or None (no hand); anchor: (x, y) in 0..1."""
        if not self._enabled:
            return self._info()
        dt = 0.0 if self._last_t is None else min(max(t - self._last_t, 0.0), 0.1)
        self._last_t = t

        if label is None or anchor is None:
            eff = "none"
            if self._lost_since is None:
                self._lost_since = t
        else:
            eff = label if label in GESTURES else "neutral"
            self._lost_since = None

        if self._state == "drag":
            eff = self._drag_hysteresis(eff, t)

        if eff != self._state:
            self._leave(self._state)
            self._enter(eff, t, anchor)
            self._state = eff

        if anchor is not None:
            if eff in ("move", "drag"):
                self._follow(t, anchor)
            elif eff == "scroll":
                self._scroll(dt, anchor)
        return self._info()

    # ---- state changes ------------------------------------------------------------
    def _drag_hysteresis(self, eff: str, t: float) -> str:
        if eff == "drag":
            self._drag_off = 0
            return "drag"
        if eff == "none":
            lost_for = t - (self._lost_since if self._lost_since is not None else t)
            return "drag" if lost_for * 1000.0 < self.cfg.hand_lost_timeout_ms else "none"
        self._drag_off += 1
        return "drag" if self._drag_off < self.cfg.drag_release_frames else eff

    def _leave(self, state: str) -> None:
        if state == "drag" and "left" in self._held:
            self.mouse.release("left")
            self._held.discard("left")

    def _enter(self, state: str, t: float, anchor) -> None:
        if state == "move" and anchor is not None:
            self._engage(anchor, self.cursor.position)
        elif state == "drag" and anchor is not None:
            pos = self._position_at(t - self.cfg.click_lookback_ms / 1000.0)
            self.cursor.jump_to(*pos)
            self.mouse.press("left")
            self._held.add("left")
            self._engage(anchor, pos)
        elif state in ("left_click", "right_click"):
            self._click("left" if state == "left_click" else "right", t)
        elif state == "scroll" and anchor is not None:
            self._scroll_y0 = anchor[1]
            self._scroll_acc = 0.0

    def _engage(self, anchor, cursor_pos) -> None:
        self._origin_cursor = (float(cursor_pos[0]), float(cursor_pos[1]))
        self._origin_anchor = self._to_units(anchor)
        self._filter.set_params(self.cfg.smooth_min_cutoff, self.cfg.smooth_beta)
        self._filter.reset()
        self._drag_off = 0

    # ---- actions ------------------------------------------------------------------
    def _to_units(self, anchor) -> tuple[float, float]:
        """Hand position in units of frame width, so a move of N pixels counts the same either way."""
        return anchor[0], anchor[1] / self.aspect

    def _follow(self, t: float, anchor) -> None:
        sw, sh = self.screen
        ax, ay = self._to_units(anchor)
        gain = sw / max(self.cfg.active_area, 0.05) * self.cfg.sensitivity
        tx = self._origin_cursor[0] + (ax - self._origin_anchor[0]) * gain
        ty = self._origin_cursor[1] + (ay - self._origin_anchor[1]) * gain
        cx = min(max(tx, 0.0), sw - 1.0)
        cy = min(max(ty, 0.0), sh - 1.0)
        # Like a mouse pushed against the screen edge: position beyond it is not "stored".
        self._origin_cursor = (self._origin_cursor[0] + cx - tx, self._origin_cursor[1] + cy - ty)
        fx, fy = self._filter((cx, cy), t)
        self.cursor.set_target(fx, fy)
        self._history.append((t, fx, fy))
        while self._history and t - self._history[0][0] > HISTORY_SECONDS:
            self._history.popleft()

    def _position_at(self, t_query: float) -> tuple[float, float]:
        for ts, x, y in reversed(self._history):
            if ts <= t_query:
                if t_query - ts <= LOOKBACK_MAX_AGE:
                    return x, y
                break
        px, py = self.cursor.position
        return float(px), float(py)

    def _click(self, button: str, t: float) -> None:
        if (t - self._last_click.get(button, -1e9)) * 1000.0 < self.cfg.click_cooldown_ms:
            return
        self._last_click[button] = t
        pos = self._position_at(t - self.cfg.click_lookback_ms / 1000.0)
        self.cursor.jump_to(*pos)
        self.mouse.press(button)
        self.mouse.release(button)

    def _scroll(self, dt: float, anchor) -> None:
        dy = self._scroll_y0 - anchor[1]                  # hand up = image y smaller = positive
        magnitude = abs(dy) - self.cfg.scroll_deadzone
        if magnitude <= 0 or dt <= 0:
            return
        direction = 1.0 if dy > 0 else -1.0
        if self.cfg.scroll_invert:
            direction = -direction
        self._scroll_acc += direction * magnitude * SCROLL_GAIN * self.cfg.scroll_speed * dt
        if abs(self._scroll_acc) >= SCROLL_EMIT_MIN:
            step = int(self._scroll_acc)
            self._scroll_acc -= step
            self.mouse.wheel(step)

    def _info(self) -> dict:
        return {"state": self._state, "cursor": self.cursor.position, "held": sorted(self._held)}
