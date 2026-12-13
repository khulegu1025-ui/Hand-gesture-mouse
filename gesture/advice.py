"""Plain-language advice about light, speed and hand position."""
from __future__ import annotations

from .light import GLARE_WHITE

DARK = 45            # camera's own picture level below this = too dark for tracking
A_BIT_DARK = 75
LOW_FPS = 24.0
HAND_RATE_OK = 0.85
SHADOW_PALM = 60     # palm darker than this, with bright areas in view = light behind you
BRIGHT_AREA = 0.05


def lighting_hint(brightness: float, white: float = 0.0, palm: float | None = None) -> str | None:
    """One short line for the camera window, or None when the light is fine.

    brightness: how bright the room looks; white: share of pure white in the picture; palm: how bright
    your palm is, when a hand is seen.
    """
    if white > GLARE_WHITE:
        return "TOO BRIGHT: turn away from the light"
    if brightness < DARK:
        return "TOO DARK: put a lamp in front of you"
    if palm is not None and palm < SHADOW_PALM and white > BRIGHT_AREA:
        return "LIGHT BEHIND YOU: your hand is in shadow"
    if brightness < A_BIT_DARK:
        return "A bit dark: more light helps tracking"
    return None


def wrong_hand_hint(ignored: str | None, mouse_hand: str) -> str | None:
    """Explain why a visible hand does nothing: it is not the mouse hand."""
    if ignored is None or mouse_hand not in ("Right", "Left") or ignored == mouse_hand:
        return None
    return f"{ignored.upper()} hand ignored - your mouse hand is the {mouse_hand.upper()}"


def camera_verdict(brightness: float, fps: float, hand_rate: float,
                   white: float = 0.0) -> tuple[str, list[str]]:
    """Returns (status, tips). status is GOOD, TOO BRIGHT, TOO DARK, LOW FPS or HAND LOST OFTEN."""
    tips: list[str] = []
    status = "GOOD"
    if white > GLARE_WHITE:
        status = "TOO BRIGHT"
        tips += [
            "Close the curtain or turn so the window or lamp is not behind you or shining into the camera.",
        ]
    if brightness < A_BIT_DARK:
        status = "TOO DARK" if brightness < DARK else "A BIT DARK"
        tips += [
            "Put a lamp (or a bright phone flashlight) IN FRONT of you, pointing at your hand and face, "
            "not behind you.",
            "A white full-screen page on your monitor also lights your hand.",
            "Do not sit with a window or ceiling light behind you: the camera then makes you a dark shadow.",
        ]
    if fps < LOW_FPS:
        if status == "GOOD":
            status = "LOW FPS"
        tips.append("The camera is slow (" + f"{fps:.0f}" + " FPS) because of low light. "
                    "More light makes it fast again.")
    if hand_rate < HAND_RATE_OK:
        if status == "GOOD":
            status = "HAND LOST OFTEN"
        tips += [
            "Hold your hand higher, in front of your face or shoulder, so the background behind it is a "
            "wall and not your body or clothes.",
            "Keep your hand 30 to 60 cm from the camera, fully inside the picture, palm toward the camera.",
            "A plain background (a wall) works better than a busy room.",
        ]
    return status, tips
