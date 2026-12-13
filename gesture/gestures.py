"""The seven gestures the model learns, in plain words.

Each one is a well-known hand sign, so you can find it on any phone keyboard (the emoji below)
and copy it. The pictures are in assets/gestures/ and docs/gestures.png.
"""

GESTURES = ["move", "left_click", "right_click", "drag", "scroll", "pause", "neutral"]

# keyboard shortcut used by collect_data.py in manual mode (key 1..7)
GESTURE_KEYS = {str(i + 1): g for i, g in enumerate(GESTURES)}

GESTURE_INFO = {
    "move": {
        "title": "Move (number one)",
        "short": "Move",
        "emoji": "☝️",
        "how": "Point up with ONE finger, your index finger, like saying 'number 1'. "
               "Keep the other fingers closed. The cursor follows your hand.",
        "mouse": "Move the cursor",
        "tip": "Move your hand slowly and quickly, near and far, while keeping the sign.",
    },
    "left_click": {
        "title": "Left click (OK sign)",
        "short": "Left click",
        "emoji": "\U0001F44C",
        "how": "Make the OK sign: touch the tip of your thumb to the tip of your index finger "
               "to make a circle. Keep the other 3 fingers straight up. "
               "Do it twice quickly for a double click.",
        "mouse": "Left click / double click",
        "tip": "Keep the circle clearly closed, and the 3 other fingers clearly open.",
    },
    "right_click": {
        "title": "Right click (rock-on)",
        "short": "Right click",
        "emoji": "\U0001F918",
        "how": "Make the rock-on sign: index finger and little finger (pinky) up. "
               "Middle finger and ring finger folded down, held by your thumb.",
        "mouse": "Right click",
        "tip": "Show the back of the folded fingers to the camera and keep both up-fingers straight.",
    },
    "drag": {
        "title": "Drag (fist)",
        "short": "Drag",
        "emoji": "✊",
        "how": "Close your hand into a fist, no finger sticking out. "
               "The left button stays pressed while you hold the fist. Open your hand to let go.",
        "mouse": "Hold left button (drag)",
        "tip": "Record a tight fist and a loose fist. Move the fist around a little.",
    },
    "scroll": {
        "title": "Scroll (peace sign)",
        "short": "Scroll",
        "emoji": "✌️",
        "how": "Make the peace sign (a V): index finger and middle finger up and apart, "
               "other fingers closed. Move your hand UP to scroll up, DOWN to scroll down.",
        "mouse": "Mouse wheel",
        "tip": "Keep the V wide and straight. Move your hand up and down a little while recording.",
    },
    "pause": {
        "title": "Pause (open hand)",
        "short": "Pause",
        "emoji": "\U0001F590️",
        "how": "Show an open hand like a high five: all 5 fingers straight and spread, "
               "palm facing the camera. The cursor stops, like lifting a mouse off the desk.",
        "mouse": "Lift the mouse (cursor freezes)",
        "tip": "Show the palm straight to the camera, then tilted a little.",
    },
    "neutral": {
        "title": "Neutral (relax)",
        "short": "Neutral",
        "emoji": "\U0001F44B",
        "how": "Relax your hand. Anything that is NOT one of the 6 signs above: half open, "
               "resting, waving, or changing between signs. Nothing happens.",
        "mouse": "Nothing (prevents accidents)",
        "tip": "Make many different relaxed shapes, and the moments between the other signs.",
    },
}
