"""Settings stored in config.json (edited by hand or from the Streamlit Settings tab)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.json"
MODEL_DIR = ROOT / "models"
ICON_DIR = ROOT / "assets" / "gestures"
DATA_DIR = ROOT / "data"
HAND_MODEL_PATH = MODEL_DIR / "hand_landmarker.task"
GESTURE_MODEL_PATH = MODEL_DIR / "gesture_model.joblib"
DATASET_PATH = DATA_DIR / "gestures.csv"


@dataclass
class Config:
    # camera
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 60
    # 0 = automatic. A negative number (try -5) locks the exposure so the camera cannot slow
    # down in dim light; the picture gets darker, so only use it in a bright room.
    camera_exposure: float = 0.0
    # Brighten a dark picture in software so the hand can be seen (does not change anything when the room is bright).
    auto_brighten: bool = True
    # How sure MediaPipe must be before it reports a hand. Lower = finds the hand more often, a few false alarms.
    detect_confidence: float = 0.35
    # The hand may go missing this long (ms) before it counts as gone; hides short tracking dropouts.
    hand_lost_grace_ms: float = 180.0
    # your mouse hand: "Right" or "Left" (the other hand never takes over), or "Any"
    hand: str = "Right"
    # cursor mapping
    active_area: float = 0.60      # fraction of frame width that moves the cursor across the whole screen
    sensitivity: float = 1.0
    smooth_min_cutoff: float = 1.2  # One Euro: lower = steadier when slow
    smooth_beta: float = 0.02       # One Euro: higher = less lag when fast
    cursor_tau_ms: float = 15.0     # output smoothing time constant of the 125 Hz cursor thread
    # recognition
    confidence_threshold: float = 0.60
    smoothing_frames: int = 3
    # clicking
    click_lookback_ms: float = 120.0
    click_cooldown_ms: float = 180.0
    drag_release_frames: int = 3
    hand_lost_timeout_ms: float = 400.0
    # scrolling
    scroll_speed: float = 1.0
    scroll_deadzone: float = 0.03
    scroll_invert: bool = False
    # window
    show_preview: bool = True
    preview_topmost: bool = True


def load_config(path: Path | str | None = None) -> Config:
    """Load settings; missing, corrupt or partial files fall back to defaults."""
    path = Path(path) if path else CONFIG_PATH
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Config()
    if not isinstance(raw, dict):
        return Config()
    known = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in raw.items() if k in known})


def save_config(cfg: Config, path: Path | str | None = None) -> None:
    path = Path(path) if path else CONFIG_PATH
    path.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
