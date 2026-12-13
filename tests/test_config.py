import json

from gesture.config import Config, load_config, save_config
from gesture.gestures import GESTURES, GESTURE_INFO


def test_defaults_when_file_missing(tmp_path):
    cfg = load_config(tmp_path / "nope.json")
    assert cfg == Config()
    assert cfg.camera_width == 640
    assert cfg.camera_height == 480
    assert cfg.hand == "Right"             # a resting left hand must not take over the mouse
    assert cfg.camera_exposure == 0.0      # 0 = automatic exposure
    assert cfg.auto_brighten is True
    assert cfg.detect_confidence == 0.35


def test_save_then_load_round_trips(tmp_path):
    path = tmp_path / "config.json"
    cfg = Config(sensitivity=1.5, hand="Left", scroll_invert=True)
    save_config(cfg, path)
    assert load_config(path) == cfg


def test_unknown_keys_are_ignored(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"sensitivity": 2.0, "bogus": 1}), encoding="utf-8")
    assert load_config(path).sensitivity == 2.0


def test_corrupt_file_falls_back_to_defaults(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{not json", encoding="utf-8")
    assert load_config(path) == Config()


def test_gesture_list_is_exact_and_documented():
    assert GESTURES == [
        "move", "left_click", "right_click", "drag", "scroll", "pause", "neutral",
    ]
    for name in GESTURES:
        assert {"title", "how", "mouse", "emoji", "short", "tip"} <= set(GESTURE_INFO[name])
