import json
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import gesture.config as gc
from gesture.dataset import append_samples
from tests.test_classifier import make_data

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Point the app at an empty temporary project so tests never touch real data."""
    monkeypatch.setattr(gc, "DATASET_PATH", tmp_path / "data" / "gestures.csv")
    monkeypatch.setattr(gc, "GESTURE_MODEL_PATH", tmp_path / "models" / "gesture_model.joblib")
    monkeypatch.setattr(gc, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(gc, "CONFIG_PATH", tmp_path / "config.json")
    return tmp_path


def run_app():
    return AppTest.from_file(APP, default_timeout=90).run()


def test_app_starts_without_any_data_or_model(sandbox):
    at = run_app()
    assert not at.exception
    assert "Hand Gesture Mouse" in at.title[0].value
    assert any("No samples" in i.value for i in at.info)


def test_training_from_the_app_saves_model_and_metrics(sandbox):
    X, y, g = make_data(n_groups=3, per_group=30)
    for name in dict.fromkeys(y.tolist()):
        for grp in dict.fromkeys(g[y == name].tolist()):
            sel = (y == name) & (g == grp)
            append_samples(gc.DATASET_PATH, name, int(grp), X[sel])
    at = run_app()
    at.button(key="train_btn").click().run()
    assert not at.exception
    assert (sandbox / "models" / "gesture_model.joblib").exists()
    metrics = json.loads((sandbox / "models" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["best_model"] in {"MLP", "SVM", "RandomForest"}
    assert any("Saved" in s.value for s in at.success)


def test_a_public_server_cannot_delete_the_training_data(sandbox, monkeypatch):
    X, y, _ = make_data(n_groups=2, per_group=5)
    for name in dict.fromkeys(y.tolist()):
        append_samples(gc.DATASET_PATH, name, 1, X[y == name])
    assert any(b.key == "delete_btn" for b in run_app().button)         # on your own computer
    monkeypatch.setattr(sys, "platform", "linux")                       # as on Streamlit Cloud
    at = run_app()
    assert not at.exception
    assert not any(b.key == "delete_btn" for b in at.button)


def test_gestures_tab_shows_a_picture_for_every_gesture(sandbox):
    at = run_app()
    assert not at.exception
    assert len(at.get("image")) >= 7


def test_light_and_detection_settings_are_saved(sandbox):
    at = run_app()
    at.toggle(key="cfg_brighten").set_value(False)
    at.slider(key="cfg_detect").set_value(0.25)
    at.button(key="save_settings").click().run()
    assert not at.exception
    saved = json.loads((sandbox / "config.json").read_text(encoding="utf-8"))
    assert saved["auto_brighten"] is False
    assert saved["detect_confidence"] == pytest.approx(0.25)


def test_settings_are_saved_to_config_json(sandbox):
    at = run_app()
    at.slider(key="cfg_sensitivity").set_value(1.7)
    at.button(key="save_settings").click().run()
    assert not at.exception
    saved = json.loads((sandbox / "config.json").read_text(encoding="utf-8"))
    assert saved["sensitivity"] == pytest.approx(1.7)
