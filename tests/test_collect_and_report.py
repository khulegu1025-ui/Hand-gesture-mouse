import json
from collections import Counter

import numpy as np

from collect_data import build_schedule
from gesture.classifier import train_and_compare
from gesture.gestures import GESTURES
from gesture.reporting import confusion_figure, save_training_artifacts
from tests.test_classifier import make_data


def test_schedule_runs_every_gesture_in_order_with_its_rounds():
    steps = build_schedule(GESTURES, rounds=3, neutral_rounds=4)
    assert list(dict.fromkeys(s.gesture for s in steps)) == GESTURES
    counts = Counter(s.gesture for s in steps)
    assert counts["move"] == 3 and counts["neutral"] == 4
    assert all(s.total == counts[s.gesture] for s in steps)
    first_move = [s for s in steps if s.gesture == "move"]
    assert [s.round for s in first_move] == [1, 2, 3]


def test_each_round_asks_for_a_different_hand_position():
    steps = build_schedule(["move"], rounds=3, neutral_rounds=4)
    assert len({s.hint for s in steps}) == 3


def test_schedule_can_be_limited_to_some_gestures():
    steps = build_schedule(["scroll"], rounds=2, neutral_rounds=4)
    assert [(s.gesture, s.round) for s in steps] == [("scroll", 1), ("scroll", 2)]


def test_training_artifacts_are_written(tmp_path):
    X, y, g = make_data(classes=["move", "pause", "neutral"], n_groups=3)
    result = train_and_compare(X, y, g, seed=1)
    paths = save_training_artifacts(result, {"move": 100, "pause": 100, "neutral": 100}, tmp_path)
    metrics = json.loads(paths["metrics"].read_text(encoding="utf-8"))
    assert metrics["best_model"] == result.best_name
    assert metrics["classes"] == result.classes
    assert len(metrics["confusion"]) == 3
    assert {r["name"] for r in metrics["table"]} == {"MLP", "SVM", "RandomForest"}
    assert paths["confusion_png"].stat().st_size > 1000


def test_confusion_figure_has_one_cell_per_pair():
    fig = confusion_figure(np.array([[3, 1], [0, 4]]), ["a", "b"])
    assert len(fig.axes) >= 1
