import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gesture.classifier import GestureClassifier, TemporalSmoother, save_model, train_and_compare
from gesture.gestures import GESTURES


def make_data(classes=GESTURES, n_groups=4, per_group=25, seed=0):
    rng = np.random.default_rng(seed)
    centers = {c: rng.normal(0, 1, 63) for c in classes}
    X, y, g, gid = [], [], [], 0
    for c in classes:
        for _ in range(n_groups):
            gid += 1
            shift = rng.normal(0, 0.1, 63)
            for _ in range(per_group):
                x = centers[c] + shift + rng.normal(0, 0.1, 63)
                if c == "left_click":                  # an OK sign: thumb tip touches index tip
                    x[24:27] = x[12:15] + rng.normal(0, 0.02, 3)
                X.append(x)
                y.append(c)
                g.append(gid)
    return np.array(X), np.array(y), np.array(g)


@pytest.fixture(scope="module")
def trained():
    X, y, g = make_data()
    return train_and_compare(X, y, g, seed=1), (X, y, g)


def test_best_model_is_accurate_on_separable_data(trained):
    result, _ = trained
    best = next(r for r in result.table if r["name"] == result.best_name)
    assert best["accuracy"] >= 0.95


def test_all_three_models_are_compared(trained):
    result, _ = trained
    assert {r["name"] for r in result.table} == {"MLP", "SVM", "RandomForest"}
    for row in result.table:
        assert {"accuracy", "f1_macro", "latency_ms"} <= set(row)
        assert row["latency_ms"] > 0


def test_split_keeps_whole_recordings_together(trained):
    result, _ = trained
    assert result.grouped_split is True
    assert result.confusion.shape == (7, 7)
    assert result.classes == GESTURES


def test_without_groups_falls_back_to_random_split():
    X, y, _ = make_data(classes=["move", "neutral"], n_groups=2)
    result = train_and_compare(X, y, None, seed=1)
    assert result.grouped_split is False


def test_single_class_is_rejected_with_clear_message():
    X, y, g = make_data(classes=["move"])
    with pytest.raises(ValueError, match="at least 2"):
        train_and_compare(X, y, g)


def test_class_with_too_few_samples_is_named():
    X, y, g = make_data(classes=["move", "neutral"])
    X = np.vstack([X, np.zeros((3, 63))])
    y = np.concatenate([y, ["scroll"] * 3])
    g = np.concatenate([g, [999] * 3])
    with pytest.raises(ValueError, match="scroll"):
        train_and_compare(X, y, g)


def test_open_hand_frames_are_not_learned_as_left_click():
    X, y, g = make_data(classes=["left_click", "pause", "neutral"])
    open_hand = X[y == "pause"][:8]                    # fingers apart, recorded by mistake
    X = np.vstack([X, open_hand])
    y = np.concatenate([y, ["left_click"] * 8])
    g = np.concatenate([g, [1] * 8])
    result = train_and_compare(X, y, g, seed=1)
    assert result.skipped == 8
    assert result.n_train + result.n_test == len(X) - 8


def test_models_are_compared_over_several_splits(trained):
    result, _ = trained
    assert result.n_splits == 5
    assert result.confusion.sum() == 5 * result.n_test    # every split's test recordings are counted


def test_the_split_is_the_same_on_every_run():
    """Set order of text changes from one Python start to the next; the split must not."""
    code = ("import numpy as np;"
            "from gesture.classifier import _grouped_split;"
            "y=np.repeat(['move','drag','scroll','pause','neutral'],6);"
            "g=np.repeat(np.arange(15),2);"
            "print(''.join(map(str,_grouped_split(y,g,np.random.default_rng(3))[1].astype(int))))")
    root = Path(__file__).resolve().parent.parent
    outputs = {subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True,
                              env={**os.environ, "PYTHONHASHSEED": str(seed)}).stdout for seed in range(5)}
    assert len(outputs) == 1


def test_save_load_predict_round_trip(trained, tmp_path):
    result, (X, y, _) = trained
    path = tmp_path / "m.joblib"
    save_model(result, path)
    clf = GestureClassifier.load(path)
    proba = clf.predict_proba(X[0])
    assert proba.shape == (7,)
    assert proba.sum() == pytest.approx(1.0, abs=1e-6)
    assert clf.classes[int(np.argmax(proba))] == y[0]


def test_missing_model_file_has_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train"):
        GestureClassifier.load(tmp_path / "missing.joblib")


CLASSES = ["move", "pause", "neutral"]


def test_smoother_below_threshold_means_neutral():
    s = TemporalSmoother(CLASSES, window=3, threshold=0.6)
    label, conf = s.update(np.array([0.5, 0.3, 0.2]))
    assert label == "neutral" and conf == pytest.approx(0.5)


def test_smoother_averages_over_the_window():
    s = TemporalSmoother(CLASSES, window=3, threshold=0.6)
    s.update(np.array([0.9, 0.05, 0.05]))
    s.update(np.array([0.9, 0.05, 0.05]))
    label, conf = s.update(np.array([0.05, 0.9, 0.05]))   # one odd frame
    assert label == "move" and conf == pytest.approx(0.6167, abs=1e-3)


def test_smoother_no_hand_returns_none_and_forgets_history():
    s = TemporalSmoother(CLASSES, window=3, threshold=0.6)
    s.update(np.array([0.9, 0.05, 0.05]))
    assert s.update(None) == (None, 0.0)
    label, _ = s.update(np.array([0.05, 0.9, 0.05]))
    assert label == "pause"
