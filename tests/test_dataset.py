import numpy as np
import pytest

from gesture.dataset import append_samples, count_by_gesture, delete_gesture, load_dataset


def feats(n, value=0.1):
    return np.full((n, 63), value)


def test_missing_file_gives_empty_dataset(tmp_path):
    X, y, g = load_dataset(tmp_path / "none.csv")
    assert X.shape == (0, 63) and len(y) == 0 and len(g) == 0
    assert count_by_gesture(tmp_path / "none.csv") == {}


def test_append_then_load_round_trips(tmp_path):
    p = tmp_path / "d.csv"
    append_samples(p, "move", 1, feats(3, 0.25))
    append_samples(p, "drag", 2, feats(2, -0.5))
    X, y, g = load_dataset(p)
    assert X.shape == (5, 63)
    assert list(y) == ["move"] * 3 + ["drag"] * 2
    assert list(g) == [1, 1, 1, 2, 2]
    assert np.allclose(X[0], 0.25) and np.allclose(X[4], -0.5)


def test_single_vector_is_accepted(tmp_path):
    p = tmp_path / "d.csv"
    append_samples(p, "pause", 7, np.zeros(63))
    assert count_by_gesture(p) == {"pause": 1}


def test_counts_by_gesture(tmp_path):
    p = tmp_path / "d.csv"
    append_samples(p, "move", 1, feats(4))
    append_samples(p, "move", 2, feats(1))
    append_samples(p, "scroll", 3, feats(2))
    assert count_by_gesture(p) == {"move": 5, "scroll": 2}


def test_delete_gesture_keeps_the_others(tmp_path):
    p = tmp_path / "d.csv"
    append_samples(p, "move", 1, feats(4))
    append_samples(p, "scroll", 2, feats(2))
    delete_gesture(p, "move")
    assert count_by_gesture(p) == {"scroll": 2}


def test_wrong_feature_length_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        append_samples(tmp_path / "d.csv", "move", 1, np.zeros((2, 10)))
