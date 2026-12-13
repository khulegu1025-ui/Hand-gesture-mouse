import numpy as np
import pytest

from gesture.features import FEATURE_DIM, augment, extract_features


@pytest.fixture
def hand():
    rng = np.random.default_rng(0)
    lm = rng.uniform(0.2, 0.8, size=(21, 3))
    lm[9] = lm[0] + [0.0, -0.3, 0.0]  # middle knuckle clearly away from the wrist
    return lm


def test_output_shape_is_63(hand):
    f = extract_features(hand, "Right")
    assert f.shape == (FEATURE_DIM,) == (63,)
    assert np.all(np.isfinite(f))


def test_wrist_is_origin(hand):
    f = extract_features(hand, "Right")
    assert np.allclose(f[:3], 0.0)


def test_translation_invariant(hand):
    shifted = hand + np.array([0.15, -0.1, 0.0])
    assert np.allclose(extract_features(hand, "Right"), extract_features(shifted, "Right"))


def test_scale_invariant(hand):
    scaled = (hand - hand[0]) * 0.5 + hand[0]
    assert np.allclose(extract_features(hand, "Right"), extract_features(scaled, "Right"), atol=1e-9)


def test_left_hand_is_mirrored_to_right(hand):
    mirrored = hand.copy()
    mirrored[:, 0] = 1.0 - mirrored[:, 0]
    assert np.allclose(extract_features(mirrored, "Left"), extract_features(hand, "Right"))


def test_degenerate_hand_gives_zeros_not_nan():
    flat = np.full((21, 3), 0.5)
    f = extract_features(flat, "Right")
    assert np.all(f == 0.0)


def test_augment_returns_copies_with_same_wrist_origin(hand):
    X = np.stack([extract_features(hand, "Right")] * 4)
    out = augment(X, copies=3, rng=np.random.default_rng(1))
    assert out.shape == (12, 63)
    assert np.allclose(out[:, :3], 0.0)
    assert not np.allclose(out[0], X[0])


def test_augment_is_deterministic_for_a_seed(hand):
    X = np.stack([extract_features(hand, "Right")] * 2)
    a = augment(X, copies=2, rng=np.random.default_rng(5))
    b = augment(X, copies=2, rng=np.random.default_rng(5))
    assert np.array_equal(a, b)
