import time

import numpy as np

from gesture.enhance import AutoBrightness


def make(level, shape=(480, 640), seed=0):
    rng = np.random.default_rng(seed)
    gray = np.clip(rng.normal(level, level * 0.25, shape), 0, 255)
    return np.repeat(gray[..., None], 3, axis=2).astype(np.uint8)


def run(ab, frame, n=40):
    out = None
    for _ in range(n):
        out = ab(frame)
    return out


def test_dark_picture_is_brightened_and_raw_level_is_reported():
    ab = AutoBrightness()
    out = run(ab, make(15))
    assert 70 < out.mean() < 160
    assert ab.brightness < 30


def test_normal_picture_is_left_alone():
    out = run(AutoBrightness(), make(120))
    assert abs(float(out.mean()) - 120) < 3


def test_bright_picture_with_real_dark_parts_is_left_alone():
    frame = make(200)
    frame[300:420, 100:400] = 10                # dark hair or clothes: the picture is not washed out
    assert abs(float(run(AutoBrightness(), frame).mean()) - float(frame.mean())) < 3


def contrast(img):
    low, high = np.percentile(img, [2, 98])
    return float(high - low)


def test_washed_out_picture_gets_its_contrast_back():
    hazy = (make(120) * 0.35 + 165).astype(np.uint8)          # glare: nothing is darker than 180
    out = run(AutoBrightness(), hazy)
    assert contrast(out) > 2 * contrast(hazy)
    assert np.percentile(out, 2) < 100


def test_flat_grey_picture_of_a_dim_room_gets_its_contrast_back():
    rng = np.random.default_rng(1)
    flat = rng.integers(88, 108, (480, 640, 1)).repeat(3, axis=2).astype(np.uint8)   # webcam lifted a dark room
    assert contrast(run(AutoBrightness(), flat)) > 2.5 * contrast(flat)


def lifted_dim_room(lift):
    """A dim room with a window behind, after the webcam's brightness setting was raised by `lift`."""
    rng = np.random.default_rng(2)
    frame = rng.integers(lift, lift + 28, (480, 640, 1)).repeat(3, axis=2).astype(np.uint8)
    frame[:100] = 255
    return frame


def test_the_grey_added_by_our_own_webcam_lift_is_taken_out_again():
    frame = lifted_dim_room(62)
    ab = AutoBrightness()
    for _ in range(40):
        out = ab(frame, lift=62)
    assert contrast(out[200:]) > 2.5 * contrast(frame[200:])
    assert np.percentile(out[200:], 2) < 40


def test_a_lift_the_camera_has_not_applied_yet_does_not_crush_shadows():
    frame = make(60)
    frame[300:420, 100:400] = 8                  # dark clothes: this picture was not really lifted
    frame[100:200, 100:300] = 40                 # a hand in shadow
    ab = AutoBrightness()
    for _ in range(40):
        out = ab(frame, lift=62)
    assert out[100:200, 100:300].mean() > 40


def test_input_is_not_modified_and_shape_is_kept():
    ab = AutoBrightness()
    frame = make(15)
    before = frame.copy()
    out = ab(frame)
    assert np.array_equal(frame, before)
    assert out.shape == frame.shape and out.dtype == np.uint8


def test_can_be_switched_off():
    ab = AutoBrightness()
    ab.enabled = False
    frame = make(15)
    assert np.array_equal(ab(frame), frame)


def test_a_dark_room_with_one_bright_lamp_is_still_brightened():
    frame = make(12)
    frame[0:60, 400:560] = 255               # ceiling lamp, as in a real dark room
    out = run(AutoBrightness(), frame)
    dark_part = out[200:400, 100:300]
    assert dark_part.mean() > 60


def test_very_dark_picture_keeps_its_colours():
    # The hand finder depends on colour: on test footage a gray picture was found 8% of the time.
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[..., 0], frame[..., 1], frame[..., 2] = 6, 10, 18      # very dark, reddish like skin
    out = run(AutoBrightness(), frame)
    assert out.mean() > 60
    assert out[..., 2].mean() > out[..., 1].mean() > out[..., 0].mean()
    assert out[..., 2].mean() - out[..., 0].mean() > 20


def test_moderately_dark_picture_keeps_its_colours():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[..., 0], frame[..., 1], frame[..., 2] = 40, 55, 90      # reddish, a bit dark
    out = run(AutoBrightness(), frame)
    assert out[..., 2].mean() > out[..., 0].mean() + 20


def test_fast_enough_for_real_time():
    ab = AutoBrightness()
    frame = make(15)
    ab(frame)
    start = time.perf_counter()
    for _ in range(20):
        ab(frame)
    assert (time.perf_counter() - start) / 20 * 1000 < 6.0
