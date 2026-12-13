import numpy as np

from gesture.enhance import HardwareBrightness


def simulate(scene, hw, frames=80, unit=1.0, noise=2.0, seed=0, start=None):
    """A webcam whose picture level is scene + (brightness setting - base) * unit, clipped to 0..255."""
    rng = np.random.default_rng(seed)
    changes = []
    for i in range(frames):
        level = float(np.clip(scene + (hw.current - hw.base) * unit + rng.normal(0, noise), 0, 255))
        new = hw.update(level)
        if new is not None:
            changes.append(i)
    final = float(np.clip(scene + (hw.current - hw.base) * unit, 0, 255))
    return final, changes


def test_dark_room_is_lifted_towards_the_target():
    hw = HardwareBrightness(base=120, maximum=255)
    final, _ = simulate(13, hw)
    assert abs(final - hw.target) < 15
    assert hw.current > 120


def test_bright_room_stays_at_the_base_setting():
    hw = HardwareBrightness(base=120, maximum=255)
    simulate(150, hw)
    assert hw.current == 120


def test_lift_is_removed_again_when_the_light_comes_on():
    hw = HardwareBrightness(base=120, maximum=255)
    simulate(13, hw)
    assert hw.current > 160
    simulate(150, hw, frames=120)
    assert hw.current == 120


def test_never_goes_below_the_base_or_above_the_maximum():
    hw = HardwareBrightness(base=120, maximum=200)
    simulate(0, hw)
    assert hw.current == 200
    hw = HardwareBrightness(base=120, maximum=255)
    simulate(255, hw)
    assert hw.current == 120


def test_settings_change_at_most_every_few_frames():
    hw = HardwareBrightness(base=120, maximum=255)
    _, changes = simulate(13, hw, frames=100)
    assert changes
    assert all(b - a >= hw.settle_frames for a, b in zip(changes, changes[1:]))


def test_is_quiet_once_the_picture_is_right():
    hw = HardwareBrightness(base=120, maximum=255)
    simulate(13, hw, frames=100)
    _, changes = simulate(13, hw, frames=200, seed=5, noise=4.0)
    assert changes == []


def test_works_when_one_step_changes_the_picture_by_two_levels():
    hw = HardwareBrightness(base=0, maximum=64)
    final, _ = simulate(10, hw, unit=2.0, frames=150)
    assert abs(final - hw.target) < 20


def test_camera_without_brightness_control_is_left_alone():
    hw = HardwareBrightness(base=120, maximum=120)
    simulate(13, hw)
    assert hw.current == 120


def test_glare_turns_the_setting_down_when_the_camera_allows_it():
    hw = HardwareBrightness(base=120, maximum=255, minimum=20)
    for _ in range(80):
        hw.update(230, target=150, below=True)
    assert hw.current == 20
    for _ in range(80):
        hw.update(40)                           # the glare is gone and the picture is now too dark
    assert hw.current > 120


def test_an_ordinary_bright_room_is_not_pushed_below_normal():
    hw = HardwareBrightness(base=120, maximum=255, minimum=20)
    for _ in range(80):
        hw.update(130)                          # brighter than the target, but not glare
    assert hw.current == 120


def test_after_glare_the_setting_does_not_bounce_back():
    hw = HardwareBrightness(base=120, maximum=255, minimum=20)
    for _ in range(18):
        hw.update(230, target=150, below=True)
    lowered = hw.current
    assert lowered < 120
    for _ in range(80):
        hw.update(140)                          # fine now, because it was turned down
    assert hw.current == lowered


def test_follows_the_target_it_is_given():
    hw = HardwareBrightness(base=120, maximum=255)
    hw.update(80, target=115)
    assert hw.current > 120


def test_light_estimate_ignores_our_own_lift():
    hw = HardwareBrightness(base=120, maximum=255)
    simulate(13, hw)
    level_now = 13 + (hw.current - 120)
    assert abs(hw.scene_level(level_now) - 13) < 1.0
