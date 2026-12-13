from gesture.advice import camera_verdict, lighting_hint, wrong_hand_hint


def test_showing_the_other_hand_is_explained():
    hint = wrong_hand_hint("Left", "Right")
    assert "LEFT" in hint and "RIGHT" in hint


def test_no_hint_when_nothing_is_ignored():
    assert wrong_hand_hint(None, "Right") is None
    assert wrong_hand_hint("Left", "Any") is None


def test_very_dark_room_gets_a_clear_hint():
    assert "dark" in lighting_hint(15).lower()


def test_a_little_dark_gets_a_mild_hint():
    hint = lighting_hint(55)
    assert hint is not None and "TOO DARK" not in hint


def test_good_light_has_no_hint():
    assert lighting_hint(110) is None


def test_glare_gets_a_too_bright_hint():
    assert "TOO BRIGHT" in lighting_hint(200, white=0.5)


def test_a_shadowed_hand_against_a_window_is_explained():
    assert "BEHIND" in lighting_hint(110, white=0.12, palm=45)
    assert lighting_hint(110, white=0.12, palm=100) is None


def test_camera_check_reports_glare():
    status, tips = camera_verdict(brightness=200, fps=30.0, hand_rate=0.5, white=0.5)
    assert status == "TOO BRIGHT" and tips


def test_good_setup_is_good():
    assert camera_verdict(brightness=110, fps=30.0, hand_rate=0.97) == ("GOOD", [])


def test_dark_room_is_the_first_thing_to_fix():
    status, tips = camera_verdict(brightness=12, fps=30.0, hand_rate=0.1)
    assert status == "TOO DARK"
    assert "lamp" in tips[0].lower()


def test_low_fps_is_reported():
    status, tips = camera_verdict(brightness=110, fps=18.0, hand_rate=0.99)
    assert status == "LOW FPS" and any("light" in t.lower() for t in tips)


def test_hand_lost_often_in_good_light_gives_position_tips():
    status, tips = camera_verdict(brightness=110, fps=30.0, hand_rate=0.4)
    assert status == "HAND LOST OFTEN"
    assert any("background" in t.lower() for t in tips)
