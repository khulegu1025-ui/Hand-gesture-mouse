"""Which of the visible hands controls the mouse."""
import numpy as np

from gesture.hand_tracker import HandResult
from gesture.selector import MEDIAPIPE_NAME, HandSelector


def hand(who, x, y=0.5, size=0.2):
    """A hand of the user ('Right'/'Left') at (x, y), named the way MediaPipe names it."""
    lm = np.zeros((21, 3))
    lm[:, 0], lm[:, 1] = x, y
    lm[0, 1] = y + size           # wrist below the knuckles
    return HandResult(lm, MEDIAPIPE_NAME[who], 0.9)


def where(result):
    return None if result is None else round(result.anchor[0], 2)


def run(sel, frames, start=0):
    return [sel.choose(start + 33 * i, hands) for i, hands in enumerate(frames)]


def test_mediapipe_names_hands_the_other_way_round_on_a_mirrored_picture():
    assert MEDIAPIPE_NAME == {"Right": "Left", "Left": "Right"}
    assert hand("Right", 0.5).user_hand == "Right"


def test_the_mouse_hand_wins_over_a_bigger_resting_hand():
    sel = HandSelector("Right")
    resting = hand("Left", 0.3, size=0.35)
    chosen = sel.choose(0, [resting, hand("Right", 0.7)])
    assert where(chosen) == 0.7


def test_the_other_hand_alone_never_takes_control():
    sel = HandSelector("Right")
    assert run(sel, [[hand("Left", 0.3)]] * 60) == [None] * 60


def test_the_mouse_hand_is_found_even_while_the_other_hand_was_there_first():
    sel = HandSelector("Right")
    run(sel, [[hand("Left", 0.3)]] * 10)
    assert where(sel.choose(400, [hand("Left", 0.3), hand("Right", 0.7)])) == 0.7


def test_a_hand_being_followed_may_be_misnamed_for_a_while():
    sel = HandSelector("Right")
    run(sel, [[hand("Right", 0.70)]] * 3)
    out = run(sel, [[hand("Left", 0.72)]] * 20, start=100)          # same place, wrong name, alone
    assert [where(r) for r in out] == [0.72] * 20


def test_it_keeps_following_the_same_hand_through_a_name_flicker():
    sel = HandSelector("Right")
    run(sel, [[hand("Right", 0.70), hand("Left", 0.30)]] * 3)
    chosen = sel.choose(100, [hand("Left", 0.71), hand("Right", 0.30)])   # both names swap for one frame
    assert where(chosen) == 0.71 and not chosen.new_hand


def test_following_the_wrong_hand_is_corrected_after_a_few_frames():
    sel = HandSelector("Right", switch_frames=5)
    sel.choose(0, [hand("Right", 0.30)])             # the left hand, misnamed when first seen
    out = run(sel, [[hand("Left", 0.30), hand("Right", 0.70)] for _ in range(8)], start=33)  # fresh each frame
    assert [where(r) for r in out] == [0.3] * 4 + [0.7] * 4
    assert out[4].new_hand and not out[3].new_hand and not out[5].new_hand


def test_when_the_mouse_hand_leaves_the_other_hand_does_not_inherit_the_cursor():
    sel = HandSelector("Right")
    run(sel, [[hand("Right", 0.70), hand("Left", 0.20)]] * 3)
    out = run(sel, [[hand("Left", 0.20)]] * 30, start=100)
    assert out == [None] * 30


def test_a_fast_move_of_the_mouse_hand_is_still_the_mouse_hand():
    sel = HandSelector("Right")
    sel.choose(0, [hand("Right", 0.1)])
    moved = sel.choose(33, [hand("Right", 0.9)])
    assert where(moved) == 0.9 and not moved.new_hand


def test_any_hand_mode_sticks_to_one_hand():
    sel = HandSelector("Any")
    sel.choose(0, [hand("Left", 0.30)])
    chosen = sel.choose(33, [hand("Left", 0.32), hand("Right", 0.70, size=0.4)])
    assert where(chosen) == 0.32


def test_any_hand_mode_flags_a_jump_to_a_different_hand():
    sel = HandSelector("Any")
    sel.choose(0, [hand("Left", 0.2)])
    other = sel.choose(33, [hand("Right", 0.9)])
    assert where(other) == 0.9 and other.new_hand
