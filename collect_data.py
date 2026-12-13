"""Record your own hand gestures to train the model.

    python collect_data.py                      # guided: follow the prompts (about 3 minutes)
    python collect_data.py --manual             # keys 1-7 pick a gesture, R starts/stops recording
    python collect_data.py --only scroll,drag   # delete and re-record just these gestures
    python collect_data.py --reset              # throw everything away and start again

During recording hold the gesture and move your hand around a little. Press S to skip a
step, Q or Esc to stop (what you recorded so far is kept).
"""
from __future__ import annotations

import argparse
import sys
import textwrap
import time
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from gesture.camera import Camera, CameraError
from gesture.config import DATASET_PATH, HAND_MODEL_PATH, load_config
from gesture.dataset import append_samples, count_by_gesture, delete_gesture
from gesture.features import extract_features
from gesture.gestures import GESTURE_INFO, GESTURE_KEYS, GESTURES
from gesture.hand_tracker import HandTracker
from gesture.advice import lighting_hint, wrong_hand_hint
from gesture.ui import COLORS, blit_icon, draw_panel, draw_progress, draw_skeleton, load_icon

WINDOW = "Record gestures"
READY_SECONDS = 3.0
MIN_SAMPLES = 40
ROUND_HINTS = [
    "Hand in the middle of the picture, normal distance, facing the camera.",
    "Move your hand closer to the camera and tilt it a little.",
    "Move your hand farther away, towards the left or right side of the picture.",
    "Turn your wrist slightly and change the distance again.",
]


@dataclass
class Step:
    gesture: str
    round: int
    total: int
    hint: str


def build_schedule(gestures: list[str], rounds: int = 3, neutral_rounds: int = 4) -> list[Step]:
    """Every gesture is recorded in several rounds, each from a different hand position."""
    steps = []
    for g in gestures:
        n = neutral_rounds if g == "neutral" else rounds
        for r in range(1, n + 1):
            steps.append(Step(g, r, n, ROUND_HINTS[(r - 1) % len(ROUND_HINTS)]))
    return steps


def _new_group(offset: int = 0) -> int:
    return int(time.time() * 1000) + offset


def draw_example(frame: np.ndarray, gesture: str, top: int, color) -> None:
    """Picture of the gesture to copy, in the top right corner under the text panel."""
    size = 130
    x, y = frame.shape[1] - size - 14, top + 8
    cv2.rectangle(frame, (x - 6, y - 6), (x + size + 6, y + size + 6), (40, 40, 40), -1)
    cv2.rectangle(frame, (x - 6, y - 6), (x + size + 6, y + size + 6), color, 2)
    blit_icon(frame, load_icon(gesture, size), x, y)


def run_step(cam, tracker, step: Step, index: int, n_steps: int, seconds: float):
    """Show the prompt, count down, record. Returns (outcome, feature list)."""
    info = GESTURE_INFO[step.gesture]
    color = COLORS[step.gesture]
    phase, phase_start = "ready", time.perf_counter()
    feats: list[np.ndarray] = []
    last_id = 0
    while True:
        item = cam.read(last_id, 0.5)
        if item is None:
            continue
        last_id, frame, t_cap = item
        result = tracker.process(frame, int(t_cap * 1000))
        cam.hand_seen(None if result is None else result.landmarks)
        now = time.perf_counter()
        elapsed = now - phase_start
        if phase == "ready" and elapsed >= READY_SECONDS:
            phase, phase_start, elapsed = "record", now, 0.0
        if phase == "record":
            if result is not None:
                feats.append(extract_features(result.landmarks, result.label))
            if elapsed >= seconds:
                return "done", feats

        if result is not None:
            draw_skeleton(frame, result.landmarks, color)
        lines = [(f"Gesture {index + 1}/{n_steps}   round {step.round}/{step.total}", 0.55, (200, 200, 200)),
                 (info["title"], 0.8, color)]
        lines += [(ln, 0.5, (255, 255, 255)) for ln in textwrap.wrap(info["how"], 58)]
        lines += [(step.hint, 0.48, (180, 255, 255))]
        if phase == "ready":
            lines += [(f"Get ready...  {max(READY_SECONDS - elapsed, 0):.0f}   (Space = start now)", 0.65, (0, 220, 255))]
            top = draw_panel(frame, lines)
            draw_progress(frame, elapsed / READY_SECONDS, (0, 200, 255))
        else:
            if result is None:
                lines += [(wrong_hand_hint(tracker.ignored, tracker.hand)
                           or "NO HAND SEEN - show your hand to the camera", 0.6, (80, 80, 255))]
            else:
                lines += [(f"RECORDING  {len(feats)} samples", 0.65, (80, 80, 255))]
            top = draw_panel(frame, lines)
            draw_progress(frame, elapsed / seconds)
        draw_example(frame, step.gesture, top, color)
        hint = lighting_hint(cam.brightness, cam.white, cam.palm)
        if hint:
            cv2.putText(frame, hint, (10, frame.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 140, 255), 2, cv2.LINE_AA)
        cv2.imshow(WINDOW, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            return "quit", feats
        if key == ord("s"):
            return "skip", []
        if key == ord(" ") and phase == "ready":
            phase, phase_start = "record", time.perf_counter()


def run_guided(cam, tracker, steps: list[Step], seconds: float) -> None:
    for i, step in enumerate(steps):
        for attempt in range(3):
            outcome, feats = run_step(cam, tracker, step, i, len(steps), seconds)
            if outcome == "quit":
                return
            if outcome == "skip":
                break
            if len(feats) >= MIN_SAMPLES:
                append_samples(DATASET_PATH, step.gesture, _new_group(i), np.array(feats))
                print(f"  {step.gesture:<12} round {step.round}/{step.total}: saved {len(feats)} samples")
                break
            print(f"  Hand was visible in only {len(feats)} frames; trying this step again.")
        else:
            print(f"  Skipping {step.gesture} round {step.round}: hand not seen. Check lighting and distance.")


def run_manual(cam, tracker) -> None:
    selected, recording, feats, group = GESTURES[0], False, [], 0
    last_id = 0
    saved = Counter(count_by_gesture(DATASET_PATH))
    while True:
        item = cam.read(last_id, 0.5)
        if item is None:
            continue
        last_id, frame, t_cap = item
        result = tracker.process(frame, int(t_cap * 1000))
        cam.hand_seen(None if result is None else result.landmarks)
        if recording and result is not None:
            feats.append(extract_features(result.landmarks, result.label))
        if result is not None:
            draw_skeleton(frame, result.landmarks, COLORS[selected])
        lines = [(f"Selected: {GESTURE_INFO[selected]['title']}", 0.7, COLORS[selected]),
                 ("RECORDING (R to stop)" if recording else "Keys 1-7 select, R start/stop, Q quit",
                  0.55, (80, 80, 255) if recording else (255, 255, 255))]
        for key, g in GESTURE_KEYS.items():
            n = saved[g] + (len(feats) if (recording and g == selected) else 0)
            lines.append((f"{key}  {g:<12}{n:>5}", 0.5, COLORS[g] if g == selected else (200, 200, 200)))
        top = draw_panel(frame, lines)
        draw_example(frame, selected, top, COLORS[selected])
        cv2.imshow(WINDOW, frame)
        key = cv2.waitKey(1) & 0xFF
        ch = chr(key) if 32 <= key < 127 else ""
        if key in (27, ord("q")):
            break
        if ch in GESTURE_KEYS and not recording:
            selected = GESTURE_KEYS[ch]
        elif ch == "r":
            if recording and len(feats) >= 1:
                append_samples(DATASET_PATH, selected, _new_group(group), np.array(feats))
                saved[selected] += len(feats)
                group += 1
                feats = []
            recording = not recording
    if recording and feats:
        append_samples(DATASET_PATH, selected, _new_group(group), np.array(feats))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Record hand gestures for training.")
    p.add_argument("--manual", action="store_true")
    p.add_argument("--rounds", type=int, default=3, help="rounds per gesture (default 3)")
    p.add_argument("--seconds", type=float, default=5.0, help="seconds recorded per round")
    p.add_argument("--only", default="", help="comma separated gestures to delete and re-record")
    p.add_argument("--reset", action="store_true", help="delete all recorded samples first")
    p.add_argument("--camera", type=int, default=None)
    args = p.parse_args(argv)

    cfg = load_config()
    if args.camera is not None:
        cfg.camera_index = args.camera
    chosen = [g.strip() for g in args.only.split(",") if g.strip()]
    unknown = [g for g in chosen if g not in GESTURES]
    if unknown:
        print(f"Unknown gesture(s): {', '.join(unknown)}.  Choose from: {', '.join(GESTURES)}")
        return 1

    try:
        tracker = HandTracker(HAND_MODEL_PATH, cfg.hand, min_confidence=cfg.detect_confidence)
        cam = Camera(cfg.camera_index, cfg.camera_width, cfg.camera_height, cfg.camera_fps,
                     exposure=cfg.camera_exposure, auto_brighten=cfg.auto_brighten)
    except (FileNotFoundError, CameraError) as exc:
        print(f"\nCannot start: {exc}")
        return 1

    if args.reset:
        DATASET_PATH.unlink(missing_ok=True)
        print("Deleted all earlier samples.")
    for g in chosen:
        delete_gesture(DATASET_PATH, g)
        print(f"Deleted earlier samples of '{g}'.")
    existing = count_by_gesture(DATASET_PATH)
    if existing:
        print("Keeping earlier samples:", ", ".join(f"{k}={v}" for k, v in sorted(existing.items())))

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        if args.manual:
            run_manual(cam, tracker)
        else:
            steps = build_schedule(chosen or GESTURES, rounds=args.rounds)
            print(f"Guided recording: {len(steps)} steps, about "
                  f"{len(steps) * (READY_SECONDS + args.seconds) / 60:.1f} minutes. Q or Esc stops.")
            run_guided(cam, tracker, steps, args.seconds)
    except (KeyboardInterrupt, CameraError) as exc:
        if isinstance(exc, CameraError):
            print(f"\n{exc}")
    finally:
        cam.close()
        tracker.close()
        cv2.destroyAllWindows()

    counts = count_by_gesture(DATASET_PATH)
    print("\nSamples per gesture:", ", ".join(f"{g}={counts.get(g, 0)}" for g in GESTURES))
    missing = [g for g in GESTURES if counts.get(g, 0) < 100]
    if missing:
        print(f"Record more of: {', '.join(missing)}  (about 300+ samples each works best)")
    print("Next:  python train_model.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
