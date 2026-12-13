"""Real-time hand gesture mouse.

    python run_controller.py                 # control the real mouse
    python run_controller.py --dry-run       # show what would happen, mouse does not move

Hotkeys (work even when another window has focus):  F8 pause/resume   F9 quit
"""
from __future__ import annotations

import argparse
import sys
import time

import cv2

from gesture.advice import wrong_hand_hint
from gesture.camera import Camera, CameraError
from gesture.classifier import GestureClassifier, TemporalSmoother
from gesture.config import GESTURE_MODEL_PATH, HAND_MODEL_PATH, load_config
from gesture.controller import GestureController
from gesture.features import extract_features
from gesture.hand_tracker import HandTracker
from gesture.mouse import VK_F8, VK_F9, CursorDriver, Mouse
from gesture.steady import SteadyGesture
from gesture.ui import draw_hud

WINDOW = "Hand Gesture Mouse"


class DryRunMouse(Mouse):
    """Same as Mouse but nothing moves or clicks; actions are printed instead."""

    def __init__(self):
        super().__init__()
        self._pos = tuple(v // 2 for v in self.screen_size())

    def position(self):
        return self._pos

    def set_position(self, x, y):
        self._pos = (int(x), int(y))

    def press(self, button):
        print(f"[dry run] press {button}")

    def release(self, button):
        print(f"[dry run] release {button}")

    def wheel(self, delta):
        pass


def parse_args(argv):
    p = argparse.ArgumentParser(description="Control the mouse with your hand.")
    p.add_argument("--dry-run", action="store_true", help="do not move or click the real mouse")
    p.add_argument("--no-preview", action="store_true", help="do not show the camera window")
    p.add_argument("--camera", type=int, default=None, help="camera number (default from config.json)")
    p.add_argument("--hand", choices=["Any", "Right", "Left"], default=None)
    p.add_argument("--camera-settings", action="store_true",
                   help="open the webcam driver's settings window (turn off 'low light' frame rate drops)")
    p.add_argument("--model", default=str(GESTURE_MODEL_PATH), help="trained gesture model file")
    p.add_argument("--max-seconds", type=float, default=0.0, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config()
    if args.camera is not None:
        cfg.camera_index = args.camera
    if args.hand:
        cfg.hand = args.hand
    show = cfg.show_preview and not args.no_preview

    try:
        classifier = GestureClassifier.load(args.model)
        tracker = HandTracker(HAND_MODEL_PATH, cfg.hand, min_confidence=cfg.detect_confidence)
        cam = Camera(cfg.camera_index, cfg.camera_width, cfg.camera_height, cfg.camera_fps,
                     exposure=cfg.camera_exposure, auto_brighten=cfg.auto_brighten)
    except (FileNotFoundError, ValueError, CameraError) as exc:
        print(f"\nCannot start: {exc}")
        return 1
    if args.camera_settings:
        cam.open_driver_settings()

    mouse = DryRunMouse() if args.dry_run else Mouse()
    screen = mouse.screen_size()
    cursor = CursorDriver(mouse, threaded=not args.dry_run, tau=cfg.cursor_tau_ms / 1000.0)
    controller = GestureController(mouse, cursor, cfg, screen, aspect=cam.width / cam.height)
    steady = SteadyGesture(TemporalSmoother(classifier.classes, cfg.smoothing_frames, cfg.confidence_threshold),
                           cfg.hand_lost_grace_ms)

    print(f"Model: {classifier.best_name or 'loaded'}   Camera: {cam.width}x{cam.height}   "
          f"Screen: {screen[0]}x{screen[1]}   {'DRY RUN' if args.dry_run else 'LIVE'}")
    print("Hotkeys: F8 pause/resume, F9 quit" + ("  (or Q in the camera window)" if show else ""))

    if show:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(WINDOW, max(screen[0] - cam.width - 20, 0), max(screen[1] - cam.height - 90, 0))
        if cfg.preview_topmost:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)

    cursor.start()
    last_id, fps, last_done, f8_was_down = 0, 0.0, None, False
    started = time.perf_counter()
    stalled_since = None
    try:
        while True:
            item = cam.read(last_id, timeout=0.25)
            if item is None:
                # Camera is quiet: treat it as "no hand" so a held drag times out, and keep F9 alive.
                now = time.perf_counter()
                steady.reset()
                controller.update(now, None, None)
                if mouse.key_down(VK_F9):
                    break
                stalled_since = stalled_since or now
                if now - stalled_since > 5.0:
                    print("\nNo pictures from the camera for 5 seconds. Stopping.")
                    return 1
                continue
            stalled_since = None
            last_id, frame, t_cap = item

            result = tracker.process(frame, int(t_cap * 1000))
            cam.hand_seen(None if result is None else result.landmarks)    # set the light for the hand
            proba, anchor = None, None
            if result is not None and result.new_hand:
                controller.new_hand()
                steady.reset()
            if result is not None:
                proba = classifier.predict_proba(extract_features(result.landmarks, result.label))
                anchor = result.anchor
            label, conf, anchor = steady.update(t_cap, proba, anchor)
            info = controller.update(t_cap, label, anchor)
            now = time.perf_counter()
            latency_ms = (now - t_cap) * 1000.0
            if last_done is not None and now > last_done:
                inst = 1.0 / (now - last_done)
                fps = inst if fps == 0.0 else 0.9 * fps + 0.1 * inst
            last_done = now

            if mouse.key_down(VK_F9):
                break
            f8_down = mouse.key_down(VK_F8)
            if f8_down and not f8_was_down:
                controller.enabled = not controller.enabled
                steady.reset()
            f8_was_down = f8_down

            if show:
                draw_hud(frame, result, label, conf, info["state"], fps, cam.fps, latency_ms,
                         controller.enabled, args.dry_run, cam.brightness,
                         wrong_hand_hint(tracker.ignored, cfg.hand), cam.white, cam.palm)
                cv2.imshow(WINDOW, frame)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
            if args.max_seconds and now - started > args.max_seconds:
                print(f"Processed at {fps:.1f} FPS (camera {cam.fps:.1f}), latency {latency_ms:.1f} ms")
                break
    except (KeyboardInterrupt, CameraError) as exc:
        if isinstance(exc, CameraError):
            print(f"\n{exc}")
            return 1
    finally:
        controller.release_all()
        cursor.stop()
        cam.close()
        tracker.close()
        cv2.destroyAllWindows()
    print("Stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
