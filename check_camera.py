"""Check your camera and lighting before recording or using the mouse (about 12 seconds).

    python check_camera.py

Show your open hand to the camera and move it around slowly. The window shows what the program
sees (after brightening). At the end you get advice in plain words.
"""
from __future__ import annotations

import sys
import time

import cv2

from gesture.advice import camera_verdict
from gesture.camera import Camera, CameraError
from gesture.config import HAND_MODEL_PATH, load_config
from gesture.hand_tracker import HandTracker
from gesture.ui import draw_skeleton, _text

WINDOW = "Camera check"
SECONDS = 12.0


def main() -> int:
    cfg = load_config()
    try:
        tracker = HandTracker(HAND_MODEL_PATH, "Any", min_confidence=cfg.detect_confidence)
        cam = Camera(cfg.camera_index, cfg.camera_width, cfg.camera_height, cfg.camera_fps,
                     exposure=cfg.camera_exposure, auto_brighten=cfg.auto_brighten)
    except (FileNotFoundError, CameraError) as exc:
        print(f"\nCannot start: {exc}")
        return 1

    print(f"Camera check for {SECONDS:.0f} seconds. Show your open hand and move it slowly.")
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    frames = seen = 0
    levels: list[float] = []
    whites: list[float] = []
    start = time.perf_counter()
    last_id = 0
    try:
        while time.perf_counter() - start < SECONDS:
            item = cam.read(last_id, 0.5)
            if item is None:
                continue
            last_id, frame, t_cap = item
            result = tracker.process(frame, int(t_cap * 1000))
            cam.hand_seen(None if result is None else result.landmarks)
            frames += 1
            seen += result is not None
            levels.append(cam.brightness)
            whites.append(cam.white)
            if result is not None:
                draw_skeleton(frame, result.landmarks, (80, 220, 80))
            left = SECONDS - (time.perf_counter() - start)
            _text(frame, "HAND FOUND" if result is not None else "no hand found", (10, 30), 0.8,
                  (80, 220, 80) if result is not None else (80, 80, 255), 2)
            _text(frame, f"light {cam.brightness:3.0f}/255   camera {cam.fps:4.1f} FPS   {left:3.0f} s left",
                  (10, frame.shape[0] - 14), 0.55)
            cv2.imshow(WINDOW, frame)
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                break
        fps = cam.fps
    except (KeyboardInterrupt, CameraError) as exc:
        if isinstance(exc, CameraError):
            print(f"\n{exc}")
        fps = cam.fps
    finally:
        cam.close()
        tracker.close()
        cv2.destroyAllWindows()

    if frames < 10:
        print("The camera gave almost no pictures. Close other apps that use the webcam and try again.")
        return 1
    levels.sort()
    brightness = levels[len(levels) // 2]
    rate = seen / frames
    whites.sort()
    status, tips = camera_verdict(brightness, fps, rate, whites[len(whites) // 2])
    print(f"\nLight: {brightness:.0f}/255   Camera speed: {fps:.0f} FPS   "
          f"Hand found in {rate * 100:.0f}% of the pictures")
    print(f"Result: {status}")
    for tip in tips:
        print(f"  - {tip}")
    if status == "GOOD":
        print("Everything looks good. Next: record your gestures (1_record_gestures.bat).")
    else:
        print("\nFix this first, then run check_camera.py again before you record anything.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
