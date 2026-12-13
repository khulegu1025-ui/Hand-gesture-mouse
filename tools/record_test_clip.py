"""Record a short test video of your hand in hard places, to compare hand-finding methods.

    python tools/record_test_clip.py

About one minute. The pictures are saved only on this computer, in test_clips/ (they show you,
so delete the folder when you no longer need it).
"""
from __future__ import annotations

import json
import sys
import textwrap
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gesture.camera import Camera, CameraError  # noqa: E402
from gesture.config import load_config  # noqa: E402
from gesture.enhance import AutoBrightness  # noqa: E402
from gesture.ui import draw_panel, draw_progress  # noqa: E402

SEGMENTS = [
    ("wall", "Hand in front of the WALL. Change signs and move slowly."),
    ("shirt", "Hand in front of your SHIRT (chest). Change signs and move slowly."),
    ("face", "Hand in front of your FACE. Change signs slowly."),
    ("fast", "Move your hand FAST: left, right, up, down."),
    ("far", "Stretch your arm: hand FAR away, and near the picture edges."),
    ("empty", "NO HANDS. Put both hands down. Move your head and body."),
]
READY_SECONDS = 4.0
RECORD_SECONDS = 6.0
WINDOW = "Hand finding test"


def main() -> int:
    cfg = load_config()
    try:
        cam = Camera(cfg.camera_index, cfg.camera_width, cfg.camera_height, cfg.camera_fps,
                     exposure=cfg.camera_exposure, auto_brighten=True)
    except CameraError as exc:
        print(f"\nCannot start: {exc}")
        return 1
    cam.enhancer.enabled = False            # keep the pictures raw (the webcam brightness lift still works)
    preview = AutoBrightness()
    out = ROOT / "test_clips" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    meta: list[dict] = []
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
    last_id = 0
    try:
        for number, (name, text) in enumerate(SEGMENTS, 1):
            phase, start, count = "ready", time.perf_counter(), 0
            while True:
                item = cam.read(last_id, 0.5)
                if item is None:
                    continue
                last_id, frame, t_cap = item
                elapsed = time.perf_counter() - start
                if phase == "ready" and elapsed >= READY_SECONDS:
                    phase, start, elapsed = "record", time.perf_counter(), 0.0
                if phase == "record":
                    if elapsed >= RECORD_SECONDS:
                        break
                    file = f"{number}_{name}_{count:04d}.jpg"
                    cv2.imwrite(str(out / file), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    meta.append({"file": file, "segment": name, "t": t_cap})
                    count += 1
                shown = preview(frame).copy()
                lines = [(f"Part {number} of {len(SEGMENTS)}", 0.55, (200, 200, 200))]
                lines += [(ln, 0.65, (0, 255, 255)) for ln in textwrap.wrap(text, 46)]
                if phase == "ready":
                    lines.append((f"Get ready...  {max(READY_SECONDS - elapsed, 0):.0f}", 0.8, (0, 220, 255)))
                else:
                    lines.append(("RECORDING", 0.8, (80, 80, 255)))
                draw_panel(shown, lines)
                draw_progress(shown, elapsed / (READY_SECONDS if phase == "ready" else RECORD_SECONDS))
                cv2.imshow(WINDOW, shown)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                    print("Stopped early.")
                    return 1
            print(f"  {name}: {count} pictures")
    finally:
        (out / "meta.json").write_text(json.dumps({"lift": cam.hardware_lift, "frames": meta}), encoding="utf-8")
        cam.close()
        cv2.destroyAllWindows()
    print(f"Saved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
