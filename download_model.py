"""Download MediaPipe's hand landmark model (about 8 MB) into models/.

Run once:  python download_model.py
Source: Google's official MediaPipe model storage.
"""
import sys
import urllib.request

from gesture.config import HAND_MODEL_PATH

URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
       "hand_landmarker/float16/latest/hand_landmarker.task")
MIN_BYTES = 1_000_000


def main() -> int:
    if HAND_MODEL_PATH.exists() and HAND_MODEL_PATH.stat().st_size > MIN_BYTES:
        print(f"Already downloaded: {HAND_MODEL_PATH}")
        return 0
    HAND_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = HAND_MODEL_PATH.with_suffix(".part")
    print(f"Downloading {URL}")
    try:
        urllib.request.urlretrieve(URL, tmp)
    except OSError as exc:
        print(f"Download failed: {exc}\nCheck your internet connection and run this again.")
        return 1
    if tmp.stat().st_size < MIN_BYTES:
        tmp.unlink()
        print("Download looks incomplete. Run this again.")
        return 1
    tmp.replace(HAND_MODEL_PATH)
    print(f"Saved {HAND_MODEL_PATH} ({HAND_MODEL_PATH.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
