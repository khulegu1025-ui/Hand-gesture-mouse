# Hand Gesture Mouse

Control the Windows cursor with your hand instead of a physical mouse. A webcam finds 21 points on your hand,
a small neural network **you train on your own gestures** recognises the pose, and the pose becomes a mouse action,
in real time.

> AI and Cloud Applications, final project ("Hand Gesture Controller"). Python, MediaPipe, scikit-learn, Streamlit.

| Mouse function | Gesture |
|---|---|
| Move | ☝️ number one (index finger up), cursor follows your hand |
| Left click / double click | 👌 OK sign (twice quickly = double click) |
| Right click | 🤘 rock-on (index + little finger up) |
| Drag / select | ✊ fist holds the left button, open the hand to drop |
| Scroll | ✌️ peace sign, hand up/down scrolls |
| Pause (lift the "mouse") | 🖐️ open hand, cursor freezes |
| Neutral | 👋 any other pose, does nothing (prevents accidents) |

Pictures of all seven: [docs/gestures.png](docs/gestures.png)

Use your **right hand** (left-handed: set `hand` to `Left`). Your other hand can rest in the picture; it is ignored.

## Quick start

Python 3.10+ on Windows 10/11 and a webcam. Packages are listed in `requirements.txt`.

| Step | Double-click | or run |
|---|---|---|
| Setup (once) | `setup.bat` | `pip install -r requirements.txt` then `python download_model.py` |
| 0. Check camera and light (12 s) | `0_check_camera.bat` | `python check_camera.py` |
| 1. Record your gestures (about 3 min) | `1_record_gestures.bat` | `python collect_data.py` |
| 2. Train | `2_train_model.bat` | `python train_model.py` |
| 3. Safe test (mouse does not move) | `3_test_dry_run.bat` | `python run_controller.py --dry-run` |
| 4. Use it | `4_run_hand_mouse.bat` | `python run_controller.py` |
| Control center (Streamlit) | `5_control_center.bat` | `python -m streamlit run app.py` |

**Full instructions for the gestures and recording: [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md).**

Hotkeys while it runs: **F8** pause/resume, **F9** quit (work from any window).

### In Visual Studio Code
Open the folder, then **Run and Debug** and pick one of the numbered configurations
(0 Check camera, 1 Record, 2 Train, 3 Dry run, 4 Live, 5 Streamlit). Choose the Python interpreter that has the packages
(`Ctrl+Shift+P`, *Python: Select Interpreter*).

### In Visual Studio
Open `HandGestureMouse.sln`. See [RUN_IN_VISUAL_STUDIO.md](RUN_IN_VISUAL_STUDIO.md).

## How it works

```
Webcam (own thread, newest frame only)
  -> MediaPipe Hand Landmarker: 21 points per frame
  -> features: 63 numbers (hand shape only: independent of position, distance, left/right hand)
  -> trained classifier (MLP / SVM / Random Forest, best fast one kept)
  -> temporal vote over 3 frames
  -> gesture state machine (click, double click, drag, scroll, pause)
  -> cursor driver (125 Hz glide, One Euro filter)  -> Windows mouse (SendInput)
```

Why it feels like a mouse:

- **Relative with clutch.** The cursor moves by how far your hand moves, like a mouse. Open palm lifts the "mouse",
  so reaching a screen corner never needs you to leave the camera's view.
- **Steady and quick.** A One Euro filter removes tracking jitter when the hand is slow and adds almost no delay when it is fast.
  A 125 Hz glide stage makes the cursor move smoothly between the ~30 camera positions per second.
- **Clicks hit what you aimed at.** A click lands where the cursor was about 120 ms *before* the pinch was recognised
  (the hand always drifts a little while pinching). The cursor is frozen during a pinch.
- **No accidental clicks.** Neutral is a trained class, a click needs 3 agreeing frames, a click fires once per pinch,
  and a fist is not dropped by a single odd frame.
- **Fast.** Camera thread keeps only the newest frame; mouse via Win32 `SendInput` (not PyAutoGUI, which waits 0.1 s per call);
  both hands are looked at so a resting hand cannot take over (this costs about 10 ms per frame, still 30 FPS).
- **Safe.** If the hand disappears while dragging, the button is released after 0.4 s. All buttons are released on exit.

Measured on the development laptop: the camera delivers about 30 FPS, the whole program keeps up with it, and
the software adds about 13 ms per frame while it is searching for a hand. Tracking a hand costs somewhat more
(the window shows live FPS and latency, so you can see your own numbers). Webcams are limited to about 30 FPS
in most rooms, so the camera, not this program, is the speed limit. A physical mouse is still more precise
than a webcam can be.

## Settings

Edit `config.json` or use the **Settings** tab in the Streamlit app. The useful ones:

| Setting | Problem it fixes |
|---|---|
| `sensitivity`, `active_area` | Cursor too slow or too fast for your arm |
| `smooth_min_cutoff` (lower) | Cursor shakes when the hand is still |
| `smooth_beta` (higher) | Cursor lags when the hand moves fast |
| `cursor_tau_ms` | Cursor looks steppy (raise) or floaty (lower, 0 = off) |
| `confidence_threshold` (higher) | Wrong clicks; the model is asked to be surer |
| `click_lookback_ms` | Clicks land a little off the target |
| `drag_release_frames` (higher) | Drag drops by itself |
| `hand` | Your mouse hand: `Right` (default) or `Left`. The other hand never takes over. `Any` accepts either |
| `hand_lost_grace_ms` | How long the hand may vanish before it counts as gone (default 180). Raise it if the gesture keeps dropping |
| `auto_brighten` | Adjusts to the light by itself (default on): brightens a dark picture, restores a washed-out one, and sets the webcam's brightness for your hand |
| `detect_confidence` (lower) | Hand is lost too often (default 0.35; lower finds more, but may see hands that are not there) |
| `scroll_speed`, `scroll_invert` | Scroll too fast / wrong direction |

## Troubleshooting

| Symptom | Try |
|---|---|
| "Could not open camera" | Close other apps using the webcam, or `--camera 1` |
| Low FPS (under 25; the window says LOW CAMERA FPS) | **Light.** Webcams lengthen exposure in dim rooms and fall from 30 to 15-20 FPS. Turn on a lamp or face a window. Also: plug in the laptop, close other programs. In a **bright** room only you can set `camera_exposure` to `-5` in `config.json` (locks the exposure: steady FPS, but in a dim room the picture turns almost black), or run `python run_controller.py --camera-settings` and switch off the driver's low-light / dynamic frame rate options |
| Picture is dark or too bright / hand not found | Run `0_check_camera.bat`: it measures light, FPS and how often the hand is found, and tells you what to fix. The program already adjusts by itself (webcam brightness for your hand + contrast and brightness correction, restored on exit), but real light is much better: a **lamp in front of you**, no window or lamp behind you. Also try `detect_confidence` 0.25 |
| Window says LIGHT BEHIND YOU or TOO BRIGHT | Close the curtain, turn your chair, or move the lamp so it shines on your hand and not into the camera |
| Window says LEFT hand ignored | You are showing your other hand. Use the mouse hand, or change `hand` |
| Gesture often wrong | Re-record that gesture with `--only` and train again; add more neutral samples |
| Clicks do nothing in an Administrator window | Windows blocks it. Start the terminal / VS Code as Administrator |
| Nothing happens | Press **F8**: control may be paused (red border on the camera window) |
| Hands-free emergency stop | **F9**, or close the console window |

## Project layout

```
check_camera.py     12-second check of light, FPS and hand detection, with advice
collect_data.py     record gestures (guided or manual)
train_model.py      train + compare models, save metrics
run_controller.py   the real-time hand mouse (OpenCV window)
app.py              Streamlit control center
download_model.py   download MediaPipe's hand model (once)
config.json         settings
gesture/            camera, tracker, features, classifier, filters, mouse, controller, UI
tests/              automated tests (python -m pytest)
data/gestures.csv   your recorded samples (created when you record); data/first_attempt/ holds the first recording
models/             hand_landmarker.task, gesture_model.joblib, labels.txt, metrics.json, confusion_matrix.png
assets/gestures/    the gesture pictures (made by tools/make_gesture_icons.py)
tools/record_test_clip.py  records a 1-minute test video of your hand (saved in test_clips/)
tools/reproduce_numbers.py  prints the numbers quoted in the report
docs/               design.md, TRAINING_GUIDE.md, gestures.png
```

Run the tests with `python -m pytest` (169 tests, no camera needed).

### Reproducing the numbers in the report

`python tools/reproduce_numbers.py` (about one minute, writes no files) prints the dataset counts, the model comparison,
the largest confusions and the result of the first recording, from `data/gestures.csv` and `data/first_attempt/`.
`models/labels.txt` lists the seven gesture labels in the order the model uses. Speed values (FPS, milliseconds)
depend on the computer and are shown in the preview window of `run_controller.py`.

## Streamlit and the cloud (course requirement)

Moving *your* mouse needs *your* webcam and *your* computer, so `run_controller.py` can only run locally.
What can be deployed is the Streamlit control center: guide, data and training results, and the **Try a photo** tab
(take a photo, see the recognised gesture and probabilities).

To deploy on Streamlit Community Cloud: push the project to GitHub (include `models/hand_landmarker.task`,
`models/gesture_model.joblib` and `data/gestures.csv`), sign in at share.streamlit.io, pick the repository, branch `main`
and file `app.py`, and choose Python 3.13 in the advanced settings. `requirements.txt` pins the library versions that
made the model and `packages.txt` installs the graphics libraries MediaPipe needs on Linux. The start buttons in the Run
tab and the delete button in the Data tab are switched off there automatically.

## Limitations

- The model was trained and tested on one person's hand and one webcam.
- Tracking gets worse in very dim rooms, against strong light from behind and with very fast movements.
- Mouse control works only on Windows. The web page recognises gestures in photos but cannot move a visitor's cursor.
- Holding the hand in the air becomes tiring after a long time.

## Ethics and privacy

- Everything runs on your computer. No picture or video is saved or sent anywhere; only the 63 numbers per sample
  of the gestures you choose to record are stored in `data/gestures.csv`.
- Accessibility: hands-free pointing can help people who cannot use a mouse comfortably. Misuse: a camera that is always on
  must be switched on by the user. This app shows a window while it runs and quits with F9.
- Bias: the model is trained on one person's hand, skin tone and lighting. It will work worse for other hands until retrained,
  which is why training is personal and takes minutes.
