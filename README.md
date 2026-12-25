# Hand Gesture Mouse

Control the Windows cursor with your hand instead of a mouse. A webcam finds 21 points on your hand, a model trained on
your own gestures recognises the pose, and the pose becomes a mouse action in real time.

Final project for the AI and Cloud Applications course. Python, MediaPipe, scikit-learn, Streamlit.

## Gestures

| Mouse function | Gesture |
|---|---|
| Move | number one (index finger up), the cursor follows the hand |
| Left click, double click | OK sign (twice quickly for a double click) |
| Right click | rock-on (index and little finger up) |
| Drag, select | fist holds the left button, open the hand to drop |
| Scroll | peace sign, move the hand up or down |
| Pause | open hand, the cursor freezes (like lifting a mouse) |
| Neutral | anything else, nothing happens |

The pictures are in [docs/gestures.png](docs/gestures.png). Use your right hand; if you are left-handed set `hand` to
`Left` in `config.json`. The other hand can rest in the picture, it is ignored.

## Running it

You need Windows 10/11, Python 3.10 or newer and a webcam. Install the packages once:

```
pip install -r requirements.txt
python download_model.py
```

Then, in this order (each step also has a `.bat` file you can double-click):

```
python check_camera.py              # 12 second check of light and camera
python collect_data.py              # record your gestures, about 3 minutes
python train_model.py               # train and compare the models
python run_controller.py --dry-run  # try it, the mouse does not move
python run_controller.py            # use it
python -m streamlit run app.py      # Streamlit control center
```

`setup.bat` does the install, and `0_check_camera.bat` to `5_control_center.bat` run the steps above.
While the program runs, F8 pauses and resumes and F9 quits, from any window.
How to record the gestures is explained in [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md).

In Visual Studio Code, open the folder and pick a configuration under Run and Debug (make sure the Python interpreter
is the one with the packages installed). In Visual Studio open `HandGestureMouse.sln`, see
[RUN_IN_VISUAL_STUDIO.md](RUN_IN_VISUAL_STUDIO.md).

## How it works

```
webcam (own thread, newest frame only)
  -> MediaPipe hand landmarks (21 points)
  -> 63 features (hand shape only, independent of position, distance and which hand)
  -> classifier (MLP, SVM or random forest, the best fast one is kept)
  -> average over 3 frames
  -> gesture logic (click, double click, drag, scroll, pause)
  -> cursor thread (125 Hz, One Euro filter) -> Windows mouse (SendInput)
```

A few choices that make it feel like a mouse:

- The cursor moves by how far the hand moves, not to where it points. The open hand lifts the "mouse", so you never
  have to leave the picture to reach a screen corner.
- A One Euro filter removes jitter when the hand is slow and adds almost no delay when it is fast. A 125 Hz thread
  glides the cursor between the roughly 30 camera positions per second.
- A click lands where the cursor was about 120 ms before the pinch was recognised, because the hand drifts while
  you pinch.
- Neutral is a trained class, a click needs 3 agreeing frames and fires once per pinch, and one odd frame does not
  drop a drag.
- The mouse is moved with `SendInput` through ctypes, because PyAutoGUI waits 0.1 s after every call.
- If the hand disappears during a drag the button is released after 0.4 s, and all buttons are released on exit.

On the development laptop the camera gives about 30 FPS and the software keeps up with it (about 13 ms per frame
while searching for a hand, a little more while tracking one). The preview window shows your own FPS and latency. The
camera is the speed limit, and a real mouse is still more precise than a webcam.

## Settings

Edit `config.json` or use the Settings tab of the Streamlit app.

| Setting | What it is for |
|---|---|
| `sensitivity`, `active_area` | cursor too slow or too fast for your arm |
| `smooth_min_cutoff` (lower) | cursor shakes while the hand is still |
| `smooth_beta` (higher) | cursor lags when the hand moves fast |
| `cursor_tau_ms` | cursor looks steppy (raise) or floaty (lower, 0 = off) |
| `confidence_threshold` (higher) | wrong clicks, the model has to be surer |
| `click_lookback_ms` | clicks land a little off the target |
| `drag_release_frames` (higher) | a drag drops by itself |
| `hand` | `Right` (default), `Left` or `Any` |
| `hand_lost_grace_ms` | how long the hand may vanish before it counts as lost (default 180) |
| `auto_brighten` | adjusts to the light by itself (default on) |
| `detect_confidence` (lower) | hand is lost too often (default 0.35, lower may see hands that are not there) |
| `scroll_speed`, `scroll_invert` | scrolling too fast or in the wrong direction |

## Troubleshooting

- "Could not open camera": close other programs that use the webcam, or try `--camera 1`.
- Low FPS (under 25): usually the light. Webcams lengthen the exposure in a dim room and drop from 30 to 15-20 FPS.
  Turn on a lamp. In a bright room you can set `camera_exposure` to `-5` to lock the exposure, but in a dim room the
  picture then turns almost black. `python run_controller.py --camera-settings` opens the driver's own settings.
- Dark picture or hand not found: run `0_check_camera.bat`, it measures the light and how often the hand is found and
  tells you what to change. A lamp in front of you works better than any software, and `detect_confidence` 0.25 can help.
- The window says LIGHT BEHIND YOU or TOO BRIGHT: close the curtain or move the lamp so it shines on your hand.
- The window says LEFT hand ignored: you are showing the other hand, or change `hand`.
- A gesture is often wrong: re-record it with `python collect_data.py --only <name>` and train again.
- Clicks do nothing in a window that runs as Administrator: start the terminal as Administrator too.
- Nothing happens: F8 may have paused it (the camera window has a red border). F9 quits.

## Project layout

```
app.py, check_camera.py, collect_data.py, train_model.py, run_controller.py, download_model.py
config.json         settings
gesture/            camera, tracker, features, classifier, filters, mouse, controller, drawing
tests/              pytest tests, no camera needed (169 tests)
data/               gestures.csv (your samples), first_attempt/ (the first recording)
models/             hand_landmarker.task, gesture_model.joblib, labels.txt, metrics.json, confusion_matrix.png
assets/gestures/    gesture pictures (made by tools/make_gesture_icons.py)
tools/              record_test_clip.py, reproduce_numbers.py, evaluate_new_person.py, make_gesture_icons.py
docs/               design.md, TRAINING_GUIDE.md, gestures.png
notebooks/          the Colab notebook
```

Run the tests with `python -m pytest`.

### Numbers in the report

`python tools/reproduce_numbers.py` takes about a minute, writes nothing, and prints the dataset counts, the model
comparison, the biggest confusions and the result of the first recording, using `data/gestures.csv` and
`data/first_attempt/`. `models/labels.txt` lists the gesture labels in the order the model uses them. FPS and
millisecond figures depend on the computer; the preview window of `run_controller.py` shows them.

### Testing on another person

The model was trained on one person's hand, so its accuracy is only known for that hand. To test a second
person, they record their gestures with `collect_data.py` on their own copy of the project (50 samples per
gesture are enough) and send you their `data/gestures.csv`. Then:

```
python tools/evaluate_new_person.py path/to/their/gestures.csv
```

It does not train anything. The saved model only predicts, and the script prints the accuracy, the share of each
gesture that was recognised and the biggest confusions.

## Streamlit and the cloud

The mouse needs your webcam and your computer, so `run_controller.py` only runs locally. What can be deployed is the
Streamlit app: the gesture guide, the data and training results, and a Try a photo tab that recognises the gesture in
a picture.

To deploy it on Streamlit Community Cloud, push the project to GitHub (including `models/hand_landmarker.task`,
`models/gesture_model.joblib` and `data/gestures.csv`), pick the repository, branch `main` and file `app.py`, and
choose Python 3.13. `requirements.txt` pins the versions the model was made with, and `packages.txt` installs the
graphics libraries MediaPipe needs on Linux. The start buttons and the delete button are switched off there.

## Limitations and privacy

- The model was trained and tested on one person's hand and one webcam, so it will work worse for other hands until
  it is retrained. That takes a few minutes.
- Tracking gets worse in very dim rooms, with strong light behind you and with very fast movement.
- Mouse control works on Windows only. The web page can recognise gestures in a photo but cannot move a visitor's cursor.
- Holding a hand in the air for a long time is tiring.
- Everything runs on your computer. No picture or video is saved or sent anywhere. Only the 63 numbers of each
  recorded sample are stored in `data/gestures.csv`.
