# Hand Gesture Mouse — Design (approved)

## Intent
Replace the physical mouse with the user's hand. A webcam watches the hand; a model the
user trains on their own gestures turns poses into mouse actions in real time, with as
little lag and jitter as possible. It is also the AI course final project (course PDF,
Final Project Suggestion #8 "Hand Gesture Controller"), so it needs a real trained model,
a Streamlit part, and later a report and slides.

## Goals
- Full everyday mouse use by hand: move, left click, double click, right click,
  drag/select, scroll.
- Real-time: camera-limited FPS (usually 30), no queue lag, live FPS/latency counter.
- User trains the model on their own hand in about 5 minutes.
- Runs from VS Code on Windows 11 with Python 3.13.
- Training and evaluation produce report-ready numbers (accuracy, confusion matrix,
  model comparison).

## Non-goals
- Pixel-perfect precision of a physical mouse (webcam tracking has limits).
- Cloud-hosted mouse control (a server cannot move the user's mouse).
- Middle click, back/forward, keyboard input (a new pose can be trained later).
- Report and slides in this phase (they need the user's real results).

## Anti-goals (failure even if it "works")
- Accidental clicks while the hand just rests or moves between poses.
- Cursor drifting when a pinch starts.
- Visible lag or stutter.

## Constraints
- Python 3.13.7. Installed: mediapipe 0.10.35 (Tasks API only, no bundled model),
  opencv, numpy, scikit-learn, pyautogui, matplotlib, pandas. Missing: streamlit.
- Screen 1920x1200. Windows 11.
- Download `hand_landmarker.task` (~8 MB, Google MediaPipe storage) and install
  Streamlit: approved by the user.

## Approaches considered
1. **MediaPipe 21 landmarks + small trained classifier (chosen).** Fast, personal,
   needs little data, fits the course (supervised learning, neural network).
2. Rules on landmark geometry only. Fast but no training; fails "I train it".
3. CNN on raw camera images. Needs thousands of images, ~10x slower; hurts FPS.

## Decisions (user-approved)
Pipeline: camera thread -> MediaPipe HandLandmarker -> normalized 63 features ->
MLP classifier -> gesture state machine -> Win32 mouse. Cursor position comes from a
smoothed landmark, not from the classifier.

| Mouse function | Gesture |
|---|---|
| Move | index finger up; cursor follows hand |
| Left click | thumb + index pinch (two quick pinches = double click) |
| Right click | thumb + middle-finger pinch |
| Drag / select | fist holds left button; open hand releases |
| Scroll | two fingers up; hand up/down scrolls |
| Pause | open palm; cursor freezes (lifting the mouse) |
| Neutral | any other pose; does nothing |

Speed: camera thread (latest frame only), 640x480 MJPG, Win32 SendInput via ctypes,
One Euro filter, cursor freeze on pinch start, 2-3 frame agreement before click/drag.
Streamlit = local control center (train, metrics, confusion matrix, try-a-photo);
controller itself is an OpenCV window app.

## My calls (not asked, correct if wrong)
- Right hand default; left hand via a config switch (features mirrored).
- Model comparison: MLP vs SVM vs Random Forest; best by validation accuracy is saved.
- Settings live in `config.json` (sensitivity, smoothing, thresholds, active area).
- Cursor movement is relative-with-clutch: open palm lifts the "mouse", so the cursor
  does not jump when the hand re-enters.

## Left to the builder
File layout, exact filter constants, calibration UX, packaging of the Streamlit app.
