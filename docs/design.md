# Design notes

## What we wanted
Use the hand instead of the mouse. A webcam watches the hand, a model trained on the user's own gestures turns poses
into mouse actions, and it has to feel real time: little lag, little jitter. It is also the final project of the AI and
Cloud Applications course, so it needs a trained model and a Streamlit part.

Goals:
- everyday mouse use: move, left click, double click, right click, drag, scroll
- camera-limited FPS (about 30), no queue of old frames
- the user trains the model on their own hand in a few minutes
- runs on Windows 11 with Python 3.13, from VS Code or Visual Studio
- training produces the numbers for the report (accuracy, confusion matrix, model comparison)

Not goals: the precision of a real mouse, mouse control from the cloud (a server cannot move your mouse),
middle click and keyboard input.

Things that would make it a failure even if it works: clicks while the hand only rests or changes pose, the cursor
drifting when a click starts, visible lag.

## Options
1. MediaPipe landmarks and a small trained classifier. Fast, needs little data, fits the course. Chosen.
2. Rules on the landmark geometry only. Fast, but nothing is trained.
3. A CNN on the camera pictures. Needs thousands of pictures and is about ten times slower.

## Pipeline
camera thread -> MediaPipe hand landmarks -> 63 normalised features -> classifier -> gesture logic -> Win32 mouse.
The cursor position comes from a smoothed hand landmark, not from the classifier.

| Mouse function | Gesture |
|---|---|
| Move | index finger up, the cursor follows the hand |
| Left click | OK sign (twice quickly = double click) |
| Right click | rock-on (index and little finger up) |
| Drag | fist holds the left button, open hand releases |
| Scroll | peace sign, hand up or down |
| Pause | open hand, the cursor freezes |
| Neutral | any other pose, nothing happens |

The first version used a thumb-index pinch for left click and a thumb-middle pinch for right click. They looked almost
the same to the model, so the gestures were replaced by the signs above.

Speed: the camera thread keeps the newest frame only, 640x480 MJPG, `SendInput` through ctypes, a One Euro filter, a
125 Hz cursor thread, and 3 agreeing frames before a click or drag.

The right hand is the default and the left hand is a setting (the features are mirrored). Movement is relative: the open
hand lifts the "mouse", so the cursor does not jump when the hand comes back. Streamlit is a local control center; the
controller itself is an OpenCV window.
