# Hand Gesture Mouse Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (native, in-session). Steps use checkbox syntax.

**Goal:** Real-time hand-gesture mouse for Windows: MediaPipe landmarks -> user-trained classifier -> smoothed Win32 mouse control, plus Streamlit control center.

**Architecture:** Camera thread (latest frame) -> `HandTracker` -> `features.extract_features` (63 floats) -> `GestureClassifier` (sklearn) -> `TemporalSmoother` -> `GestureController` state machine -> `CursorDriver` (125 Hz smoothing thread) -> `Mouse` (ctypes SendInput). Streamlit `app.py` trains, evaluates, tunes settings, launches the OpenCV apps.

**Tech Stack:** Python 3.13, mediapipe 0.10.35 (Tasks API), opencv-python, numpy, scikit-learn, joblib, pandas, matplotlib, streamlit, pytest.

**Spec:** `docs/design.md`

## Global Constraints
- Root: `C:\others\115-1 AI Final`. Runs from VS Code on Windows 11, Python 3.13.
- Gestures (exact labels): `move, left_click, right_click, drag, scroll, pause, neutral`.
- Mapping: move=index up; left_click=thumb+index pinch (two quick = double click); right_click=thumb+middle pinch; drag=fist (hold left button, open to release); scroll=two fingers up, hand up/down; pause=open palm (cursor freezes); neutral=anything else, no action.
- Cursor = relative-with-clutch: every re-entry into move/drag re-anchors, so no jumps.
- Cursor anchor = mean of landmarks 5 and 9; One Euro filter; click-back lookback; edge-triggered clicks.
- Camera 640x480 MJPG, latest-frame-only thread; mouse via ctypes SendInput/SetCursorPos, never PyAutoGUI.
- Failsafe: global hotkeys F8 (toggle control) and F9 (quit); all buttons released on exit.
- Model file `models/hand_landmarker.task` downloaded from Google MediaPipe storage (approved).

## Review Focus
- Hand leaves view while dragging -> button released after `hand_lost_timeout_ms` (Task 6 test).
- Crash/quit while a button is held -> `release_all()` runs (Task 6 test).
- A gesture has no/too few samples, or only one class -> clear `ValueError`, no crash (Task 4 test).
- Cursor target beyond screen edges -> clamped inside screen (Task 6 test).
- Missing camera / missing model file -> readable message, exit code 1 (Task 7 manual check).

---

### Task 1: Foundation (config, gesture list, model download)
**Files:** Create `requirements.txt`, `config.json`, `gesture/__init__.py`, `gesture/config.py`, `gesture/gestures.py`, `download_model.py`, `tests/test_config.py`.
**Produces:** `Config` dataclass (+ `load_config(path=None)`, `save_config(cfg, path=None)`); `GESTURES: list[str]`, `GESTURE_INFO: dict[str, dict]` (`title, how, mouse`), `ROOT: Path`.
- [ ] Test: defaults load when file missing; save/load round-trips; unknown keys ignored.
- [ ] Implement; run `download_model.py`; `pip install streamlit pytest joblib`.
- [ ] Verify: `pytest tests/test_config.py` passes; model file exists (~8 MB).

### Task 2: Features and dataset
**Files:** Create `gesture/features.py`, `gesture/dataset.py`, `tests/test_features.py`, `tests/test_dataset.py`.
**Produces:** `extract_features(lm: ndarray(21,3), label: str, hand: str="Right") -> ndarray(63,)`; `augment(X, copies, rng) -> ndarray`; `append_samples(path, gesture, group, feats)`, `load_dataset(path) -> (X, y, groups)`, `count_by_gesture(path) -> dict`, `delete_gesture(path, gesture)`.
- [ ] Tests: translation + scale invariance; left-hand mirroring equals right-hand features of mirrored points; wrist feature is zero; dataset round-trip and counts.
- [ ] Implement (wrist-subtract, divide by wrist->landmark 9 distance, x negated when hand label != "Right"; augment = small z-rotation, 0.9-1.1 scale, gaussian noise).

### Task 3: One Euro filter
**Files:** Create `gesture/filters.py`, `tests/test_filters.py`.
**Produces:** `OneEuro(min_cutoff, beta, d_cutoff=1.0)` with `__call__(x, t) -> float`, `reset()`; `OneEuro2D` same with tuples.
- [ ] Tests: constant stays constant; jitter std reduced >=3x at rest; fast ramp lag < 3 samples; first sample passes through.
- [ ] Implement standard algorithm.

### Task 4: Classifier and temporal smoothing
**Files:** Create `gesture/classifier.py`, `tests/test_classifier.py`.
**Produces:** `train_and_compare(X, y, groups, seed=42) -> TrainResult` (`best_name, pipeline, classes, table: list[dict], confusion: ndarray, report: str, grouped_split: bool`); `save_model(result, path)`; `GestureClassifier.load(path)`; `.predict_proba(feats) -> ndarray`; `.classes`; `TemporalSmoother(classes, window, threshold)` with `update(proba) -> (label, conf)`, `reset()`.
- [ ] Tests on synthetic clusters: >0.95 accuracy; ValueError if <2 classes or a class <10 samples; smoother returns `neutral` below threshold; smoother majority/mean over window.
- [ ] Implement MLP(64,32)/SVC/RF(100) with StandardScaler, grouped split, speed-aware best pick (single-sample latency <= 3 ms).

### Task 5: Mouse backend and cursor driver
**Files:** Create `gesture/mouse.py`, `tests/test_mouse.py`.
**Produces:** `Mouse` (`screen_size()`, `position()`, `set_position(x,y)`, `press(btn)`, `release(btn)`, `wheel(delta)`, `key_down(vk)`); `CursorDriver(mouse, threaded=True, rate_hz=125, tau=0.015)` with `set_target(x,y)`, `jump_to(x,y)`, `position`, `start()`, `stop()`.
- [ ] Tests: non-threaded driver moves immediately; threaded driver converges to target within 150 ms (fake mouse); real smoke: set/get position round-trip and restore.
- [ ] Implement with ctypes, DPI aware.

### Task 6: Gesture state machine
**Files:** Create `gesture/controller.py`, `tests/test_controller.py`.
**Produces:** `GestureController(mouse, cursor, cfg, aspect)` with `update(t, label|None, anchor|None) -> dict(state, cursor)`, `release_all()`, `enabled` property.
- [ ] Tests (fake mouse/cursor): pinch fires exactly one left click at lookback position; two pinches 300 ms apart = two clicks; right click; drag presses on enter, releases after 3 non-drag frames; hand lost > timeout releases drag; `release_all` releases; scroll up/down emits wheel with deadzone; pause/neutral/None never move or click; re-entering move re-anchors (no jump); clamped to screen.
- [ ] Implement per Global Constraints.

### Task 7: Camera, tracker, HUD, controller app
**Files:** Create `gesture/camera.py`, `gesture/hand_tracker.py`, `gesture/ui.py`, `run_controller.py`.
**Produces:** `Camera(index,w,h,fps)` (`read(last_id, timeout) -> (id, frame, t)|None`, `fps`, `close()`); `HandTracker(model_path, hand)` with `process(frame_bgr, ts_ms) -> HandResult|None` (`landmarks, label, score`); `draw_hud(...)`; CLI flags `--dry-run --no-preview --camera N`.
- [ ] Smoke: camera opens, measure fps; tracker runs on blank frame (no hand) and reports latency; `--dry-run` starts and quits with F9/q.
- [ ] Missing camera/model -> message + exit 1.

### Task 8: Data collection and training CLIs
**Files:** Create `collect_data.py`, `train_model.py`.
- [ ] Guided collection (countdown, rounds, per-gesture prompts), manual keys 1-7; samples only with hand present; group id per burst.
- [ ] `train_model.py`: loads CSV, trains, prints table, saves `models/gesture_model.joblib`, `models/metrics.json`, `models/confusion_matrix.png`.
- [ ] Verify with synthetic CSV end to end.

### Task 9: Streamlit control center
**Files:** Create `app.py`.
- [ ] Tabs: Guide, Dataset, Train, Settings, Try a photo, Launch. Verify with `streamlit run` headless startup and AppTest.

### Task 10: Docs and VS Code
**Files:** Create `README.md`, `.vscode/launch.json`, `docs/TRAINING_GUIDE.md`.
- [ ] Final verification: full pytest run, syntax check all entry points, end-to-end synthetic pipeline.
