"""Hand Gesture Mouse: Streamlit control center.

    python -m streamlit run app.py

Guide, recorded data, training and results, settings, a try-a-photo demo, and buttons that
start the real-time apps. The real-time mouse control itself (run_controller.py) needs your
own webcam and mouse, so it always runs on your computer, not in the cloud.
"""
from __future__ import annotations

import json
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import gesture.config as gc
from gesture.classifier import GestureClassifier, save_model, train_and_compare
from gesture.config import Config, load_config, save_config
from gesture.dataset import count_by_gesture, delete_gesture, load_dataset
from gesture.features import extract_features
from gesture.gestures import GESTURE_INFO, GESTURES
from gesture.hand_tracker import HandTracker
from gesture.reporting import confusion_figure, save_training_artifacts
from gesture.ui import COLORS, draw_skeleton

st.set_page_config(page_title="Hand Gesture Mouse", page_icon="🖐", layout="wide")

IS_WINDOWS = sys.platform == "win32"
RECOMMENDED_SAMPLES = 300

PIPELINE = """
digraph G {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontname="Helvetica"];
  cam [label="Webcam\\n(own thread, newest frame)"];
  mp  [label="MediaPipe\\n21 hand landmarks"];
  feat [label="Features\\n63 numbers, position\\nand size independent"];
  clf [label="Trained classifier\\n(MLP / SVM / Forest)"];
  smooth [label="Temporal vote\\n(3 frames)"];
  fsm [label="Gesture state machine\\nclick, drag, scroll"];
  cur [label="Cursor driver 125 Hz\\n+ One Euro filter"];
  os  [label="Windows mouse\\n(SendInput)", fillcolor="#e6f4ea"];
  cam -> mp -> feat -> clf -> smooth -> fsm -> cur -> os;
  mp -> fsm [label="hand position", style=dashed];
}
"""


@st.cache_resource
def get_tracker(model_path: str) -> HandTracker:
    return HandTracker(model_path, "Any", image_mode=True)


@st.cache_resource
def get_classifier(path: str, mtime: float) -> GestureClassifier:
    return GestureClassifier.load(path)


def load_metrics() -> dict | None:
    path = gc.MODEL_DIR / "metrics.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            return None
    return None


def render_metrics(m: dict) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Saved model", m["best_model"])
    c2.metric("Training samples", m["n_train"])
    c3.metric("Test samples (unseen recordings)" if m["grouped_split"] else "Test samples", m["n_test"])
    table = pd.DataFrame(m["table"]).rename(columns={
        "name": "Model", "accuracy": "Accuracy", "f1_macro": "F1 (macro)", "latency_ms": "ms / prediction"})
    st.dataframe(table, hide_index=True, use_container_width=True)
    if m.get("n_splits", 1) > 1:
        st.caption(f"Accuracy and F1 are the mean of {m['n_splits']} splits, each testing on whole recordings "
                   "the model did not train on. The matrix adds up all of those test samples.")
    left, right = st.columns([1, 1])
    with left:
        st.pyplot(confusion_figure(np.array(m["confusion"]), m["classes"]))
    with right:
        st.caption("Per-gesture precision / recall on the test samples")
        st.code(m["report"])
    if not m["grouped_split"]:
        st.warning("Samples did not have separate recordings, so a random split was used. "
                   "The accuracy may look better than it really is.")


# ------------------------------------------------------------------------------------
st.title("Hand Gesture Mouse")
st.caption("Control the Windows cursor with your hand. A webcam finds 21 points on your hand, a model "
           "you trained on your own gestures recognises the pose, and the pose becomes a mouse action.")

counts = count_by_gesture(gc.DATASET_PATH)
model_ready = gc.GESTURE_MODEL_PATH.exists()
with st.sidebar:
    st.header("Status")
    st.metric("Recorded samples", sum(counts.values()))
    st.write("Gesture model:", "✅ trained" if model_ready else "❌ not trained yet")
    st.write("Hand tracking file:", "✅ found" if gc.HAND_MODEL_PATH.exists() else "❌ run download_model.py")
    st.divider()
    st.caption("Real-time app hotkeys\n\nF8 pause / resume\n\nF9 quit")

tab_guide, tab_data, tab_train, tab_settings, tab_try, tab_run = st.tabs(
    ["1 Gestures", "2 Data", "3 Train", "4 Settings", "5 Try a photo", "6 Run"])

# ---- 1. guide ----------------------------------------------------------------------
with tab_guide:
    st.subheader("Seven gestures replace the whole mouse")
    st.caption("Each one is a common hand sign (you can find all of them as emoji on a phone keyboard). "
               "Copy the picture with your hand.")
    for start in range(0, len(GESTURES), 4):
        for col, g in zip(st.columns(4), GESTURES[start:start + 4]):
            with col, st.container(border=True):
                st.image(str(gc.ICON_DIR / f"{g}.png"), width=110)
                st.markdown(f"**{GESTURE_INFO[g]['short']}**  \n:green[{GESTURE_INFO[g]['mouse']}]")
                st.caption(GESTURE_INFO[g]["how"])
    st.info("Double click = make the OK sign twice quickly. Pause (open hand) works like lifting a mouse off the "
            "desk: the cursor freezes, you reposition your hand, and it continues from where it was.")
    st.subheader("How it works")
    st.graphviz_chart(PIPELINE, use_container_width=True)

# ---- 2. data -----------------------------------------------------------------------
with tab_data:
    st.subheader("Recorded samples")
    frame = pd.DataFrame({"samples": [counts.get(g, 0) for g in GESTURES]}, index=GESTURES)
    st.bar_chart(frame)
    short = [g for g in GESTURES if counts.get(g, 0) < RECOMMENDED_SAMPLES]
    if not counts:
        st.info("No samples yet. Record your gestures with:  python collect_data.py")
    elif short:
        st.warning(f"Below {RECOMMENDED_SAMPLES} samples: {', '.join(short)}. More samples = a steadier model.")
    else:
        st.success("Every gesture has enough samples.")
    st.code("python collect_data.py            # guided, about 3 minutes\n"
            "python collect_data.py --only scroll,drag   # re-record some gestures", language="powershell")
    if counts and not IS_WINDOWS:
        st.caption("Deleting samples is switched off on the online demo, so visitors cannot remove the data.")
    elif counts:
        c1, c2 = st.columns([2, 1])
        victim = c1.selectbox("Delete the samples of one gesture (to re-record it)", sorted(counts), key="victim")
        if c2.button("Delete", key="delete_btn"):
            delete_gesture(gc.DATASET_PATH, victim)
            st.rerun()

# ---- 3. train ----------------------------------------------------------------------
with tab_train:
    st.subheader("Train and compare models")
    X, y, groups = load_dataset(gc.DATASET_PATH)
    if len(X) == 0:
        st.info("No samples yet. Record gestures first (tab 2), then come back here.")
    else:
        st.write(f"{len(X)} samples, {len(set(y.tolist()))} gestures. "
                 "An MLP neural network, an SVM and a random forest are trained, tested on recordings "
                 "they have never seen, and the best fast one is saved.")
        if st.button("Train model", type="primary", key="train_btn"):
            with st.spinner("Training three models..."):
                try:
                    result = train_and_compare(X, y, groups)
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    save_model(result, gc.GESTURE_MODEL_PATH)
                    save_training_artifacts(result, count_by_gesture(gc.DATASET_PATH), gc.MODEL_DIR)
                    st.success(f"Saved {result.best_name} to {gc.GESTURE_MODEL_PATH.name}. "
                               "Restart run_controller.py to use it.")
                    if result.skipped:
                        st.info(f"Skipped {result.skipped} left_click samples in which thumb and index "
                                "finger did not touch.")
    metrics = load_metrics()
    if metrics:
        st.divider()
        st.caption(f"Latest training: {metrics.get('trained_at', '')}")
        render_metrics(metrics)

# ---- 4. settings -------------------------------------------------------------------
with tab_settings:
    st.subheader("Settings (saved to config.json)")
    cfg = load_config()
    a, b = st.columns(2)
    with a:
        st.markdown("**Cursor**")
        cfg.sensitivity = st.slider("Sensitivity (how far the cursor goes per hand movement)", 0.3, 3.0,
                                    float(cfg.sensitivity), 0.05, key="cfg_sensitivity")
        cfg.active_area = st.slider("Hand travel for one screen width (fraction of the picture)", 0.3, 1.0,
                                    float(cfg.active_area), 0.05, key="cfg_active_area")
        cfg.smooth_min_cutoff = st.slider("Steadiness when moving slowly (lower = steadier)", 0.3, 5.0,
                                          float(cfg.smooth_min_cutoff), 0.1, key="cfg_min_cutoff")
        cfg.smooth_beta = st.slider("Responsiveness when moving fast (higher = less lag)", 0.0, 0.2,
                                    float(cfg.smooth_beta), 0.005, key="cfg_beta")
        cfg.cursor_tau_ms = st.slider("Cursor glide (ms; 0 = jump straight to each position)", 0.0, 50.0,
                                      float(cfg.cursor_tau_ms), 1.0, key="cfg_tau")
        st.markdown("**Camera and hand**")
        cfg.hand = st.selectbox("Your mouse hand (your other hand never takes over; Any = either hand)",
                                ["Right", "Left", "Any"], index=["Right", "Left", "Any"].index(cfg.hand),
                                key="cfg_hand")
        cfg.camera_index = int(st.number_input("Camera number", 0, 9, int(cfg.camera_index), key="cfg_camera"))
        cfg.auto_brighten = st.toggle("Adjust to the light automatically (dark, washed out or lit from behind)",
                                      bool(cfg.auto_brighten), key="cfg_brighten")
        cfg.detect_confidence = st.slider("Hand detection sensitivity (lower finds the hand more often, but may "
                                          "see hands that are not there)", 0.2, 0.7, float(cfg.detect_confidence),
                                          0.05, key="cfg_detect")
        cfg.camera_exposure = float(st.number_input(
            "Camera exposure (0 = automatic, recommended; -5 locks it: steady FPS, but only for bright rooms)",
            -13.0, 0.0, float(cfg.camera_exposure), 1.0, key="cfg_exposure"))
    with b:
        st.markdown("**Recognition and clicks**")
        cfg.confidence_threshold = st.slider("Minimum confidence to accept a gesture", 0.3, 0.95,
                                             float(cfg.confidence_threshold), 0.05, key="cfg_conf")
        cfg.smoothing_frames = st.slider("Frames averaged before a gesture counts", 1, 7,
                                         int(cfg.smoothing_frames), key="cfg_frames")
        cfg.click_lookback_ms = st.slider("Click lands where the cursor was this long ago (ms)", 0.0, 300.0,
                                          float(cfg.click_lookback_ms), 10.0, key="cfg_lookback")
        cfg.click_cooldown_ms = st.slider("Minimum time between two clicks (ms)", 50.0, 500.0,
                                          float(cfg.click_cooldown_ms), 10.0, key="cfg_cooldown")
        cfg.drag_release_frames = st.slider("Frames of 'not a fist' before a drag is dropped", 1, 8,
                                            int(cfg.drag_release_frames), key="cfg_dragoff")
        st.markdown("**Scrolling**")
        cfg.scroll_speed = st.slider("Scroll speed", 0.2, 3.0, float(cfg.scroll_speed), 0.1, key="cfg_scroll")
        cfg.scroll_deadzone = st.slider("Scroll dead zone", 0.0, 0.1, float(cfg.scroll_deadzone), 0.005,
                                        key="cfg_dead")
        cfg.scroll_invert = st.toggle("Invert scroll direction", bool(cfg.scroll_invert), key="cfg_invert")
        st.markdown("**Window**")
        cfg.show_preview = st.toggle("Show the camera window", bool(cfg.show_preview), key="cfg_preview")
        cfg.preview_topmost = st.toggle("Keep camera window on top", bool(cfg.preview_topmost), key="cfg_top")
    c1, c2 = st.columns([1, 4])
    if c1.button("Save settings", type="primary", key="save_settings"):
        save_config(cfg)
        c2.success("Saved. Restart run_controller.py to apply.")
    if c1.button("Reset to defaults", key="reset_settings"):
        save_config(Config())
        st.rerun()

# ---- 5. try a photo ----------------------------------------------------------------
with tab_try:
    st.subheader("Try the model on a photo")
    if not model_ready:
        st.info("Train a model first (tab 3).")
    elif not gc.HAND_MODEL_PATH.exists():
        st.error("The hand tracking file is missing. Run:  python download_model.py")
    else:
        mirror = st.checkbox("Mirror the picture (keep on for webcam selfies, as in training)", True,
                             key="mirror")
        shot = st.camera_input("Show a gesture and take a photo", key="shot")
        upload = st.file_uploader("...or upload a picture", type=["jpg", "jpeg", "png"], key="upload")
        source = shot or upload
        if source is not None:
            img = cv2.imdecode(np.frombuffer(source.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                st.error("That file could not be read as a picture.")
            else:
                if mirror:
                    img = cv2.flip(img, 1)
                result = get_tracker(str(gc.HAND_MODEL_PATH)).process(img, 0)
                classifier = get_classifier(str(gc.GESTURE_MODEL_PATH), gc.GESTURE_MODEL_PATH.stat().st_mtime)
                if result is None:
                    st.warning("No hand found. Try better light, or hold your hand closer.")
                    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                else:
                    proba = classifier.predict_proba(extract_features(result.landmarks, result.label))
                    best = int(np.argmax(proba))
                    label = classifier.classes[best]
                    if proba[best] < load_config().confidence_threshold:
                        label = "neutral"
                    shown = img.copy()
                    draw_skeleton(shown, result.landmarks, COLORS.get(label, COLORS["none"]))
                    left, right = st.columns(2)
                    left.image(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB))
                    right.metric("Recognised gesture", GESTURE_INFO.get(label, {}).get("title", label))
                    right.write(f"Mouse action: **{GESTURE_INFO.get(label, {}).get('mouse', '-')}**")
                    right.bar_chart(pd.DataFrame({"probability": proba}, index=classifier.classes))

# ---- 6. run ------------------------------------------------------------------------
with tab_run:
    st.subheader("Run the real-time controller")
    st.markdown("1. Put the camera where it sees your hand and face the light.  \n"
                "2. Start with a **dry run** (shows what would happen, mouse does not move).  \n"
                "3. Then go **live**. **F8** pauses or resumes, **F9** quits, even from other windows.")
    st.code("python run_controller.py --dry-run\npython run_controller.py", language="powershell")
    if not IS_WINDOWS:
        st.info("The start buttons only work when this app runs on your own Windows computer.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        procs = st.session_state.setdefault("procs", {})

        def launch(name: str, args: list[str]) -> None:
            old = procs.get(name)
            if old is not None and old.poll() is None:
                return
            procs[name] = subprocess.Popen([sys.executable, *args], cwd=str(gc.ROOT),
                                           creationflags=subprocess.CREATE_NEW_CONSOLE)

        if col1.button("Start dry run", key="start_dry", disabled=not model_ready):
            launch("ctrl", ["run_controller.py", "--dry-run"])
        if col2.button("Start live control", key="start_live", disabled=not model_ready):
            launch("ctrl", ["run_controller.py"])
        if col3.button("Record gestures", key="start_collect"):
            launch("collect", ["collect_data.py"])
        if col4.button("Stop all", key="stop_all"):
            for p in procs.values():
                if p.poll() is None:
                    p.terminate()
        running = [n for n, p in procs.items() if p.poll() is None]
        st.caption("Running: " + (", ".join(running) if running else "nothing"))
        if not model_ready:
            st.caption("Live buttons unlock after you train a model.")
