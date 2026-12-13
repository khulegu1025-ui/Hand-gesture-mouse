# Training guide: teach the model your hand

You do this once. It takes about **15 minutes**: 2 minutes to set up the light, 3 minutes recording,
1 minute training, the rest testing. The model learns **your** hand, so it works better for you than a
generic one.

![The 7 gestures](gestures.png)

*(Same picture as `docs/gestures.png`. The recording window also shows the picture of the gesture you
have to make, in its top right corner.)*

## Which hand?

Use your **right hand** for the mouse. Your left hand may rest in the picture (on your chin, on the desk):
it is ignored. Left-handed? Set `"hand": "Left"` in `config.json`, or choose it in the Settings tab.

## Step 0: set up the light (this decides everything)

The camera must **see your hand clearly**. A dark room is the number one reason a hand is not found.

1. Put a **lamp in front of you**, behind your screen, pointing at you. Not behind you.
   A bright phone flashlight propped up works too. A white full-screen page on your monitor also helps.
2. Do **not** sit with a window or a ceiling light **behind** you or behind your hand.
   The camera then turns you into a dark shadow.
3. Hold your hand **in front of your face or shoulder**, so the background behind the hand is a **wall**,
   not your body or your clothes. A hand in front of a dark shirt disappears.
4. Keep the hand **30 to 60 cm** from the camera, fully inside the picture, **palm toward the camera**.

Now run **`0_check_camera.bat`**. It watches for 12 seconds while you show your open hand and tells you in
plain words if the light, the speed or the position is a problem. **Fix what it says, then run it again,
until it says `Result: GOOD`.** Do not record anything before that.

The program also adjusts to the light by itself: it turns the webcam's own brightness up or down depending on
how bright **your hand** is, and corrects a dark or washed-out picture (it puts the webcam setting back when you
quit). The window tells you when it is **TOO DARK**, **TOO BRIGHT** or the **LIGHT is BEHIND YOU**. That helps,
but **a lamp in front of you is still much better than software**.

## The 7 gestures

All of them are common hand signs. You can find each one as an emoji on your phone keyboard.

| # | Gesture | Make this sign | Mouse action |
|---|---|---|---|
| 1 | **Move** | ☝️ **Number one.** Only your index finger points up. The other fingers are closed. | The cursor follows your hand |
| 2 | **Left click** | 👌 **OK sign.** Thumb tip touches index fingertip (a circle). The other 3 fingers are straight up. | Left click. Do it twice quickly = double click |
| 3 | **Right click** | 🤘 **Rock-on.** Index finger and little finger up. Middle and ring fingers folded down, held by the thumb. | Right click |
| 4 | **Drag** | ✊ **Fist.** No finger sticking out. | Holds the left button. Open your hand to let go |
| 5 | **Scroll** | ✌️ **Peace sign.** Index and middle finger up in a V. Other fingers closed. | Move the hand **up** = scroll up, **down** = scroll down |
| 6 | **Pause** | 🖐️ **Open hand** like a high five. All 5 fingers straight and spread, palm to the camera. | The cursor freezes (like lifting a mouse) |
| 7 | **Neutral** | 👋 **Relax.** Anything that is not one of the 6 signs: half open, resting, waving, changing between signs. | Nothing happens |

**Why these signs:** every one looks very different from the others, so the model does not mix them up.
(The first version used two kinds of pinch for the two clicks. They looked almost the same and were confused all the time.)

**While recording:** hold the sign steadily, and **move your hand around slowly** (left, right, up, down,
closer, farther). The model does not care where your hand is, but it needs to see the same sign from many positions.

**Tips per gesture**

- **Left click:** keep the circle clearly closed and the 3 other fingers clearly straight.
- **Right click:** show the back of the folded fingers to the camera and keep both up-fingers straight.
- **Drag:** record a tight fist and a loose fist.
- **Scroll:** keep the V wide and straight. Move your hand up and down a little while recording.
- **Pause:** show the palm straight to the camera, then tilted a little.
- **Neutral is the most important one for avoiding accidents.** Spend real effort on it: relax the hand,
  half-close it, wiggle the fingers, wave, and move *slowly between* the other signs. Whatever your hand
  does when you are *not* trying to command the mouse belongs here.

## Step by step

### 1. Check the camera
Double-click **`0_check_camera.bat`** until it says `Result: GOOD` (see Step 0).

### 2. Record
Double-click **`1_record_gestures.bat`** (or in VS Code: Run and Debug, "1. Record gestures").

For each gesture the window shows its **name, a picture and a text** of what to do, counts down **3 seconds**,
then records **5 seconds**. Each gesture is recorded in **3 rounds** (4 for neutral), each from a different
hand position: middle, closer and tilted, farther toward an edge.

Keys: **Space** starts recording right away, **S** skips a step, **Q** or **Esc** stops (everything recorded so far is kept).
A skeleton drawn on your hand means it is being tracked. If it says **NO HAND SEEN**, fix the light or the
position (Step 0). If the picture says **TOO DARK**, add light.

You get about **450 samples per gesture**. That is plenty. To redo only some gestures:

```powershell
python collect_data.py --only left_click,right_click
```

### 3. Train
Double-click **`2_train_model.bat`**. It trains three models (neural network, SVM, random forest), tests them
on recordings they have **never seen** (five different splits, scores averaged), and saves the best fast one.
Left-click samples in which your thumb and index finger do not touch are skipped, so start the OK sign before
the recording starts. You get:

- `models/gesture_model.joblib`: the model used when you control the mouse
- `models/metrics.json`: accuracy, F1, speed per model, per-gesture report
- `models/confusion_matrix.png`: picture of which gestures get mixed up (good for your report)

Good result: **accuracy above 0.90** on the held-out recordings (0.95 or more is great). If two gestures
are confused, record just those two again with a clearer, more different hand shape.

### 4. Test safely
Double-click **`3_test_dry_run.bat`**. The camera window shows the recognised gesture and how sure the model is,
and the console prints `[dry run] press left` and so on, but **the real mouse does not move**.
Try every gesture. If one is often wrong, re-record it (Step 2 with `--only`) and train again.

### 5. Go live
Double-click **`4_run_hand_mouse.bat`**. Your hand now controls the mouse.

- **F8** pauses and resumes (works from any window). Pause before you type!
- **F9** quits.
- The camera window shows **FPS** (aim for 28 or more) and **latency**.

How to use it:

1. **Move** (number one): the cursor follows your hand, like a mouse. No room left? Show an **open hand** (pause),
   move your hand back, and point again. The cursor continues from where it was.
2. **OK sign** to click. Twice quickly = double click.
3. **Rock-on** to right click.
4. **Fist** to pick something up, move, then open your hand to drop it.
5. **Peace sign**: move your hand up or down; the further, the faster it scrolls.

## If the hand is often not found

| What you see | What to do |
|---|---|
| The window says LEFT hand ignored | That is not your mouse hand (see *Which hand?*) |
| The window says TOO DARK | More light in front of you (Step 0) |
| Skeleton flickers or disappears when your hand is in front of your body | Hold the hand higher so the wall is behind it |
| Works in the middle, lost at the edges | Keep the hand fully inside the picture |
| Still bad in a good room | Lower `detect_confidence` in `config.json` (default 0.35, try 0.25) |

## Re-training later

Your lighting, camera position, or clothes change? Record again (`--reset` starts from nothing, `--only` redoes
some gestures) and train again. It takes a few minutes.
