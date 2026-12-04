# Decisions

Newest first. Each entry has the date, who, what we decided, and why. Don't
edit old entries. If a decision changes, add a new one that says which entry it
replaces.

## 2026-12-04, Cynthia: v2 still fails at the bridge entrance, so it needs recovery clips (#12, #11)

v2 (cap 400, 15 epochs) best epoch 14, val_loss 0.1247. Two laps in the
simulator: in the first it got past the bridge entrance, in the second it hit
the right side of the bridge entrance and got stuck at 0 mph, steering +0.19
(right, away from the bridge). So the bridge entrance is borderline, not fixed.
**Bad spot for #11:** the approach to the bridge, right edge. Record from the
right curb steering back to the middle and onto the bridge.
**Why:** cutting straight frames helped some, but the model still has never
seen the car near an edge. That only comes from recovery data.

## 2026-12-04, Cynthia: v1 leaves the road at the bridge, v2 cuts the straight frames (#10, #12)

v1 is the default run: 10 epochs, cap of 1000 frames per steering bin, all
three clean folders from #9. Best epoch 9, val_loss 0.1113. Validation loss
stays under training loss the whole run, so it isn't overfitting (augmentation
only runs on the training images, which makes them harder). Both losses were
still going down at epoch 10.

In the simulator v1 drove the first curves, then drifted right before the
bridge and got stuck on the grass at 0 mph. Facing the grass it predicted about
-0.008, so it has no idea how to steer back.

v2 caps each bin at 400 instead of 1000, so straight frames go from about a
third of the data (1000 of 2952) to about a sixth (400 of 2352), and trains 15
epochs instead of 10.
**Why:** the model leans to going straight and there's no recovery data yet
(#11). Fewer zero-angle frames is the fix that doesn't need new data. More
epochs because the loss hadn't flattened.

## 2026-12-04, Cynthia: keep Flatten (1152), no Dense(1164) (#6)

Leo and Cynthia voted to keep the model. The Nvidia paper (section 4) says the
network has 3 fully connected layers, which are the 100, 50 and 10 in Figure 7,
so the 1164 box is the Flatten output. Waiting on Artemii's vote in #6.

## 2026-12-01, Leo: shared memory in the repo

We keep our notes in `AGENTS.md` and `docs/memory/`.
**Why:** three of us, one week left, and the rubric checks that everyone
understands the project.

## 2026-12-01, Leo: use the course setup (PR #1, waiting for review)

We train the final model and run the simulator with `requirements.txt`
(Python 3.8, TensorFlow 2.3, same as the course). Artemii's old setup is now
`requirements-macos.txt`, for coding and tests on his Mac.
**Why:** a `model.h5` saved by TensorFlow 2.22 won't load in TensorFlow 2.3,
and the instructor's `TestSimulation.py` crashes on NumPy 2. Our code runs on
TensorFlow 2.3 with no changes. Leo tested the tests, training and both
simulator scripts on Windows. TensorFlow 2.3 doesn't run on Apple Silicon, so
the Mac setup stays for coding.

## 2026-12-01, Leo: resize the same way as the instructor (PR #1)

`preprocess()` now uses OpenCV's default resize, like the instructor's script.
`test_preprocess_matches_instructor_script` checks it.
**Why:** with `INTER_AREA`, 68% of pixels came out different from the
instructor's version (by up to 0.043).

## 2026-12-01, Artemii: pipeline layout

One `selfdriving/` package with a module for each assignment step. Training
and driving share one `preprocess()`. Augmentation uses OpenCV, so we don't need
`imgaug`. Center camera only. Flatten is 1152, with no extra dense 1164 layer.
README sections 6 and 7 explain why.
