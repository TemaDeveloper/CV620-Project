# Decisions

Newest first. Each entry has the date, who, what we decided, and why. Don't
edit old entries. If a decision changes, add a new one that says which entry it
replaces.

## 2026-12-06, Artemii: no Dense(1164), all three agree (#6)

We keep the model as it is: Flatten (1152), then 100, 50, 10 and 1. Artemii
voted the same as Leo and Cynthia, so #6 is closed. The code doesn't change.
**Why:** with a 66 x 200 input the last conv layer gives 64 x 1 x 18 = 1152
values, so a 1164 layer can't follow Flatten. README section 6 explains it.

## 2026-12-04, Leo: simpler code, same results

We took out the type hints and `from __future__ import annotations`, used
`os.path` instead of `pathlib`, and rewrote the comments and docstrings in
plain words. Nothing the code does changed: same settings, command options,
file names and model. The tests, the outputs on the fake data and a short
training run all came out exactly the same as before. Only some help text
and messages are worded differently.
**Why:** each of us has to explain the code in the presentation, so it
should be easy to read.

## 2026-12-04, Cynthia: v3 drives full laps (#12)

v3 (my re-recorded data from the entry below, cap 400, 15 epochs) best
epoch 14, val_loss 0.1103. Tested `outputs/v3/best_model.h5` in the v1
simulator at about 9 mph: it drove a full lap of track 1 and kept going into
lap 2, through the bridge entrance, the bridge and the dirt exit both times
without leaving the road. Screenshot: presentation/v3_bridge_lap2.jpg.
**Why this worked when v1 and v2 didn't:** the recovery clips at the bridge
and the dirt exit give the model frames of the car at the edge with a
steer-back label. v1 and v2 never saw the car near the edge.

## 2026-12-04, Cynthia: re-recorded the training set and cleaned it for v3 (#11, #12)

I recorded a new set in the v1 simulator: forward laps (5716 frames), reverse
laps (2446) and 21 recovery clips (1340), in `data/cynthia/`.
`scripts/clean_cynthia.py` writes a cleaned copy to `data/cynthia_clean/` and
leaves the raw folders as they are. It drops a forward stretch where I drove
onto the grass and stopped, frames under 1 mph, two recovery clips that barely
steer back, and the frames at the start of each recovery clip before I steer.
Result: 9059 frames, 3467 after balancing (cap 400), 822 of them recovery.
v3 trains on this with the v2 settings (cap 400, 15 epochs).
**Why:** v1 and v2 had no recovery data and got stuck at the bridge
entrance. The brief allows only the centre camera, so the usual left/right
camera correction is not an option; recovery has to be recorded.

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

## 2026-12-04, Artemii: clean recordings before training (#9)

We train on cleaned copies of the recordings (`scripts/clean_recording.py`).
It drops frames where the ground in front of the car is sand instead of
asphalt, 20 frames either side of those stretches, and frames under 1 mph.
The raw recordings stay as they are.
**Why:** Artemii's three recordings went onto the dirt in 11 %, 34 % and
49 % of frames. The model copies the data, so those frames teach it to
leave the road. Cleaning kept 6,254 of 9,073 frames (2,952 after
balancing). We checked the detector by eye on frames from the recordings.
Left turns still outnumber right turns about 2 to 1 in the kept data; the
random flip in augmentation evens that out. About 230 kept frames are at
full lock (+-1.0); if the car oversteers, try dropping those.

## 2026-12-03, Artemii: PEP 8 check with flake8 (#16)

We check style with `flake8` (settings in `.flake8`), pinned to 7.1.1 in
both requirements files. We keep PEP 8's default 79-character limit and
don't use `# noqa` to hide warnings. `course/` is skipped because it's the
instructor's code. Plots now use matplotlib's `Figure` directly instead of
`pyplot`, and TensorFlow is imported inside `main()`, so every import sits
at the top of its file. A root `conftest.py` puts the repo on the path for
the tests.
**Why:** rubric item 5 asks for PEP 8. The default limit leaves nothing to
argue about, and fixing the code reads better than silencing warnings.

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
