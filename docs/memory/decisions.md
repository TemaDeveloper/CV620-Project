# Decisions

Newest first. Each entry has the date, who, what we decided, and why. Don't
edit old entries. If a decision changes, add a new one that says which entry it
replaces.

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
