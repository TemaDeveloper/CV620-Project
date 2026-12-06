# Status

Last updated 2026-12-04 by Leo. Each task left is a GitHub issue in the
milestone "Final submission (Dec 7)". The issue has the details, the target
date and what "done" means. Labels show whose task it is. Close the issue in
the PR that finishes it (`Closes #N`).

## Done

- [x] Pipeline: data loading, balancing, augmentation, preprocessing,
      batches, Nvidia model, training script with plots (Artemii)
- [x] `TestSimulation.py`, fake data for tests, 7 tests, README (Artemii)
- [x] Tested the main setup on Windows: tests, training and both simulator
      scripts work on Python 3.8 and TensorFlow 2.3 (Leo, PR #1)
- [x] Shared memory: `AGENTS.md` and `docs/memory/` (Leo)
- [x] Merged PR #1 and PR #2 (Leo)
- [x] Read the project PDF and the Blackboard instructions; added what to
      hand in to `facts.md` (Leo)
- [x] Downloaded the Term 1 simulator for Windows (Leo)
- [x] Split the work into issues #5 to #20 (Leo)
- [x] Tested the real simulator in Autonomous mode with the practice model (Leo, #8)
- [x] #9 recorded track 1 on the Mac simulator, three recordings, and added
      `scripts/clean_recording.py` to remove off-road and stopped frames:
      6,254 clean frames, 2,952 after balancing (Artemii)
- [x] Trained v1 and v2 and tested them in the simulator (Cynthia, #10)
- [x] Re-recorded the training set with 21 recovery clips and cleaned it with
      `scripts/clean_cynthia.py` (Cynthia, #11)
- [x] v3 drives full laps of track 1; root `model.h5` is v3's best epoch
      (val_loss 0.1103) (Cynthia, #12)
- [x] README results and who did what drafted with v3 (Cynthia, #17, #18;
      Artemii's part in #18 still from his commits)
- [x] Added a test for the simulator server, `tests/test_simulator.py` (Leo, #15)
- [x] #16 PEP 8 check: `flake8` passes on all our code with the default
      79-character limit, `pytest -q` still passes, README says how to
      run it (Artemii)
- [x] Recorded v3 driving a full lap, linked in the README (Leo, #14)
- [x] Made the code simpler to read (no type hints, plain comments) with
      the same results: same tests, same outputs, same training (Leo)
- [x] #6 closed: all three of us voted to keep Flatten (1152), no
      Dense(1164) (Artemii)
- [x] Fixed `widen()` in `selfdriving/cleaning.py` so recordings shorter
      than the margin don't crash (Leo)

## Still open

- #7 presentation date and rubric weights (Cynthia)
- #18 who did what: Artemii posted his part in #18. Cynthia updates his
  entry in the README and drops the "Draft" note
- #19 slides: the team deck is done. We still need one run-through together.
- #20 submit on Blackboard (Artemii), after everything else

On Dec 4 Leo and Cynthia swapped: Cynthia took #10 and #12 so she has model work, Leo took #15.
Later on Dec 4 Artemii agreed that Cynthia records the #11 recovery clips.
In #19, Cynthia presents training and results, and Leo presents setup, tests and the demo.
Cynthia's PR #29 also commits the final model and figures (#13), so the README images work.

## Teamwork

The rubric grades each person's commits. All three of us now have our own
commits on `main` through PRs. Don't squash or rewrite each other's commits.
