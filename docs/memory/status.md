# Status

Last updated 2026-12-03 by Artemii. Each task left is a GitHub issue in the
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
- [x] Made the code simpler to read (no type hints, plain comments) with
      the same results: same tests, same outputs, same training (Leo)

## Who's doing what

| Target | Artemii | Leo | Cynthia |
|---|---|---|---|
| Wed Dec 2 | #5 add Cynthia to the repo, #6 Dense(1164) decision (all of us decide) | #8 real simulator test | #7 ask Ellie for the presentation date and rubric weights |
| Thu Dec 3 | #9 record track 1 | | #10 train v1 |
| Fri Dec 4 | #16 PEP 8 check | #15 simulator server test | #11 recovery clips |
| Sat Dec 5 | | #13 commit model and figures, #14 screen recording | #12 fix until a full lap |
| Sun Dec 6 | #20 final check and submit | | #17 README results, #18 who did what and challenges, #19 slides (each of us does our own part) |

Order that matters: #9 and #6 before #10. #10 before #12. #12 lists the bad
spots, then #11 records clips for them. #12 before #13 and #14. #13 before
#17. Everything before #20.

On Dec 4 Leo and Cynthia swapped: Cynthia took #10 and #12 so she has model work, Leo took #15.
Later on Dec 4 Artemii agreed that Cynthia records the #11 recovery clips.
In #19, Cynthia presents training and results, and Leo presents setup, tests and the demo.
Cynthia's PR #29 also commits the final model and figures (#13), so the README images work.

## Teamwork

All 7 commits on `main` are Artemii's and have the same timestamp. The rubric
grades each person's commits, so Leo and Cynthia need their own commits through
PRs. Don't squash or rewrite each other's commits.
